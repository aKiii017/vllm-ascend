#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""LPLB 逐层边缘表构建（低频路径，host 侧执行）。

设计依据：LPLB-P1-design.md §3.1（作用域约束）、§3.2（边缘表）、§4.2（LP 精确规格）。

只有"恰好 2 个物理实例"的逻辑专家入域（1 原件 + 1 副本，构成一条分流边）；
1 实例 = 固定专家，计入 rank 固定负载 f_r；≥3 实例 = 出域，走静态绑定，
其负载按均匀近似计入 f_r。LP 结构只是 (E, ep_size) 的函数，与"哪层"无关，
逐层差异全部体现在表内容上，因此重建时机 = 放置刷新（分钟级）。
"""

from dataclasses import dataclass

import torch

# LP 常数（§4.2）
BIG_M_COST = 1000.0  # 人工变量 x_M 的目标系数
FALLBACK_RATIO = 0.5  # LP 不可用时的兜底分流比例


@dataclass
class LayerTables:
    """单层 LPLB 的全部静态表。低频重建，高频只读。"""

    n_logical: int
    ep_size: int
    n_edges: int
    n_fixed: int  # 单实例（固定）专家数
    n_out_of_scope: int  # ≥3 实例（出域）专家数，监控指标 §5-6

    # 路由表 [n_logical] int32
    edge_of_expert: torch.Tensor  # 专家 → edge_id；非入域为 -1
    phy_orig: torch.Tensor  # 入域专家原件的全局物理 id（rank×slots_per_rank+slot）
    phy_copy: torch.Tensor  # 入域专家副本的全局物理 id
    log2phy_static: torch.Tensor  # 非入域专家的静态绑定物理 id（与层 log2phy 一致）

    # LP 静态结构（§4.2）
    edge_expert: torch.Tensor  # [E] int64，边 e 对应的逻辑专家 id
    a_static: torch.Tensor  # [NC, NV] float32，结构位（边行 one-hot / slack / m 列）
    w_rows: torch.Tensor  # [2E] int64，w 系数在 A 中的行（origin/host 各一）
    w_cols: torch.Tensor  # [2E] int64，w 系数在 A 中的列（a_e 列 / b_e 列）
    f_mat: torch.Tensor  # [R, n_logical] float32，固定负载矩阵（f = f_mat @ w）
    b_static: torch.Tensor  # [NC] float32，边行部分恒 1，rank 行高频填 -f_r
    c_vec: torch.Tensor  # [NV] float32，c[m]=1, c[x_M]=BIG_M_COST
    in_scope: torch.Tensor  # [n_logical] bool，入域掩码

    @property
    def nc(self) -> int:
        return self.ep_size + self.n_edges

    @property
    def nv(self) -> int:
        return 2 * self.n_edges + self.ep_size + 2

    def to_device(self, device: torch.device) -> "LayerTables":
        moved = {}
        for name, value in vars(self).items():
            moved[name] = value.to(device) if torch.is_tensor(value) else value
        return LayerTables(**moved)


def build_layer_tables(
    global_expert_map: torch.Tensor,
    log2phy_static: torch.Tensor,
) -> LayerTables:
    """由逐层全局放置表构建边缘表。

    Args:
        global_expert_map: [ep_size, n_logical] int，值为逻辑专家在该 rank 的
            局部槽位号，未放置为 -1（即 init_eplb_config 的 global_expert_map）。
        log2phy_static: [n_logical] int32，该层当前 log2phy（本 rank 的静态绑定），
            用于非入域专家的映射，保证 LPLB 开启时对出域专家行为与原路径一致。
    """
    global_expert_map = global_expert_map.to(torch.int64).cpu()
    log2phy_static = log2phy_static.to(torch.int32).cpu()
    ep_size, n_logical = global_expert_map.shape
    slots_per_rank = int((global_expert_map[0] != -1).sum().item())

    # 逐逻辑专家收集物理实例 (rank, slot)
    placed = global_expert_map != -1  # [R, n_logical]
    ndup = placed.sum(dim=0)  # [n_logical]

    edge_expert: list[int] = []
    edge_origin_rank: list[int] = []
    edge_host_rank: list[int] = []
    phy_orig = torch.zeros(n_logical, dtype=torch.int32)
    phy_copy = torch.zeros(n_logical, dtype=torch.int32)
    f_mat = torch.zeros(ep_size, n_logical, dtype=torch.float32)
    n_fixed = 0
    n_out_of_scope = 0

    for e in range(n_logical):
        n = int(ndup[e].item())
        if n == 2:
            ranks = placed[:, e].nonzero(as_tuple=True)[0]
            slots = global_expert_map[ranks, e]
            phys = ranks.to(torch.int32) * slots_per_rank + slots.to(torch.int32)
            # 约定：全局物理 id 较小者为原件（§3.1）
            if int(phys[0]) <= int(phys[1]):
                orig_i, copy_i = 0, 1
            else:
                orig_i, copy_i = 1, 0
            edge_expert.append(e)
            edge_origin_rank.append(int(ranks[orig_i]))
            edge_host_rank.append(int(ranks[copy_i]))
            phy_orig[e] = phys[orig_i]
            phy_copy[e] = phys[copy_i]
        elif n == 1:
            r = int(placed[:, e].nonzero(as_tuple=True)[0].item())
            f_mat[r, e] = 1.0
            n_fixed += 1
        elif n >= 3:
            # 出域：静态绑定语义下各实例均匀分担（只影响 LP 常数项 b）
            ranks = placed[:, e].nonzero(as_tuple=True)[0]
            f_mat[ranks, e] = 1.0 / n
            n_out_of_scope += 1
        # n == 0：未放置专家，不应出现（worker 有 check_expert_placement 兜底），忽略

    n_edges = len(edge_expert)
    nc = ep_size + n_edges
    nv = 2 * n_edges + ep_size + 2

    edge_of_expert = torch.full((n_logical,), -1, dtype=torch.int32)
    if n_edges > 0:
        edge_of_expert[torch.tensor(edge_expert, dtype=torch.int64)] = torch.arange(n_edges, dtype=torch.int32)

    # A 静态结构：x = [a(E), b(E), s(R), m, x_M]
    a_static = torch.zeros(nc, nv, dtype=torch.float32)
    w_rows = torch.zeros(2 * n_edges, dtype=torch.int64)
    w_cols = torch.zeros(2 * n_edges, dtype=torch.int64)
    for k in range(n_edges):
        # 边行：a_e + b_e = 1
        a_static[ep_size + k, k] = 1.0
        a_static[ep_size + k, n_edges + k] = 1.0
        # w 系数填充位置：rank 行 origin 处 a_e 列、host 处 b_e 列
        w_rows[k] = edge_origin_rank[k]
        w_cols[k] = k
        w_rows[n_edges + k] = edge_host_rank[k]
        w_cols[n_edges + k] = n_edges + k
    for r in range(ep_size):
        a_static[r, 2 * n_edges + r] = 1.0  # slack s_r
        a_static[r, 2 * n_edges + ep_size] = -1.0  # -m
    # x_M 列（NV-1）为 Big-M 列 = b - A·1，依赖 b，高频填充

    b_static = torch.zeros(nc, dtype=torch.float32)
    b_static[ep_size:] = 1.0  # 边行右端

    c_vec = torch.zeros(nv, dtype=torch.float32)
    c_vec[2 * n_edges + ep_size] = 1.0  # m
    c_vec[nv - 1] = BIG_M_COST  # x_M

    return LayerTables(
        n_logical=n_logical,
        ep_size=ep_size,
        n_edges=n_edges,
        n_fixed=n_fixed,
        n_out_of_scope=n_out_of_scope,
        edge_of_expert=edge_of_expert,
        phy_orig=phy_orig,
        phy_copy=phy_copy,
        log2phy_static=log2phy_static,
        edge_expert=torch.tensor(edge_expert, dtype=torch.int64),
        a_static=a_static,
        w_rows=w_rows,
        w_cols=w_cols,
        f_mat=f_mat,
        b_static=b_static,
        c_vec=c_vec,
        in_scope=edge_of_expert >= 0,
    )
