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
"""LPLB 放置修复：把再平衡输出约束到内核可映射拓扑（总体计划 §P4）。

内核契约（solve_plugin.cpp）：r2o 每列是全排列 ⇒ 边二分图（原件 rank × 副本
rank）单侧度 ≤D（G=8 时 D=2）。vllm-ascend 的初始放置（副本堆最后 rank，
度=8，checkpoint 布局钉死）与 SwiftBalance 输出（目标函数无拓扑约束，
实测度 3-8）都不满足，导致内核适配器（npu_solve.py）不可映射、全量回退
torch solve。

两个事实把问题简化成纯度数条件：
1. 边的朝向是自由变量——LP 对原件/副本完全对称（a_e ↔ 1-a_e），
   翻转某条边的"原件方/副本方"不改变优化问题；
2. 定向后可行 ⟺ 每 rank 无向关联边数 ≤ 2·D=4——必要条件显然（out≤2+in≤2）；
   充分性：任何多图都存在平衡定向（度数全偶化后沿欧拉回路定向，
   out_r=⌈d_r/2⌉≤2）。本模块对小边集直接穷举定向，结果即判定 oracle。

修复动作：超度 rank 上入域专家的实例 ↔ 低载 rank 上单实例专家的槽位交换
（EPLB 框架内常规权重迁移），贪心选负载损伤最小的交换。预算内不可修复的层
原样返回（下游自动回退 torch solve，行为与修复前一致）。

初始放置在 EPLB warm-up 时先做一次无热度修复，通过既有 D2D 路径同步迁移权重；
后续每个再平衡周期继续使用本模块，避免真实请求承担初始 Torch 回退窗口。
"""

import torch

# 定向可行性的单侧度上限（内核 G=8 实例化 D=2）
MAX_SIDE_DEG = 2
# 每 rank 无向关联边数上限（out+in）
MAX_TOTAL_DEG = 2 * MAX_SIDE_DEG
# 穷举定向的边数上限（2^E 代价）；超出走贪心
_EXHAUSTIVE_MAX_EDGES = 12
# 单层修复交换预算：最坏情形（初始放置 8 条边压 rank0↔rank7）需两端各降 4 度
# = 8 次交换；一次性收敛成本（D2D 权重迁移 ~百 MB 级/层），换取首周期即全映射
DEFAULT_MAX_SWAPS = 8


def edge_pairs_of_layer(
    dep_layer: torch.Tensor,
    n_logical: int,
) -> tuple[list[tuple[int, int, int]], torch.Tensor]:
    """逐层提取入域边（ndup==2 专家的两实例所在 rank 对）。

    Args:
        dep_layer: [G, S] int，逻辑专家 id 的部署表（SwiftBalance 输出格式）。
        n_logical: 逻辑专家总数。

    Returns:
        edges: [(expert, r_a, r_b)]，无序 r_a < r_b（按 expert id 升序，确定性）；
        ndup: [n_logical] int64，每逻辑专家实例数。
    """
    flat = dep_layer.reshape(-1).to(torch.int64)
    ranks = torch.arange(dep_layer.shape[0], dtype=torch.int64).repeat_interleave(
        dep_layer.shape[1]
    )
    ndup = torch.bincount(flat, minlength=n_logical)
    edges: list[tuple[int, int, int]] = []
    for e in range(n_logical):
        if int(ndup[e]) != 2:
            continue
        rs = ranks[flat == e]
        a, b = int(rs[0]), int(rs[1])
        edges.append((e, min(a, b), max(a, b)))
    return edges, ndup


def _side_degrees(
    pairs: list[tuple[int, int]], flips: list[int], ep_size: int
) -> tuple[list[int], list[int]]:
    """定向后的 (out_deg, in_deg)。flip=1 表示交换（r_b 作原件方）。"""
    out_deg = [0] * ep_size
    in_deg = [0] * ep_size
    for (a, b), f in zip(pairs, flips):
        o, c = (b, a) if f else (a, b)
        out_deg[o] += 1
        in_deg[c] += 1
    return out_deg, in_deg


def _deg_cost(out_deg: list[int], in_deg: list[int]) -> tuple[int, int]:
    """(最大单侧度, 总违例量)；可行 ⇔ 最大单侧度 ≤ MAX_SIDE_DEG。"""
    mx = max(max(out_deg), max(in_deg), 0)
    viol = sum(max(0, d - MAX_SIDE_DEG) for d in out_deg + in_deg)
    return mx, viol


def orient_edges(
    pairs: list[tuple[int, int]], ep_size: int
) -> list[int] | None:
    """求满足单侧度 ≤2 的定向；不可行返回 None。

    返回 flips：flip[k]=1 表示第 k 条边交换朝向（pairs 中 r_b 作原件方）。
    E ≤ 12 穷举（2^E，host 侧分钟级事件可忽略）；更大边集贪心（本项目
    8 冗余部署恒走穷举）。多个可行解取最大单侧度最小者，再取字典序最小者
    （确定性，AllGather 下各 rank 一致）。
    """
    n = len(pairs)
    if n == 0:
        return []
    if n <= _EXHAUSTIVE_MAX_EDGES:
        best: tuple[int, int, int] | None = None
        best_mask = 0
        for mask in range(1 << n):
            flips = [(mask >> k) & 1 for k in range(n)]
            out_deg, in_deg = _side_degrees(pairs, flips, ep_size)
            mx, viol = _deg_cost(out_deg, in_deg)
            key = (mx, viol, mask)
            if best is None or key < best:
                best = key
                best_mask = mask
        flips = [(best_mask >> k) & 1 for k in range(n)]
        out_deg, in_deg = _side_degrees(pairs, flips, ep_size)
        if _deg_cost(out_deg, in_deg)[0] <= MAX_SIDE_DEG:
            return flips
        return None
    # 贪心兜底：全正向后迭代翻转以消违例
    flips = [0] * n
    for _ in range(4 * n + 8):
        out_deg, in_deg = _side_degrees(pairs, flips, ep_size)
        mx, viol = _deg_cost(out_deg, in_deg)
        if mx <= MAX_SIDE_DEG:
            return flips
        # 找违例最重的 rank，翻它关联的、能降违例的一条边
        worst_rank = max(range(ep_size), key=lambda r: out_deg[r] + in_deg[r])
        improved = False
        for k, (a, b) in enumerate(pairs):
            if worst_rank not in (a, b):
                continue
            flips[k] ^= 1
            o2, i2 = _side_degrees(pairs, flips, ep_size)
            if _deg_cost(o2, i2)[1] < viol:
                improved = True
                break
            flips[k] ^= 1
        if not improved:
            return None
    out_deg, in_deg = _side_degrees(pairs, flips, ep_size)
    return flips if _deg_cost(out_deg, in_deg)[0] <= MAX_SIDE_DEG else None


def layer_mappable(dep_layer: torch.Tensor, n_logical: int, ep_size: int) -> bool:
    """该层放置是否可被内核映射（含朝向优化后的判定）。"""
    edges, _ = edge_pairs_of_layer(dep_layer, n_logical)
    pairs = [(a, b) for _, a, b in edges]
    return orient_edges(pairs, ep_size) is not None


def repair_layer(
    dep_layer: torch.Tensor,
    n_logical: int,
    heat_layer: torch.Tensor | None = None,
    max_swaps: int = DEFAULT_MAX_SWAPS,
    old_layer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, bool]:
    """修复单层放置到内核可映射；不可修复则原样返回。

    Args:
        dep_layer: [G, S] 逻辑专家 id 部署表。
        n_logical: 逻辑专家总数。
        heat_layer: [G, S] float，对应槽位热度（损伤估计用）；None 退化为
            按度数选目标（仍确定性）。
        max_swaps: 交换预算。
        old_layer: [G, S] 上周期部署表。提供时交换候选额外满足
            check_expert_placement 的 rank 内槽位守恒约束：老放置里就在
            rank r 的专家，修复后若仍在 rank r 必须保持原槽位——否则
            eplb_worker 的校验会整层回退，修复白做（2026-11-05 实测发现）。

    Returns:
        (修复后部署表, 交换次数, 是否可映射)。不可映射时返回输入副本、
        swaps=0（全有或全无：部分修复白白付出权重迁移却换不来内核覆盖）。
    """
    ep_size, slots = dep_layer.shape
    dep = dep_layer.clone()
    work_heat = heat_layer.clone() if heat_layer is not None else None

    # 老放置的 专家 → rank → {槽位} 索引（check3 约束用）
    old_slots: dict[int, dict[int, set[int]]] | None = None
    if old_layer is not None:
        old_slots = {}
        for r in range(ep_size):
            for s in range(slots):
                old_slots.setdefault(int(old_layer[r, s]), {}).setdefault(r, set()).add(s)

    def check3_ok(e: int, f: int, a: int, s_a: int, c: int, s_c: int) -> bool:
        """交换 e@（a,s_a) ↔ f@（c,s_c) 是否满足 rank 内槽位守恒。

        e 的实例落到 (c, s_c)、f 落到 (a, s_a)：若该专家在老放置里已在目标
        rank，则老槽位必须等于目标槽位，否则 check3 整层回退。
        """
        if old_slots is None:
            return True
        pos_e = old_slots.get(e)
        if pos_e is not None and c in pos_e and s_c not in pos_e[c]:
            return False
        pos_f = old_slots.get(f)
        if pos_f is not None and a in pos_f and s_a not in pos_f[a]:
            return False
        return True

    def feasible(dp: torch.Tensor) -> bool:
        edges, _ = edge_pairs_of_layer(dp, n_logical)
        return orient_edges([(a, b) for _, a, b in edges], ep_size) is not None

    if feasible(dep):
        return dep, 0, True

    rank_load = (
        work_heat.to(torch.float64).sum(dim=1)
        if work_heat is not None
        else torch.zeros(ep_size, dtype=torch.float64)
    )
    swaps = 0
    while swaps < max_swaps:
        edges, ndup = edge_pairs_of_layer(dep, n_logical)
        deg = [0] * ep_size
        for _, x, y in edges:
            deg[x] += 1
            deg[y] += 1
        a = max(range(ep_size), key=lambda r: (deg[r], -r))  # 度数最大，平局取小 rank
        if feasible(dep):
            break
        incident = [(e, x, y) for e, x, y in edges if a in (x, y)]
        best: tuple | None = None
        best_move: tuple[int, int, int, int] | None = None
        for e, x, y in incident:
            b = y if x == a else x
            slots_a = (dep[a] == e).nonzero(as_tuple=True)[0]
            if slots_a.numel() == 0:
                continue
            s_a = int(slots_a[0])
            la = float(work_heat[a, s_a]) if work_heat is not None else 0.0
            for c in range(ep_size):
                if c == a or c == b or deg[c] > MAX_TOTAL_DEG - 1:
                    continue  # c 接收一条边后端点数 +1，须保持在条件内
                for s_c in range(slots):
                    f = int(dep[c, s_c])
                    if int(ndup[f]) != 1:
                        continue  # 只与单实例专家交换（出域专家静态绑定不动）
                    if not check3_ok(e, f, a, s_a, c, s_c):
                        continue  # 避免触发 eplb_worker 的 rank 内槽位校验回退
                    lc = float(work_heat[c, s_c]) if work_heat is not None else 0.0
                    new_a = float(rank_load[a]) - la + lc
                    new_c = float(rank_load[c]) - lc + la
                    # 损伤 = 交换后两 rank 的峰值负载估计；平局按 (c, s_c, e) 字典序
                    score = (max(new_a, new_c), new_a + new_c, c, s_c, e)
                    if best is None or score < best:
                        best = score
                        best_move = (a, s_a, c, s_c)
        if best_move is None:
            break  # 无可行交换（病态），放弃
        a_, s_a_, c_, s_c_ = best_move
        dep[a_, s_a_], dep[c_, s_c_] = dep[c_, s_c_].clone(), dep[a_, s_a_].clone()
        if work_heat is not None:
            rank_load[a_] = rank_load[a_] - float(work_heat[a_, s_a_]) + float(work_heat[c_, s_c_])
            rank_load[c_] = rank_load[c_] - float(work_heat[c_, s_c_]) + float(work_heat[a_, s_a_])
            work_heat[a_, s_a_], work_heat[c_, s_c_] = (
                work_heat[c_, s_c_].clone(),
                work_heat[a_, s_a_].clone(),
            )
        swaps += 1
        if feasible(dep):
            return dep, swaps, True
    if feasible(dep):
        return dep, swaps, True
    return dep_layer.clone(), 0, False


def repair_deployment(
    deployment: torch.Tensor,
    n_logical: int,
    heat: torch.Tensor | None = None,
    max_swaps: int = DEFAULT_MAX_SWAPS,
    old_deployment: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, int]]:
    """逐层修复整个再平衡输出。

    Args:
        deployment: [L, G, S] 逻辑专家 id 部署表（policy.rebalance_experts 输出）。
        n_logical: 逻辑专家总数。
        heat: [L, G, S] float 热度（moe_load，可选）。
        max_swaps: 单层交换预算。
        old_deployment: [L, G, S] 上周期部署表（check3 槽位守恒约束，见
            repair_layer）；None 表示不启用该约束。

    Returns:
        (修复后部署表, {"layers_repaired": x, "layers_failed": y, "total_swaps": z})
    """
    out = deployment.clone()
    stats = {"layers_repaired": 0, "layers_failed": 0, "total_swaps": 0}
    for layer_id in range(deployment.shape[0]):
        heat_layer = heat[layer_id] if heat is not None else None
        old_layer = old_deployment[layer_id] if old_deployment is not None else None
        repaired, swaps, feasible = repair_layer(
            deployment[layer_id], n_logical, heat_layer, max_swaps, old_layer
        )
        if not feasible:
            stats["layers_failed"] += 1
            continue
        if swaps > 0:
            out[layer_id] = repaired
            stats["layers_repaired"] += 1
            stats["total_swaps"] += swaps
    return out, stats
