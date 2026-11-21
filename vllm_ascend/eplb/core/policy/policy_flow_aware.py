# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""B 档通道感知冗余放置（LPLB 配套，eplb_policy_type=4）。

SwiftBalancer 三缺陷（2026-11-14 LP 流分解定论，同根：放置不感知流量方向）：
①出口存在性：全局 top-k 选重复抓不到"聚合型热 rank"（若干次热专家叠加成
  热 rank，其专家无一获副本）→ LPLB 对该 rank 无分流通道；
②出口方向：副本按空位/最小负载落点，不看接收方相对冷热，relief 可落在
  仍然偏热的 rank；
③入口污染：热 rank 承接他人副本，EPLB 均匀分担记账下进一步抬高其负载。

本策略（环语义冗余）：
- 每 rank（而非全局）选 top-1 导出 → 任何 rank 变热必有出边（修①）；
- 副本落点按投影负载升序贪心（冷向落点，修②③）：导出按热度降序处理，
  每次选投影负载最低的接收 rank；
- 每 rank 出度 ≤1、入度 ≤1（均匀冗余槽部署下为完美匹配）→ LPLB solve
  内核 D=1 模板（实测 225µs/层 档，vs 自由放置 2-染色 D=2 478µs/层）；
- 保留：槽位纪律（constraint_expert_local_exchange，D2D 移动最小化）、
  kMaxInstancesPerExpert=2（LPLB 内核几何上限）。
  去掉：方向盲的 swap 阶段——放置层只负责提供通道，负载均衡交给 LPLB
  步级 α（LP 逐 batch 精确分流）。

离线回放验证见 lplb-work/dsv2lite/scripts/test_flowaware_offline.py。
"""

from collections import defaultdict

import numpy as np
import torch

from .policy_swift_balancer import SwiftBalanceEplb

# 每个 rank 的导出边数：1 条（环语义）。出度 >1 会把边集推向 D=2 模板。
_EXPORTS_PER_RANK = 1


def _edges_mappable(cur_layer_deployment: np.ndarray) -> bool:
    """单层放置的边集可映射性（build_npu_view 前置的轻量判定）。

    无向关联度 ≤2（每无序端点对至多 2 条平行边且每 rank 关联边数 ≤2）
    时边集为路径/环并集，内核视图恒可构建；否则 D 模板无解
    （2026-11-16 S2 排查：在线默认放置 L11 的 8 条 (r0,r7) 平行边
    使 build_npu_view=None，层退化为不可映射）。
    """
    num_ranks, num_slots = cur_layer_deployment.shape
    home: dict[int, int] = {}
    extra: dict[int, list[int]] = {}
    for rank in range(num_ranks):
        for slot in range(num_slots):
            e = int(cur_layer_deployment[rank][slot])
            if e in home:
                extra.setdefault(e, []).append(rank)
            else:
                home[e] = rank
    degree = np.zeros(num_ranks, dtype=np.int64)
    for e, ranks in extra.items():
        if len(ranks) != 1:
            continue  # ≥3 实例出域专家不构成边
        a, b = home[e], ranks[0]
        degree[a] += 1
        degree[b] += 1
    return bool(degree.max() <= 2)


class FlowAwareEplb(SwiftBalanceEplb):
    """通道感知冗余放置：per-rank top-1 导出 + 冷向落点，保持边集匹配结构。"""

    def __init__(self):
        super().__init__()
        # 环语义下任意 (源 rank, 接收 rank) 对至多 1 条边，通信对上限天然满足
        self.num_max_com = 1

    # ---------------- 单层核心 ----------------

    @staticmethod
    def _split_home_and_copy_slots(
        cur_layer_deployment: np.ndarray,
    ) -> tuple[dict[int, list[int]], list[tuple[int, int]]]:
        """rank 主序扫描：每专家首现位为原件，其余为副本槽。

        扫描序与 tables.py 原件判定一致（物理 id 最小 = rank 序优先）——
        槽位主序（SwiftBalancer statistics 同款）在对齐重排后会把边方向
        翻转，导致某 rank 被误判为双副本槽、下一轮导出装不下（跨轮结构
        不稳定）。rank 主序下原件归属只由 rank 序决定，跨轮稳定。

        Returns:
            home_slots: rank -> 原件槽位列表
            copy_slots: [(rank, slot)] 副本槽位（新副本的落点池）
        """
        num_ranks, num_slots = cur_layer_deployment.shape
        home_slots: dict[int, list[int]] = defaultdict(list)
        copy_slots: list[tuple[int, int]] = []
        seen: set[int] = set()
        for rank in range(num_ranks):
            for slot in range(num_slots):
                expert_id = int(cur_layer_deployment[rank][slot])
                if expert_id in seen:
                    copy_slots.append((rank, slot))
                else:
                    seen.add(expert_id)
                    home_slots[rank].append(slot)
        return home_slots, copy_slots

    def _instance_loads(
        self, cur_layer_deployment: np.ndarray, cur_layer_workload: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """EPLB 均匀分担记账：实例负载 = 专家热度/实例数。

        Returns:
            loads: [num_ranks] 每 rank 负载
            per_inst: [n_logical] 每实例负载
        """
        counts = np.bincount(
            cur_layer_deployment.reshape(-1).astype(np.int64), minlength=self.num_original_experts
        )
        per_inst = cur_layer_workload / np.maximum(counts, 1)
        loads = np.zeros(self.num_ranks, dtype=np.float64)
        for rank in range(self.num_ranks):
            for slot in range(self.num_experts_per_rank):
                loads[rank] += per_inst[int(cur_layer_deployment[rank][slot])]
        return loads, per_inst

    def _select_exports(
        self,
        home_slots: dict[int, list[int]],
        cur_layer_deployment: np.ndarray,
        cur_layer_workload: np.ndarray,
        frozen: set[int] = frozenset(),
    ) -> list[tuple[int, int, float]]:
        """每 rank 选 top-1 导出专家（原件热度最高者）。

        不按输入表实例数过滤——副本槽全量重分配后输入计数不代表输出状态
        （输入里已复制的专家，其副本槽被释放后同样可导出）。仅 kept 旧边
        的专家（frozen）在输出中保持 2 实例，不得再导出。
        原件唯一 → 各 rank 候选天然互不相同，无跨 rank 冲突。
        Returns: [(home_rank, expert_id, heat)]，热度降序、expert_id 升序（确定性）。
        """
        exports: list[tuple[int, int, float]] = []
        for rank in range(self.num_ranks):
            best: tuple[tuple[float, int], int] | None = None
            for slot in sorted(home_slots[rank]):
                expert_id = int(cur_layer_deployment[rank][slot])
                if expert_id in frozen:
                    continue
                key = (-float(cur_layer_workload[expert_id]), expert_id)
                if best is None or key < best[0]:
                    best = (key, expert_id)
            if best is not None:
                exports.append((rank, best[1], -best[0][0]))
        exports.sort(key=lambda x: (-x[2], x[1]))
        return exports[: self.num_ranks * _EXPORTS_PER_RANK]

    def _assign_coldward(
        self,
        exports: list[tuple[int, int, float]],
        copy_slots: list[tuple[int, int]],
        base_loads: np.ndarray,
        cur_layer_deployment: np.ndarray,
        cur_layer_workload: np.ndarray,
    ) -> dict[int, tuple[int, int]]:
        """冷向落点：导出按热度降序，逐个投入投影负载最低的接收 rank。

        度预算（D=1 保证）：内核朝向是自由变量（orient_edges 翻转到合规），
        D=1 模板的真实条件是无向关联度 ≤2（路径/环并集）。维护每 rank
        无向度 ≤2（每 rank 恰 1 导出 + ≤1 承接副本时恒满足）；放置用
        全量回溯匹配，不可行的导出放弃（槽位保留旧内容，放置恒有效，
        度超限层自动落 D=2 模板）。

        Returns: assignment: expert_id -> (rank, slot)
        """
        loads = base_loads.astype(np.float64).copy()

        def edge_of_slot(rank: int, slot: int) -> tuple[int, int] | None:
            """该槽位当前承载的边（无序对）；单实例专家返回 None。"""
            expert_id = int(cur_layer_deployment[rank][slot])
            for other in range(self.num_ranks):
                if other == rank:
                    continue
                for s in range(self.num_experts_per_rank):
                    if int(cur_layer_deployment[other][s]) == expert_id:
                        return (min(rank, other), max(rank, other))
            return None

        degree: dict[int, int] = defaultdict(int)  # rank -> 无向关联边数

        def edge_add(a: int, b: int) -> None:
            degree[a] += 1
            degree[b] += 1

        def edge_remove(a: int, b: int) -> None:
            degree[a] -= 1
            degree[b] -= 1

        def budget_ok(a: int, b: int) -> bool:
            return degree[a] < 2 and degree[b] < 2

        # 两阶段：导出数通常等于副本槽数（每 rank 1 导出 1 槽）→ 旧边全消亡，
        # 预算从零开始。导出不足时保留最热且预算可行的旧边（连续性），
        # 其余槽位全部释放给新导出。
        n_keep = max(0, len(copy_slots) - len(exports))
        old_edges = []
        for rank, slot in copy_slots:
            edge = edge_of_slot(rank, slot)
            if edge is not None:
                heat = float(cur_layer_workload[int(cur_layer_deployment[rank][slot])])
                old_edges.append((heat, slot, edge, (rank, slot)))
        kept: set[tuple[int, int]] = set()
        for heat, _, edge, pos in sorted(old_edges, key=lambda x: (-x[0], x[3])):
            if len(kept) >= n_keep:
                break
            if budget_ok(*edge):
                edge_add(*edge)
                kept.add(pos)

        # kept 边的专家输出中保持 2 实例，不得再被导出（会叠成 3 实例）。
        # 仅导出数 < 副本槽数的退化场景会出现；受影响的 rank 本轮放弃导出。
        kept_experts = {int(cur_layer_deployment[r][s]) for r, s in kept}
        exports = [x for x in exports if x[1] not in kept_experts]

        assignment: dict[int, tuple[int, int]] = {}
        ordered = sorted(exports, key=lambda x: (-x[2], x[1]))
        pool = [
            (rank, slot)
            for rank, slot in sorted(copy_slots)
            if (rank, slot) not in kept
        ]

        # 全量回溯匹配：导出按热度降序、候选按投影负载升序尝试（首解质量
        # ≈贪心），受阻时回溯重排——项数 ≤ rank 数，代价可忽略。全放置则
        # 无游离旧边，度预算与最终表严格一致；不可行时个别导出放弃（槽位
        # 保留旧内容，放置恒有效，度超限层自动落 D=2 模板）。
        def place_all(i: int) -> bool:
            if i == len(ordered):
                return True
            home, expert_id, heat = ordered[i]
            used = set(assignment.values())
            # 同投影负载下优先 rank 更高的落点：副本落在更高 rank 时原件
            # （物理 id 小侧=静态绑定侧）留在 home，出口信用不翻转
            for rank, slot in sorted(pool, key=lambda rs: (loads[rs[0]], rs[0] < home, rs[0], rs[1])):
                if (rank, slot) in used or rank == home or not budget_ok(home, rank):
                    continue
                assignment[expert_id] = (rank, slot)
                edge_add(home, rank)
                loads[rank] += heat / 2.0
                loads[home] -= heat / 2.0
                if place_all(i + 1):
                    return True
                del assignment[expert_id]
                edge_remove(home, rank)
                loads[rank] -= heat / 2.0
                loads[home] += heat / 2.0
            return False

        place_all(0)
        return assignment

    def _pin_swap(
        self, deployment: np.ndarray, cur_layer_workload: np.ndarray
    ) -> np.ndarray:
        """钉住 swap：单实例原件专家互换降最大 rank 负载，边端点全部冻结。

        可换 = 仅 1 实例的原件专家（搬动复制专家或已复制专家会改变某 rank
        的入度/出度，破坏 D=1 匹配结构）。判据与父类 swap 一致：新最大负载
        低于当前最大负载且降幅超过 swap_threshold；确定性平局裁决。
        """
        counts = np.maximum(
            np.bincount(deployment.reshape(-1).astype(np.int64), minlength=self.num_original_experts),
            1,
        )
        swappable = counts <= 1
        loads, _ = self._instance_loads(deployment, cur_layer_workload)
        dep = deployment.copy()

        for _ in range(self.max_swap_times):
            max_rank = int(np.argmax(loads))
            best: tuple[float, int, int, int, int, int] | None = None  # (new_max, other, a, b, sa, sb)
            for other in sorted(range(self.num_ranks), key=lambda r: (loads[r], r)):
                if other == max_rank:
                    continue
                for slot_a in range(self.num_experts_per_rank):
                    a = int(dep[max_rank][slot_a])
                    if not swappable[a]:
                        continue
                    for slot_b in range(self.num_experts_per_rank):
                        b = int(dep[other][slot_b])
                        if not swappable[b]:
                            continue
                        new_max = max(loads[max_rank] - cur_layer_workload[a] + cur_layer_workload[b],
                                      loads[other] - cur_layer_workload[b] + cur_layer_workload[a])
                        if loads[max_rank] - new_max > self.swap_threshold and (
                            best is None or new_max < best[0]
                        ):
                            best = (new_max, other, a, b, slot_a, slot_b)
            if best is None:
                break
            _, other, a, b, slot_a, slot_b = best
            dep[max_rank][slot_a] = b
            dep[other][slot_b] = a
            loads[max_rank] += cur_layer_workload[b] - cur_layer_workload[a]
            loads[other] += cur_layer_workload[a] - cur_layer_workload[b]
        return dep

    def _normalize_home_counts(
        self,
        cur_layer_deployment: np.ndarray,
        cur_layer_workload: np.ndarray,
        home_slots: dict[int, list[int]],
        copy_slots: list[tuple[int, int]],
    ) -> tuple[np.ndarray, dict[int, list[int]], list[tuple[int, int]]]:
        """均匀化每 rank 原件数（结构归一）。

        vllm 默认放置（反向环）在物理 id 口径（rank 主序首现）下原件计数
        9/8×6/7 不均：某 rank 双副本槽而另一 rank 零副本槽，度预算下
        全量导出装不下（每轮必弃 1 条）。迁移超额 rank 的最冷原件到
        不足 rank 的副本槽后，每 rank 恰 8 原件 + 1 副本槽，8 导出全量
        放置恒可行（每 rank 度 = 1 导出 + 1 承接 ≤ 2）。已均匀的输入
        （SwiftBalancer/heat-ring 产物）为无操作，幂等性不受影响。
        """
        target = self.num_original_experts // self.num_ranks
        dep = cur_layer_deployment.copy()
        # 全 rank 物化（含零原件 rank）：_split_home_and_copy_slots 的
        # defaultdict 只含有原件的 rank，转普通 dict 后零原件 rank（冗余
        # 槽集中放置时出现，如冗余16 默认表下的末 rank 全副本槽）即丢失，
        # _select_exports 按 range(num_ranks) 遍历 → KeyError 使 EPLB 子
        # 进程首周期崩溃（1121 chain12 r16v3 实测，连锁导致引擎挂死）。
        # 补全后该 rank 成为归一化的合法接收方，_select_exports 空表跳过。
        homes = {r: sorted(home_slots.get(r, [])) for r in range(self.num_ranks)}
        copies = list(copy_slots)
        counts = np.bincount(
            cur_layer_deployment.reshape(-1).astype(np.int64), minlength=self.num_original_experts
        )

        def need() -> bool:
            return any(len(v) > target for v in homes.values()) and any(
                len(v) < target for v in homes.values()
            )

        while need():
            donor = max((r for r in homes if len(homes[r]) > target), key=lambda r: len(homes[r]))
            receiver = min((r for r in homes if len(homes[r]) < target), key=lambda r: len(homes[r]))
            # 只迁单实例专家：迁移已复制专家会让其边/静态绑定中途翻转（出口
            # 信用漂移、甚至同 rank 双实例）；同 rank 已有实例的也排除
            on_receiver = {int(dep[receiver][s]) for s in range(self.num_experts_per_rank)}
            movable = [
                s
                for s in homes[donor]
                if counts[int(dep[donor][s])] == 1 and int(dep[donor][s]) not in on_receiver
            ]
            dest = next((c for c in copies if c[0] == receiver), None)
            if not movable or dest is None:
                break  # 无可迁专家/无副本槽可升格，放弃归一（结构退化为 D=2 层兜底）
            moved_slot = min(
                movable, key=lambda s: (float(cur_layer_workload[int(dep[donor][s])]), s)
            )
            expert_id = int(dep[donor][moved_slot])
            dep[receiver][dest[1]] = expert_id
            homes[donor].remove(moved_slot)
            homes[receiver].append(dest[1])
            copies.remove(dest)
            copies.append((donor, moved_slot))  # 让出的槽成为副本槽（内容待分配覆盖）
        return dep, homes, copies

    def _flowaware_layer(
        self, cur_layer_deployment: np.ndarray, cur_layer_workload: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """单层环语义重放置：结构归一 + 冷向冗余分配 + 钉住 swap 深度均衡。

        Returns: (new_deployment, 新表均匀分担记账下的 最大/平均 rank 负载比)
        """
        home_slots, copy_slots = self._split_home_and_copy_slots(cur_layer_deployment)
        base_dep, home_slots, copy_slots = self._normalize_home_counts(
            cur_layer_deployment, cur_layer_workload, home_slots, copy_slots
        )
        base_loads, per_inst = self._instance_loads(base_dep, cur_layer_workload)

        exports = self._select_exports(home_slots, base_dep, cur_layer_workload)
        assignment = self._assign_coldward(
            exports, copy_slots, base_loads, base_dep, cur_layer_workload
        )

        new_deployment = base_dep.copy()
        used: set[tuple[int, int]] = set()
        for expert_id, (rank, slot) in assignment.items():
            new_deployment[rank][slot] = expert_id
            used.add((rank, slot))

        new_deployment = self._pin_swap(new_deployment, cur_layer_workload)

        loads, _ = self._instance_loads(new_deployment, cur_layer_workload)
        avg = float(cur_layer_workload.sum()) / self.num_ranks
        imbalance = float(loads.max() / avg) if abs(avg) > 1e-9 else 1.0
        return new_deployment, imbalance

    # ---------------- 入口（SwiftBalancer 同款接口） ----------------

    def rebalance_experts(
        self,
        current_expert_table: torch.Tensor,
        expert_workload: torch.Tensor,
        is_node_redundant: bool = False,
    ) -> tuple[int, np.ndarray, list[list[list[int]]]]:
        """通道感知重放置：保留父类的负载聚合/跳过判定/槽位纪律，仅替换
        单层重放置核心（环语义冗余，无 swap 阶段）。"""
        placement = current_expert_table.numpy()
        self.num_layers, self.num_ranks, self.num_experts_per_rank = placement.shape
        # num_die_per_host 来自 torch.npu.device_count()（父类）：NPU 不可见
        # （CI/离线 UT）时为 0——按单机假设退化（die=ranks → num_nodes=1，
        # 走本类核心路径），与单机服务（device_count==ranks_per_host）语义一致
        die_per_host = self.num_die_per_host if self.num_die_per_host > 0 else self.num_ranks
        self.num_nodes = self.num_ranks // die_per_host
        if self.num_nodes > 1:
            # 环语义按全机一份导出预算设计；多节点部署暂沿用父类按节点切分
            return super().rebalance_experts(current_expert_table, expert_workload, is_node_redundant)

        expert_ids, _ = np.unique(placement[0], return_counts=True)
        self.num_original_experts = len(expert_ids)
        layer_workloads = self.get_original_workload(
            placement, expert_workload.numpy(), self.num_original_experts
        )
        # 父类同款：swap 有效改进阈值 = 首层均值负载 × increment
        self.swap_threshold = float(layer_workloads[0].sum()) / self.num_ranks * self.increment

        layer_initial_imbalance = self.calculate_imbalance(placement, layer_workloads)
        new_deployment = placement.copy()

        for layer in range(self.num_layers):
            if layer_initial_imbalance[layer] < self.imbalance_threshold:
                continue
            new_layer, after_imbalance = self._flowaware_layer(placement[layer], layer_workloads[layer])
            # 采用判据 = 均衡改善 或 结构修复优先：初始放置边集不可映射
            # （平行边超限，均匀分担记账下它反而常"显得"均衡——死副本白分
            # 走一半热度，而真实路由全走原件，2026-11-16 S2 排查 L11 实录）
            # 时无条件采用修复版，通道可映射性不被均衡微降否决。
            if after_imbalance < layer_initial_imbalance[layer] or (
                not _edges_mappable(placement[layer]) and _edges_mappable(new_layer)
            ):
                new_deployment[layer] = new_layer

        self.constraint_expert_local_exchange(placement, new_deployment)

        # 变化判据/优先级：均匀分担记账下每层最大 rank 负载的前后比（父类口径）
        ratios: list[float] = []
        before_total = 0.0
        after_total = 0.0
        for layer in range(self.num_layers):
            before_loads, _ = self._instance_loads(placement[layer], layer_workloads[layer])
            after_loads, _ = self._instance_loads(new_deployment[layer], layer_workloads[layer])
            b = float(before_loads.max())
            a = float(after_loads.max())
            ratios.append(a / b if b > 0 else 1.0)
            before_total += b
            after_total += a
        change = 1 if before_total > 0 and after_total < 0.95 * before_total else 0

        return change, np.argsort(ratios), new_deployment.tolist()
