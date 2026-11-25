# SPDX-License-Identifier: Apache-2.0
"""FlowAwareEplb 结构判定与采用判据回归（2026-11-16 S2 排查修复）。

背景：在线默认放置的 L11 带 8 条 (r0,r7) 平行边（边集度超限 →
build_npu_view=None → 层不可映射），而均匀分担记账下该病态结构
"显得"均衡（死副本白分走一半热度），_flowaware_layer 的修复结构
（分散边、可映射）反因记账 max 略高被采用判据否决——修复后结构
合法性为一票否决：初始不可映射且修复可映射时无条件采用。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vllm_ascend.eplb.core.initial_layout import build_distributed_initial_expert_map
from vllm_ascend.eplb.core.policy.policy_flow_aware import FlowAwareEplb, _edges_mappable
from vllm_ascend.eplb.lplb.tables import layer_mappable


def _ring_dep() -> np.ndarray:
    """每 rank 9 槽：[8r+7] + [8(r+1)+i]——完美匹配环（度恰 2，可映射）。"""
    dep = np.zeros((8, 9), dtype=np.int64)
    for r in range(8):
        dep[r] = [(8 * r + 7) % 64] + [(8 * (r + 1) + i) % 64 for i in range(8)]
    return dep


def _parallel_dep() -> np.ndarray:
    """8 条 (r0,r7) 平行边（度 8 超限，不可映射）——在线默认放置 L11 形态。

    r0 = [x, 0..7]，r1-r6 = 8 个互异原件，r7 = [y, 0..7 再现]。
    """
    dep = np.zeros((8, 9), dtype=np.int64)
    dep[0] = [63] + list(range(8))
    e = 8
    for r in range(1, 7):
        dep[r] = list(range(e, e + 9))
        e += 9
    dep[7] = [62] + list(range(8))
    return dep


def test_edges_mappable_ring() -> None:
    assert _edges_mappable(_ring_dep())


def test_edges_mappable_parallel_rejected() -> None:
    assert not _edges_mappable(_parallel_dep())


def test_adoption_overrides_balance_on_unmappable() -> None:
    """S2 复现：不可映射输入 × 任意热度 → 输出必须可映射。"""
    g = torch.Generator().manual_seed(7)
    wl = (torch.rand(1, 8, 9, generator=g) * 1000 + 1).numpy()
    p = FlowAwareEplb()
    out = np.array(p.rebalance_experts(torch.from_numpy(_parallel_dep()[None].copy()),
                                       torch.from_numpy(wl))[-1])
    assert _edges_mappable(out[0]), "不可映射输入经重放置后必须可映射"


def test_adoption_keeps_idempotence() -> None:
    """可映射输入不受影响：连续两轮输出稳定（幂等基线不回归）。"""
    g = torch.Generator().manual_seed(3)
    wl = (torch.rand(1, 8, 9, generator=g) * 1000 + 1).numpy()
    p = FlowAwareEplb()
    o1 = np.array(p.rebalance_experts(torch.from_numpy(_ring_dep()[None].copy()),
                                      torch.from_numpy(wl))[-1])
    assert _edges_mappable(o1[0])
    o2 = np.array(p.rebalance_experts(torch.from_numpy(o1.copy()),
                                      torch.from_numpy(wl))[-1])
    assert _edges_mappable(o2[0])


def _start_dep(num_redundant: int, spread: bool) -> np.ndarray:
    """64 路由专家 + num_redundant 副本在 EP8 的一层放置。

    spread=False：vLLM 默认放置（副本尾部堆叠在最后几张卡）；spread=True：分散初始放置。
    """
    if spread:
        return np.array(build_distributed_initial_expert_map(64, num_redundant, 8), dtype=np.int64).reshape(8, -1)
    num_physical = 64 + num_redundant
    return np.array(
        [[p % 64 for p in range(r * num_physical // 8, (r + 1) * num_physical // 8)] for r in range(8)],
        dtype=np.int64,
    )


@pytest.mark.parametrize("num_redundant", [8, 16])
@pytest.mark.parametrize("spread", [False, True])
def test_rebalanced_layers_stay_mappable(num_redundant: int, spread: bool) -> None:
    """冗余 8 / 16：默认放置或分散放置出发，连续 3 个 EPLB 周期后每层边集都可被内核定向（不丢边）。"""
    dep = _start_dep(num_redundant, spread)
    g = torch.Generator().manual_seed(11)
    workload = torch.rand(1, 8, dep.shape[1], generator=g) * 1000 + 1
    policy = FlowAwareEplb()
    placement = torch.from_numpy(dep[None].copy())
    for _ in range(3):
        placement = np.array(policy.rebalance_experts(placement, workload)[-1])
        layer = placement[0]
        counts = np.bincount(layer.reshape(-1), minlength=64)
        assert counts.min() >= 1 and counts.max() <= 2, "每个专家应保持 1 或 2 个实例"
        assert layer_mappable(torch.from_numpy(layer), 64, 8), (
            f"重放置后不可映射：冗余 {num_redundant}，spread={spread}"
        )
        placement = torch.from_numpy(placement.copy())


def test_normalization_moves_a_movable_original_before_relabeling() -> None:
    """出让方同时有可迁的单实例原件、和接收方上恰有副本的已复制原件时，先真迁移。

    只换记账（接收方的副本槽升格为原件槽）会改变后面的导出选择：合成热度下重排后的
    账面不均衡 1.208，真迁移是 1.073。
    """
    policy = FlowAwareEplb()
    policy.num_original_experts, policy.num_ranks, policy.num_experts_per_rank = 64, 8, 10
    dep = _start_dep(16, True)
    home_slots, copy_slots = policy._split_home_and_copy_slots(dep)
    assert [len(home_slots[r]) for r in range(8)] == [10, 9, 8, 8, 8, 8, 7, 6], "rank 主序首现口径下原件数不均"
    new_dep, homes, _ = policy._normalize_home_counts(dep.copy(), torch.ones(64), home_slots, copy_slots)
    assert sorted(len(homes[r]) for r in range(8)) == [8] * 8
    # 接收方（rank 7）的原件数最少、且它的副本槽里恰有出让方已复制原件的副本。应真迁移：rank 7 上出现
    # rank 0 / rank 1 迁出的单实例原件；只换记账则实例都不动
    arrived = set(new_dep[7].tolist()) - set(dep[7].tolist())
    assert arrived == {2, 10}, f"应真迁移，而不是把 rank 7 的副本槽升格为原件槽（rank 7 新出现的专家：{arrived}）"
    assert np.bincount(dep.reshape(-1), minlength=64)[[2, 10]].tolist() == [1, 1]
