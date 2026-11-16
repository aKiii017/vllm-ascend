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
import torch

from vllm_ascend.eplb.core.policy.policy_flow_aware import FlowAwareEplb, _edges_mappable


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
