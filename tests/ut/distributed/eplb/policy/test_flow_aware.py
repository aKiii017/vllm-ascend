# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlowAwareEplb（eplb_policy_type=4）单测：环语义冗余放置。

覆盖：放置合法性（专家全放置/实例 ≤2/同 rank 无重复）、D=1 边结构
（build_npu_view 全层可映射且模板 D=1）、冷启动收敛、幂等、均匀热度
不动的稳定性门控。全部 CPU 合成数据，不依赖 NPU 设备。
"""

import numpy as np
import pytest
import torch

from vllm_ascend.eplb.core.policy.policy_flow_aware import FlowAwareEplb
from vllm_ascend.eplb.lplb.npu_solve import build_npu_view
from vllm_ascend.eplb.lplb.tables import build_layer_tables

NUM_RANKS = 8
NUM_SLOTS = 9
NUM_EXPERTS = 64
NUM_LAYERS = 4


def make_default_placement() -> np.ndarray:
    """vllm 默认冗余放置：rank r = [8r+7, 8(r+1)..8(r+1)+7]（环）。"""
    dep = np.zeros((NUM_LAYERS, NUM_RANKS, NUM_SLOTS), dtype=np.int64)
    for r in range(NUM_RANKS):
        block = [(8 * r + 7) % NUM_EXPERTS] + [(8 * (r + 1) + i) % NUM_EXPERTS for i in range(8)]
        dep[:, r, :] = np.array(block)
    return dep


def make_skewed_heat(seed: int = 0) -> np.ndarray:
    """块状热点：每层不同 rank 的专家群叠加偏热（聚合热形态）。"""
    rng = np.random.default_rng(seed)
    wl = rng.uniform(0.1, 1.0, size=(NUM_LAYERS, NUM_EXPERTS))
    for layer in range(NUM_LAYERS):
        hot = (layer * 3) % NUM_RANKS
        wl[layer, hot * 8 : hot * 8 + 8] *= 20.0
    return wl


def to_slot_heat(dep: np.ndarray, wl: np.ndarray) -> np.ndarray:
    """逐专家热度 → 原件槽位热度（静态绑定语义：副本槽为 0，聚合不膨胀）。"""
    sh = np.zeros_like(dep, dtype=np.float64)
    for layer in range(dep.shape[0]):
        seen: set[int] = set()
        for rank in range(dep.shape[1]):
            for slot in range(dep.shape[2]):
                e = int(dep[layer][rank][slot])
                if e not in seen:
                    seen.add(e)
                    sh[layer][rank][slot] = wl[layer][e]
    return sh


def imbalance(dep: np.ndarray, wl: np.ndarray) -> float:
    """EPLB 均匀分担记账的逐层 imbalance 均值。"""
    vals = []
    for layer in range(dep.shape[0]):
        counts = np.bincount(dep[layer].reshape(-1), minlength=NUM_EXPERTS)
        loads = np.array(
            [
                sum(wl[layer][e] / max(counts[e], 1) for e in dep[layer][rank])
                for rank in range(NUM_RANKS)
            ]
        )
        vals.append(loads.max() / max(loads.mean(), 1e-9))
    return float(np.mean(vals))


def run_policy(dep: np.ndarray, wl: np.ndarray) -> tuple[np.ndarray, int]:
    policy = FlowAwareEplb()
    change, _, new = policy.rebalance_experts(
        torch.from_numpy(dep.copy()), torch.from_numpy(to_slot_heat(dep, wl).copy())
    )
    return np.array(new), change


def rank_exports(dep_layer: np.ndarray) -> np.ndarray:
    """rank 主序首现 = 原件（tables.py 物理id最小同口径）；每 rank 的导出数。"""
    seen: dict[int, int] = {}
    exports = np.zeros(NUM_RANKS, dtype=int)
    for rank in range(NUM_RANKS):
        for slot in range(NUM_SLOTS):
            e = int(dep_layer[rank][slot])
            if e in seen:
                exports[seen[e]] += 1
            else:
                seen[e] = rank
    return exports


def assert_valid_placement(new: np.ndarray) -> None:
    for layer in range(new.shape[0]):
        flat = new[layer].reshape(-1)
        counts = np.bincount(flat, minlength=NUM_EXPERTS)
        assert counts.min() >= 1, f"layer {layer}: expert lost"
        assert counts.max() <= 2, f"layer {layer}: expert has >2 instances"
        for rank in range(NUM_RANKS):
            assert len(set(new[layer][rank].tolist())) == NUM_SLOTS, (
                f"layer {layer} rank {rank}: duplicated expert on same rank"
            )


def solve_template_d(new: np.ndarray, wl: np.ndarray) -> list[int]:
    """逐层 build_npu_view 的模板档 D（-1 = 不可映射）。"""
    ds = []
    for layer in range(new.shape[0]):
        gem = torch.full((NUM_RANKS, NUM_EXPERTS), -1, dtype=torch.int64)
        for rank in range(NUM_RANKS):
            for slot in range(NUM_SLOTS):
                gem[rank, new[layer][rank][slot]] = slot
        l2p = torch.tensor(
            [
                int((gem[:, e] >= 0).nonzero()[0]) * NUM_SLOTS
                + int(gem[(gem[:, e] >= 0).nonzero()[0], e])
                for e in range(NUM_EXPERTS)
            ],
            dtype=torch.int32,
        )
        view = build_npu_view(build_layer_tables(gem, l2p))
        ds.append(int(view.r2o.shape[1]) if view is not None else -1)
    return ds


def test_cold_start_balances_and_keeps_d1():
    dep = make_default_placement()
    wl = make_skewed_heat()
    new, change = run_policy(dep, wl)
    assert change == 1
    assert_valid_placement(new)
    assert imbalance(new, wl) < imbalance(dep, wl)
    ds = solve_template_d(new, wl)
    assert all(d == 1 for d in ds), f"D 模板应为全 1，实际 {ds}"


def test_idempotent_at_fixed_point():
    dep = make_default_placement()
    wl = make_skewed_heat()
    new1, _ = run_policy(dep, wl)
    for _ in range(3):  # 固定点迭代收敛
        new1, _ = run_policy(new1, wl)
    new2, _ = run_policy(new1, wl)
    assert int((new1 != new2).sum()) == 0


def test_uniform_heat_is_stable():
    dep = make_default_placement()
    wl = np.ones((NUM_LAYERS, NUM_EXPERTS))
    new, change = run_policy(dep, wl)
    assert change == 0
    assert int((new != dep).sum()) == 0, "均匀热度（imbalance < 阈值）不应移动"


def test_drift_follows_new_hot_ranks():
    """A 族热度收敛后切 B 族热度：新热 rank 必须获得分流通道（出边覆盖）。

    单轮切换存在方向翻转瞬态（副本落在更低 rank 时出口信用翻转，下一轮
    自愈），断言按收敛后（2 轮）放置检查。
    """
    dep = make_default_placement()
    wl_a = make_skewed_heat(seed=1)
    cur, _ = run_policy(dep, wl_a)
    for _ in range(2):
        cur, _ = run_policy(cur, wl_a)

    wl_b = make_skewed_heat(seed=2)  # 热点 rank 不同
    cur, _ = run_policy(cur, wl_b)
    for _ in range(2):  # 收敛
        cur, _ = run_policy(cur, wl_b)
    assert_valid_placement(cur)
    ds = solve_template_d(cur, wl_b)
    assert all(d == 1 for d in ds)

    # 每个热 rank（静态绑定口径负载 > 均值）至少 1 条出边：出口存在性
    for layer in range(cur.shape[0]):
        home: dict[int, int] = {}
        for rank in range(NUM_RANKS):
            for slot in range(NUM_SLOTS):
                e = int(cur[layer][rank][slot])
                home.setdefault(e, rank)
        static_loads = np.zeros(NUM_RANKS)
        for e, h in home.items():
            static_loads[h] += wl_b[layer][e]
        exports = rank_exports(cur[layer])
        for rank in range(NUM_RANKS):
            if static_loads[rank] > static_loads.mean() * 1.05:
                assert exports[rank] >= 1, (
                    f"layer {layer} rank {rank} 偏热但无出边（出口存在性破坏）"
                )


def test_undirected_degree_bounded():
    """D=1 的真实结构前提：边二分图每 rank 无向关联度 ≤2（内核可定向）。"""
    dep = make_default_placement()
    wl = make_skewed_heat(seed=3)
    new, _ = run_policy(dep, wl)
    for layer in range(new.shape[0]):
        deg = np.zeros(NUM_RANKS, dtype=int)
        for e in range(NUM_EXPERTS):
            pos = [rank for rank in range(NUM_RANKS) if e in new[layer][rank]]
            if len(pos) == 2:
                deg[pos[0]] += 1
                deg[pos[1]] += 1
        assert deg.max() <= 2, f"layer {layer} 有 rank 无向度 >2: {deg}"
