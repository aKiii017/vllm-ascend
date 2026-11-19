# 1119 v3 批化 flush 的回归：
# 1) slot 度量下批判定（bmm 堆叠）与逐层判定逐位等价、跨步稳定；
# 2) 整缓冲单次清零后未参与层行为不变（AR 数据无陈旧残留）；
# 3) prep 重建失效：update_layer_tables 后批路径随新表重算。
# 等价性判定方法：monkeypatch _pipe_build_prep 返回 None 强制走 v2 逐层
# 路径，与批化路径同输入对比输出与判定计数。

import os
import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.eplb.lplb.planner import LplbPlanner

os.environ.setdefault("LPLB_ASCEND_SKEW_METRIC", "slot")


def _placement_to_global_map(rank_slots, n_logical):
    ep_size = len(rank_slots)
    m = torch.full((ep_size, n_logical), -1, dtype=torch.int32)
    for r, slots in enumerate(rank_slots):
        for slot, e in enumerate(slots):
            m[r, e] = slot
    return m


def _two_layer_case():
    rank_slots = [
        [0, 1, 4],
        [2, 3, 4],
        [4, 5, 0],
        [6, 7, 2],
    ]
    global_map = _placement_to_global_map(rank_slots, n_logical=8)
    log2phy = torch.tensor([0, 1, 3, 4, 2, 7, 9, 10], dtype=torch.int32)
    return global_map, log2phy


def _make_planner(threshold, batch=True):
    planner = LplbPlanner(
        SimpleNamespace(
            lplb_min_tokens=0,
            lplb_dikin_iters=5,
            lplb_debug=False,
            lplb_use_npu_solve=False,
            lplb_use_npu_count_map=False,
            lplb_refine_from=1,
            lplb_skew_threshold=threshold,
            lplb_skew_recheck_steps=3,
            lplb_skew_metric="slot",
        )
    )
    planner.pipelined = True
    if not batch:
        planner._pipe_build_prep = lambda device: None  # 强制 v2 逐层路径
    global_map, log2phy = _two_layer_case()
    layers = []
    for _ in range(2):
        layers.append(SimpleNamespace(
            global_expert_map=global_map.clone(),
            log2phy=log2phy.clone(),
            get_log2phy_map=lambda: log2phy.clone(),
        ))
    planner.build_all_layers(layers)
    planner.update_layer_tables(0, global_map, log2phy.clone(), heat=torch.ones(8))
    planner.update_layer_tables(1, global_map, log2phy.clone(), heat=torch.ones(8))
    return planner


def _concentrated():
    return torch.zeros(64, 2, dtype=torch.int64)


def _uniform_exact():
    flat = torch.repeat_interleave(torch.arange(8), 16)
    return flat.reshape(-1, 2).contiguous()


def _run_step(planner, batch):
    return [planner.redirect(0, batch, True, None),
            planner.redirect(1, batch, True, None)]


class TestPipelinedBatchFlush(unittest.TestCase):

    def test_batched_verdict_equivalence(self):
        """批化判定与逐层判定：同输入 → 同输出、同判定计数（slot 度量）。"""
        for threshold in (0.0, 1.2, 2.0, 3.0):
            a = _make_planner(threshold, batch=True)
            b = _make_planner(threshold, batch=False)
            for batch in (_concentrated(), _concentrated(), _uniform_exact(),
                          _uniform_exact(), _concentrated()):
                oa, ob = _run_step(a, batch), _run_step(b, batch)
                for x, y in zip(oa, ob):
                    self.assertEqual(x is None, y is None, threshold)
                    if x is not None:
                        self.assertTrue(torch.equal(x, y), threshold)
            for key in ("skew_pass", "skew_below"):
                self.assertEqual(a.gate_reject.get(key, 0), b.gate_reject.get(key, 0),
                                 (threshold, key))

    def test_whole_buffer_zero_no_stale_rows(self):
        """整缓冲清零：只计一层时另一层行必须为 0（AR 无陈旧混入）。"""
        p = _make_planner(0.0)
        _run_step(p, _concentrated())
        p.redirect(0, _concentrated(), True, None)  # 触发 flush（层号回卷）
        # 步 2 只有层 0 计数；层 1 行在 flush 后必须保持 0
        self.assertEqual(int(p._pipe_buf[1].sum()), 0)
        self.assertIn(0, p._pipe_fresh)
        self.assertNotIn(1, p._pipe_fresh)

    def test_prep_invalidated_on_rebuild(self):
        """表重建后 prep 必须重建（放置变了判定矩阵随之变）。"""
        p = _make_planner(2.0)
        _run_step(p, _concentrated())
        _run_step(p, _concentrated())
        self.assertIsNotNone(p._pipe_prep)
        old_stack = p._pipe_prep["slot_stack"]
        global_map, log2phy = _two_layer_case()
        p.update_layer_tables(0, global_map, log2phy.clone(), heat=torch.ones(8))
        self.assertIsNone(p._pipe_prep)  # 已失效
        _run_step(p, _concentrated())
        self.assertIsNotNone(p._pipe_prep)
        self.assertFalse(p._pipe_prep["slot_stack"] is old_stack)


if __name__ == "__main__":
    unittest.main()
