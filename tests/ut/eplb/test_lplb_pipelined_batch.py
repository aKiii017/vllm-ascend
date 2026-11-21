# 1119 v3 批化 flush 的回归（2026-11-21 门控移除后保留批化本体覆盖）：
# 1) 批化路径与 v2 逐层路径同输入 → 同输出；
# 2) 整缓冲单次清零后未参与层行为不变（AR 数据无陈旧残留）；
# 3) prep 重建失效：update_layer_tables 后批路径随新表重算。
# 等价性判定方法：monkeypatch _pipe_build_prep 返回 None 强制走 v2 逐层路径。

import os
import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.eplb.lplb.planner import LplbPlanner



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


def _make_planner(batch=True):
    planner = LplbPlanner(
        SimpleNamespace(
            lplb_min_tokens=0,
            lplb_dikin_iters=5,
            lplb_debug=False,
            lplb_use_npu_solve=False,
            lplb_use_npu_count_map=False,
            lplb_refine_from=1,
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

    def test_batched_vs_perlayer_equivalence(self):
        """批化路径与 v2 逐层路径：同输入 → 同输出。"""
        a = _make_planner(batch=True)
        b = _make_planner(batch=False)
        for batch in (_concentrated(), _concentrated(), _uniform_exact(),
                      _uniform_exact(), _concentrated()):
            oa, ob = _run_step(a, batch), _run_step(b, batch)
            for x, y in zip(oa, ob):
                self.assertEqual(x is None, y is None)
                if x is not None:
                    self.assertTrue(torch.equal(x, y))

    def test_whole_buffer_zero_no_stale_rows(self):
        """整缓冲清零：只计一层时另一层行必须为 0（AR 无陈旧混入）。"""
        p = _make_planner()
        _run_step(p, _concentrated())
        p.redirect(0, _concentrated(), True, None)  # 触发 flush（层号回卷）
        # 步 2 只有层 0 计数；层 1 行在 flush 后必须保持 0
        self.assertEqual(int(p._pipe_buf[1].sum()), 0)
        self.assertIn(0, p._pipe_fresh)
        self.assertNotIn(1, p._pipe_fresh)

    def test_prep_invalidated_on_rebuild(self):
        """表重建后 prep 必须重建（堆叠索引随新表变）——需内核批化段激活
        （假视图 + _wk_buffer），否则 prep 合法保持 None。"""
        from vllm_ascend.eplb.lplb.npu_solve import NpuSolveView

        def fake_view(e, m):
            return NpuSolveView(
                dup=2,
                r2o=torch.arange(16, dtype=torch.int32).reshape(8, 2) % 8,
                phy2log=torch.zeros(8 * 34, dtype=torch.int32),
                ratio_idx=torch.arange(e, dtype=torch.int64),
                flip=torch.tensor([k % 2 == 0 for k in range(e)]),
                edge_o=torch.zeros(e, dtype=torch.int64),
                edge_c=torch.zeros(e, dtype=torch.int64),
                edge_color=torch.zeros(e, dtype=torch.int64),
                wk_idx=torch.arange(m, dtype=torch.int64),
                wk_src=torch.arange(m, dtype=torch.int64) % 8,
                wk_scale=torch.ones(m, dtype=torch.float32),
            )

        p = _make_planner()
        p._wk_buffer = torch.zeros(512, dtype=torch.int32)
        p._npu_avail = torch.zeros(1, dtype=torch.int32)
        p._solve_extra = ()
        p.npu_views = {0: fake_view(3, 5), 1: fake_view(5, 3)}
        _run_step(p, _concentrated())
        _run_step(p, _concentrated())
        self.assertIsNotNone(p._pipe_prep)
        old_wk = p._pipe_prep["wk"]
        global_map, log2phy = _two_layer_case()
        p.update_layer_tables(0, global_map, log2phy.clone(), heat=torch.ones(8))
        self.assertIsNone(p._pipe_prep)  # 已失效
        p.npu_views = {0: fake_view(3, 5), 1: fake_view(5, 3)}  # 重建后视图恢复
        _run_step(p, _concentrated())
        self.assertIsNotNone(p._pipe_prep)
        self.assertFalse(p._pipe_prep["wk"] is old_wk)


if __name__ == "__main__":
    unittest.main()


class TestBatchHelpers(unittest.TestCase):
    """批化 helper 的堆叠/补齐算术（1119 v3 首上卡事故回归：提取处 1D/2D
    where 形状错，CPU UT 无内核未覆盖 → 本测试直测 helper，不依赖内核）。"""

    def _planner_with_fake_views(self, views):
        p = _make_planner()
        p._wk_buffer = torch.zeros(512, dtype=torch.int32)  # 手动开启内核档缓冲
        p._npu_avail = torch.zeros(1, dtype=torch.int32)
        p._solve_extra = ()
        p.npu_views = dict(views)
        return p

    def test_batch_helpers_shapes_and_values(self):
        from vllm_ascend.eplb.lplb.npu_solve import NpuSolveView

        def fake_view(e, m):
            return NpuSolveView(
                dup=2,
                r2o=torch.arange(16, dtype=torch.int32).reshape(8, 2) % 8,
                phy2log=torch.zeros(8 * 34, dtype=torch.int32),
                ratio_idx=torch.arange(e, dtype=torch.int64),
                flip=torch.tensor([k % 2 == 0 for k in range(e)]),
                edge_o=torch.zeros(e, dtype=torch.int64),
                edge_c=torch.zeros(e, dtype=torch.int64),
                edge_color=torch.zeros(e, dtype=torch.int64),
                wk_idx=torch.arange(m, dtype=torch.int64),
                wk_src=torch.arange(m, dtype=torch.int64) % 8,
                wk_scale=torch.ones(m, dtype=torch.float32),
            )

        # 两层 E/M 故意不齐（e=3/m=5 vs e=5/m=3）→ 覆盖 padding 路径
        p = self._planner_with_fake_views({0: fake_view(3, 5), 1: fake_view(5, 3)})
        prep = p._pipe_build_prep(torch.device("cpu"))
        self.assertIsNotNone(prep)
        self.assertIn("wk", prep)

        # wk 填充：层 0 取 wf[0][:5]，层 1 取 wf[1][:3]，垃圾列恒 0
        wf = torch.arange(16, dtype=torch.float32).reshape(2, 8)
        LplbPlanner._pipe_batch_fill_wk(wf, prep)
        wk_row = prep["wk"]
        self.assertEqual(wk_row[0, :5].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(wk_row[1, :3].tolist(), [8, 9, 10])
        n_log = wk_row.shape[1] - 1
        self.assertEqual(int(wk_row[:, n_log].sum()), 0)  # 垃圾列未被污染
        self.assertEqual(int(wk_row[0, 5:].sum()), 0)     # 层 0 padding 位为 0

        # 提取：probs[i, j] = i*100 + j，逐边期望 = flip ? 1-p : p（独立重算）
        prep["probs"] = torch.tensor(
            [[float(i * 100 + j) for j in range(prep["probs"].shape[1])] for i in range(2)])
        r = LplbPlanner._pipe_batch_extract(prep)
        self.assertEqual(r.shape, prep["flipb"].shape)  # 事故点：必须是 [n, e_max] 二维
        for i, e in enumerate((3, 5)):
            for k in range(e):
                pv = i * 100.0 + k
                want = (1.0 - pv) if k % 2 == 0 else pv
                self.assertAlmostEqual(float(r[i, k]), want, places=5)


class TestMapBufPersistence(unittest.TestCase):
    """v4 持久 map 缓冲：重复调用输出恒等（无残留态）+ 表重建失效重建。"""

    def test_repeated_calls_identical(self):
        a = _make_planner()
        for _ in range(2):
            _run_step(a, _concentrated())  # 预热：越过首步无 ratio 的冷启动
        outs1 = [_run_step(a, _concentrated()) for _ in range(3)]
        outs2 = [_run_step(a, _concentrated()) for _ in range(3)]
        for x, y in zip(outs1, outs2):
            for u, v in zip(x, y):
                self.assertEqual(u is None, v is None)
                if u is not None:
                    self.assertTrue(torch.equal(u, v))
        self.assertTrue(a._map_bufs)  # 缓冲已建立且被复用

    def test_map_bufs_invalidated_on_rebuild(self):
        p = _make_planner()
        _run_step(p, _concentrated())
        _run_step(p, _concentrated())
        self.assertTrue(p._map_bufs)
        old = p._map_bufs.get(0)
        global_map, log2phy = _two_layer_case()
        p.update_layer_tables(0, global_map, log2phy.clone(), heat=torch.ones(8))
        self.assertNotIn(0, p._map_bufs)  # 已失效
        _run_step(p, _concentrated())
        self.assertIsNot(p._map_bufs.get(0), old)  # 重建后是新缓冲
