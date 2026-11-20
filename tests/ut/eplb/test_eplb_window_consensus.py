# 1119 EPLB 换表窗口共识修复的回归测试（fa1-3 挂死 RCA）。
# 机理：update_info 队列下发 + 热度期计数器条件推进 → 两 rank 换表窗口
# 错位 → 混合表状态跨 rank 不一致 → LPLB 判定翻转分歧 → count-AR 参与
# 不齐挂死。修复 = 消费 update_info 时 all_reduce 共识 + cur_iterations
# 归一到窗口前一拍。本测试用模拟 dist 验证状态机语义（真实同步由卡上
# 对抗矩阵验收）。

import unittest
from types import SimpleNamespace

import torch

import vllm_ascend.eplb.eplb_updator as upd
from vllm_ascend.eplb.eplb_updator import EplbUpdator

HEAT, ALGO, NLAYER = 10, 2, 26


def _make_updator(cur_iter, n_infos=NLAYER, world=8, ar_result=None):
    u = object.__new__(EplbUpdator)
    u.expert_heat_collection_interval = HEAT
    u.algorithm_execution_interval = ALGO
    u.cur_iterations = cur_iter
    u.device = torch.device("cpu")
    u.comm_group = SimpleNamespace(device_group=SimpleNamespace(world_size=world))
    u.update_info_all = [object() for _ in range(n_infos)]
    u.eplb_process = SimpleNamespace(
        block_update_q=SimpleNamespace(get=lambda: list(u.update_info_all)),
        shared_dict={},
        planner_q=SimpleNamespace(put=lambda x: None),
    )
    u.eplb_loader = SimpleNamespace(state="WAITING")
    u.reqs = []
    u.num_moe_layers = NLAYER
    u.expert_map_record_path = None
    u.ar_result = ar_result
    return u


class _FakeDist:
    calls = []

    @classmethod
    def all_reduce(cls, tensor, group=None):
        cls.calls.append(tensor.clone())
        # 可注入跨 rank 和（默认 8 份相同 → 世界和）
        u = _current.get("u")
        if u is not None and u.ar_result is not None:
            tensor.fill_(u.ar_result)
        else:
            tensor *= 8


_current = {}


class TestWindowConsensus(unittest.TestCase):

    def setUp(self):
        _FakeDist.calls = []
        self._orig_dist = upd.dist
        upd.dist = _FakeDist

    def tearDown(self):
        upd.dist = self._orig_dist

    def test_counter_normalized_across_desync(self):
        """两 rank 计数错位（X 与 X+3）：共识后都归一到窗口前一拍。"""
        a = _make_updator(HEAT + ALGO - 1)
        b = _make_updator(HEAT + ALGO + 2)  # 热度期漂移 3 步的 rank
        for u in (a, b):
            _current["u"] = u
            u._sync_update_window_start()
        self.assertEqual(a.cur_iterations, HEAT + ALGO - 1)
        self.assertEqual(b.cur_iterations, HEAT + ALGO - 1)  # 归一，不再错位
        self.assertEqual(len(_FakeDist.calls), 2)  # 每周期恰好一次共识

    def test_window_semantics_preserved(self):
        """归一后：本拍不启动传输，下一拍启动第 0 层（与原语义一致）。"""
        u = _make_updator(HEAT + ALGO - 1)
        started = []
        u._start_weight_update = started.append
        _current["u"] = u
        u._sync_update_window_start()
        u.forward_before()
        self.assertEqual(started, [])  # 本拍 counter=-1 → 不启动
        u.update_iteration()  # forward_end 推进（窗口期无条件）
        self.assertEqual(u.cur_iterations, HEAT + ALGO)
        u.forward_before()
        self.assertEqual(len(started), 1)  # 下一拍第 0 层
        self.assertTrue(u.update_expert_weight_flag())

    def test_forward_before_consumes_with_consensus(self):
        """get_update_info_flag 拍消费队列后必须过共识（一次）。"""
        u = _make_updator(HEAT + ALGO - 1)
        u._start_weight_update = lambda x: None
        _current["u"] = u
        u.forward_before()
        self.assertEqual(len(_FakeDist.calls), 1)
        self.assertEqual(u.cur_iterations, HEAT + ALGO - 1)

    def test_mismatch_reported(self):
        """世界和不符 → 显式报错（IPC 错位不再静默）。"""
        import logging
        u = _make_updator(HEAT + ALGO - 1, ar_result=999)  # 模拟错误总和
        _current["u"] = u
        errs = []
        orig = upd.logger.error
        upd.logger.error = lambda *a, **k: errs.append(a[0])
        try:
            u._sync_update_window_start()
        finally:
            upd.logger.error = orig
        self.assertEqual(len(errs), 1)
        self.assertIn("mismatch", errs[0])


if __name__ == "__main__":
    unittest.main()
