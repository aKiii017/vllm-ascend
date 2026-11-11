import unittest
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.eplb.eplb_updator import EplbUpdator


class TestEplbUpdatorComputeAndSetMoeLoad(unittest.TestCase):
    def setUp(self):
        # ====================== 1. Mock environment ======================
        self.rank = 0
        self.world_size = 4
        self.device = torch.device("cpu")

        # mock dist
        p1 = patch("torch.distributed.get_rank", return_value=self.rank)
        p2 = patch("torch.distributed.get_world_size", return_value=self.world_size)
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)
        p1.start()
        p2.start()

        # ====================== 2. Mock comm group ======================
        self.mock_comm_group = MagicMock()

        def mock_all_gather(tensor, dim):
            gathered = torch.cat([tensor for _ in range(self.world_size)], dim=dim)
            return gathered

        self.mock_comm_group.all_gather = mock_all_gather

        p3 = patch("vllm_ascend.eplb.eplb_updator.get_dynamic_eplb_group", return_value=self.mock_comm_group)
        self.addCleanup(p3.stop)
        p3.start()

        # mock _PP in vllm.distributed.parallel_state (PP+EPLB support)
        # Patching the variable directly so that even the real get_pp_group()
        # (already imported into eplb_updator's namespace) reads a non-None _PP.
        self.mock_pp = MagicMock()
        self.mock_pp.rank_in_group = 0
        p4 = patch("vllm.distributed.parallel_state._PP", self.mock_pp)
        self.addCleanup(p4.stop)
        p4.start()

        # ====================== 3. Mock EplbUpdator ======================
        self.eplb_config = MagicMock()
        self.loader = MagicMock()
        self.eplb_process = MagicMock()
        self.process = MagicMock()
        self.eplb_process.shared_dict = {}

        self.updator = EplbUpdator(
            eplb_config=self.eplb_config, loader=self.loader, eplb_process=self.eplb_process, process=self.process
        )

        # ====================== 4. Mock adaptor ======================
        self.adaptor = MagicMock()
        self.adaptor.num_moe_layers = 4
        self.adaptor.num_dense_layers = 2
        self.mock_local_load = torch.randn(58, 100, 8, device=self.device)
        self.adaptor.get_rank_expert_workload.return_value = self.mock_local_load

        self.updator.set_adaptor(self.adaptor)

    def test_compute_and_set_moe_load_normal(self):
        self.updator.multi_stage = False

        moe_load = self.updator.compute_and_set_moe_load()

        self.assertEqual(moe_load.shape, (58, self.world_size, 100, 8))
        self.assertTrue("moe_load" in self.updator.shared_dict)
        self.assertEqual(moe_load.device.type, "cpu")
        self.assertEqual(moe_load.shape[1], self.world_size)

    def test_compute_and_set_moe_load_multi_stage(self):
        self.updator.multi_stage = True

        moe_load = self.updator.compute_and_set_moe_load()

        self.assertEqual(moe_load.shape, (100, 58, self.world_size, 8))
        self.assertTrue("moe_load" in self.updator.shared_dict)
        self.assertEqual(moe_load.device.type, "cpu")
    def test_initial_repair_applies_each_layer_synchronously(self):
        update_infos = [
            ([], [], [[0, 1]], [0, 1], layer_id, [[0, 1]])
            for layer_id in range(2)
        ]
        self.eplb_process.block_update_q.get.return_value = update_infos
        events = []
        self.loader.generate_expert_d2d_transfer_task.side_effect = (
            lambda *args: events.append(("prepare", args[3]))
        )
        self.loader.asyn_expert_weight_transfer.side_effect = (
            lambda _: events.append(("transfer", len(events) // 3))
        )
        self.loader.update_expert_map_and_weight.side_effect = (
            lambda _: events.append(("commit", (len(events) - 1) // 3))
        )

        self.updator._apply_initial_placement_repair()

        self.eplb_process.request_initial_repair.assert_called_once_with()
        self.assertEqual(
            events,
            [
                ("prepare", 0),
                ("transfer", 0),
                ("commit", 0),
                ("prepare", 1),
                ("transfer", 1),
                ("commit", 1),
            ],
        )

    def test_warm_up_applies_initial_repair_before_profile_traffic(self):
        self.eplb_config.enable_lplb = True
        self.eplb_config.lplb_placement_repair = True
        self.updator.expert_map_record_path = None
        self.mock_comm_group.world_size = 1
        self.mock_comm_group.rank_in_group = 0
        self.adaptor.get_global_expert_map.return_value = torch.zeros(1, 1, 1)

        with patch.object(self.updator, "_apply_initial_placement_repair") as repair:
            self.updator.warm_up_eplb()

        repair.assert_called_once_with()

    def test_warm_up_preserves_recording_mode(self):
        self.eplb_config.enable_lplb = True
        self.eplb_config.lplb_placement_repair = True
        self.updator.expert_map_record_path = "/tmp/expert_map.json"
        self.mock_comm_group.world_size = 1
        self.mock_comm_group.rank_in_group = 0
        self.adaptor.get_global_expert_map.return_value = torch.zeros(1, 1, 1)

        with patch.object(self.updator, "_apply_initial_placement_repair") as repair:
            self.updator.warm_up_eplb()

        repair.assert_not_called()


if __name__ == "__main__":
    unittest.main()
