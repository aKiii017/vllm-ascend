import unittest
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.eplb.core.eplb_utils import generate_global_placement
from vllm_ascend.eplb.core.eplb_worker import EplbWorker
from vllm_ascend.eplb.lplb.placement_repair import layer_mappable


class TestInitialPlacementRepair(unittest.TestCase):
    @patch("vllm_ascend.eplb.core.eplb_worker.get_ep_group")
    @patch("vllm_ascend.eplb.core.eplb_worker.PolicyFactory.generate_policy")
    def test_initial_repair_needs_no_heat_or_rebalance(self, mock_policy_factory, mock_get_ep_group):
        mock_get_ep_group.return_value.rank_in_group = 0
        policy = MagicMock()
        mock_policy_factory.return_value = policy
        worker = EplbWorker({}, policy_type=2, lplb_placement_repair=True)

        initial = generate_global_placement(128, 8, 8, 0).unsqueeze(0)
        self.assertFalse(layer_mappable(initial[0], 128, 8))
        worker.shared_dict["expert_maps"] = worker.local2global(initial)

        update_info = worker.do_update(initial_repair=True)

        self.assertEqual(len(update_info), 1)
        policy.rebalance_experts.assert_not_called()
        repaired = worker.global2local(
            worker.old_expert_maps, worker.num_local_experts
        )
        self.assertTrue(layer_mappable(repaired[0], 128, 8))
        self.assertTrue(
            torch.equal(
                initial.flatten().sort().values,
                repaired.flatten().sort().values,
            )
        )


if __name__ == "__main__":
    unittest.main()
