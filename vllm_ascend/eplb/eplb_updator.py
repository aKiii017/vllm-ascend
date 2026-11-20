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
# Todo: Once https://github.com/vllm-project/vllm/issues/22246 is merged in vllm. Remove this updator.
import numpy
import torch
import torch.distributed as dist
import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import logger
from vllm.v1.utils import record_function_or_nullcontext

from vllm_ascend.distributed.parallel_state import get_dynamic_eplb_group
from vllm_ascend.eplb.adaptor.vllm_adaptor import VllmEplbAdaptor
from vllm_ascend.eplb.core.eplb_device_transfer_loader import D2DExpertWeightLoader
from vllm_ascend.eplb.core.eplb_worker import EplbProcess


class EplbUpdator:
    def __init__(self, eplb_config, loader: D2DExpertWeightLoader, eplb_process: EplbProcess, process):
        self.eplb_config = eplb_config
        self.multi_stage = eplb_config.eplb_policy_type == 3
        self.init_eplb(self.eplb_config.expert_map_path, process)
        self.eplb_loader = loader
        self.eplb_process = eplb_process
        self.shared_dict = self.eplb_process.shared_dict
        self.comm_group = get_dynamic_eplb_group()

    def set_adaptor(self, adaptor: VllmEplbAdaptor):
        self.pp_rank = get_pp_group().rank_in_group
        self.adaptor = adaptor
        self.num_moe_layers = self.adaptor.num_moe_layers
        local_load = self.adaptor.get_rank_expert_workload()
        self.world_size = dist.get_world_size()
        self.device = local_load.device
        self.eplb_loader.num_layers = self.adaptor.num_dense_layers + self.adaptor.num_moe_layers

    def init_eplb(self, expert_map_path, process):
        self.rank_id = dist.get_rank()
        self.num_expert_load_gather = 10
        self.periodic_load_gather = True
        self.expert_heat_collection_interval: torch.int64 = self.eplb_config.expert_heat_collection_interval
        self.expert_map_path = expert_map_path
        self.expert_map_record_path = self.eplb_config.expert_map_record_path

        try:
            if not envs.VLLM_ALLOW_EXPERT_LOAD_COLLECTING:
                self.num_expert_load_gather = self.expert_heat_collection_interval
                self.periodic_load_gather = False
        except Exception:
            logger.debug("[eplb/updator] VLLM_ALLOW_EXPERT_LOAD_COLLECTING unavailable in current vllm version.")
            self.num_expert_load_gather = self.expert_heat_collection_interval
            self.periodic_load_gather = False

        self.reqs = []
        self.update_info_all = []

        self.cur_iterations: torch.int64 = 0

        self.algorithm_execution_interval: torch.int64 = self.eplb_config.algorithm_execution_interval

        self.process = process

        logger.info("[eplb/updator] Launched EPLB subprocess, pid=%s", self.process.pid)

    def update_iteration(self):
        self.cur_iterations += 1
        if self.cur_iterations == (
            self.expert_heat_collection_interval + self.algorithm_execution_interval + self.num_moe_layers
        ):
            logger.debug("[eplb/updator] Full EPLB cycle completed, clearing moe loads and resetting iteration counter")
            if self.expert_map_record_path is not None:
                self.adaptor._export_tensor_to_file(self.shared_dict["expert_maps"], self.expert_map_record_path)

            self.adaptor.clear_all_moe_loads()
            self.cur_iterations = 0

    def get_update_info_flag(self):
        return self.cur_iterations == (self.expert_heat_collection_interval + self.algorithm_execution_interval - 1)

    def wakeup_eplb_worker_flag(self):
        return self.cur_iterations == (self.expert_heat_collection_interval - 1)

    def update_expert_weight_flag(self):
        weight_update_counter = self.cur_iterations - (
            self.expert_heat_collection_interval + self.algorithm_execution_interval
        )
        return weight_update_counter >= 0 and weight_update_counter < self.num_moe_layers

    def wakeup_eplb_worker(self):
        self.eplb_process.planner_q.put(1)

    @staticmethod
    def _unpack_update_info(update_info):
        """兼容解包：pack_update_info 自 lplb 预解合入起为 8 元组；
        旧 7 元组（预解未启用/旧 worker）第 8 位补 None。"""
        if len(update_info) == 8:
            return update_info
        return (*update_info, None)

    def _start_weight_update(self, update_info):
        (expert_send_info, expert_recv_info, updated_expert_map, log2phy_map, layer_id,
         global_expert_map, lplb_heat, lplb_presolved) = self._unpack_update_info(update_info)
        log2phy_map_this_rank = torch.from_numpy(numpy.array(log2phy_map))
        self.eplb_loader.set_log2phy_map(log2phy_map_this_rank)
        updated_expert_map_this_rank = torch.from_numpy(numpy.array(updated_expert_map))
        lplb_heat_t = (
            torch.tensor(lplb_heat, dtype=torch.float32) if lplb_heat is not None else None
        )
        self.eplb_loader.set_lplb_global_map(
            torch.from_numpy(numpy.array(global_expert_map)), lplb_heat_t, lplb_presolved
        )
        self.eplb_loader.generate_expert_d2d_transfer_task(
            expert_send_info,
            expert_recv_info,
            updated_expert_map_this_rank,
            layer_id,
        )

        # set asynchronous stream for d2d expert weight update
        self.reqs = []
        self.eplb_loader.asyn_expert_weight_transfer(self.reqs)

    def _sync_update_window_start(self) -> None:
        """1119 竞态修复：换表窗口起点的集合共识。

        背景（fa1-3 挂死 RCA，diag5-8 四因素矩阵）：update_info 经每 rank
        队列下发，且热度收集期计数器按 eplb_heat_collection_status 条件推进
        ——两 rank 的换表窗口可错位若干步。窗口内"逐层换表"造成混合表状态
        跨 rank 不一致 → LPLB 判定（表的纯函数）翻转分歧 → G-skip 缓存分叉
        → count-AR 参与不齐挂死（HCCL EI0006）。

        修复：消费 update_info 后在 EPLB 组上做一次 1 元素 all_reduce——集合
        通信本身即同步器，各 rank 同时离开；随后将 cur_iterations 统一重置到
        换表窗口前一拍，窗口内逐层应用由本地确定性计数驱动（窗口期计数器
        无条件推进，见 update_iteration），跨 rank 逐步对齐。判定函数的输入
        在任何步上都只剩"全旧"或"全对齐混合"，不再出现 rank 间差异。

        每 EPLB 周期一次、µs 级。AR 同时捎带层数做交叉校验（世界和不等即
        IPC 错位，显式报错而非静默分歧）。"""
        n = len(self.update_info_all)
        flag = torch.tensor([n], dtype=torch.int64, device=self.device)
        pg = getattr(self.comm_group, "device_group", self.comm_group)
        dist.all_reduce(flag, group=pg)
        world = getattr(pg, "world_size", None)
        if world is not None and int(flag.item()) != int(world) * n:
            logger.error(
                "[eplb/updator] update window mismatch across ranks: sum=%s expected=%s "
                "(IPC 错位，检查 worker pack 与 rank 队列)",
                int(flag.item()), int(world) * n,
            )
        # 窗口起点归一（消除热度期计数漂移；保持语义：本拍 forward_before
        # 不启动传输，下一拍（heat+algo）开始第 0 层）
        self.cur_iterations = int(
            self.expert_heat_collection_interval + self.algorithm_execution_interval - 1
        )

    def forward_before(self):
        # Batch after eplb process being triggered, get update info provided by eplb process
        if self.get_update_info_flag():
            self.update_info_all = self.eplb_process.block_update_q.get()
            self._sync_update_window_start()
        if self.update_expert_weight_flag():
            with record_function_or_nullcontext("EPLB generate p2p task"):
                self._start_weight_update(self.update_info_all.pop(0))

    def forward_end(self, eplb_heat_collection_status: bool = True):
        if self.wakeup_eplb_worker_flag():
            with record_function_or_nullcontext("EPLB gather moe load"):
                self.compute_and_set_moe_load()
                self.wakeup_eplb_worker()

        # 2026-11-13：去掉 expert_map_record_path is None 的门控。原逻辑设了
        # record path 就不执行 transfer 收尾 → D2D 更新永久卡在 on-going，
        # 放置从不真正应用（导出的 map 只是 worker 侧纸面放置——1112 至今
        # 所有"重放置"均未落地，LPLB 视图停留初始放置的根因）。record path
        # 只控制周期性导出（update_iteration），不应禁用在线更新。
        if self.update_expert_weight_flag():
            self.eplb_loader.update_expert_map_and_weight(self.reqs)

        # One circle of eplb update includes expert_heat_collection_interval + algorithm_execution_interval
        # + num_moe_layers (for weight update). In expert_heat_collection stage, we only update the counter
        # when eplb_heat_collection_status is True. In later stages, the counter is always updated.
        # TODO(Angazenn): Decouple algorithm execution && weight update with heat collection iterations.
        if self.cur_iterations >= self.expert_heat_collection_interval - 1 or eplb_heat_collection_status:
            self.update_iteration()

    def compute_and_set_moe_load(self):
        local_load = self.adaptor.get_rank_expert_workload().unsqueeze(1)
        moe_load = self.comm_group.all_gather(local_load, dim=1).cpu()

        if self.multi_stage:
            moe_load = moe_load.permute(2, 0, 1, 3)

        self.shared_dict["moe_load"] = moe_load
        logger.debug("[eplb/updator] Updated shared_dict['moe_load'] shape=%s", moe_load.shape)

        return moe_load

    def warm_up_eplb(self):
        logger.info("[eplb/updator] Starting EPLB warm-up, rank=%s, world_size=%s", self.rank_id, self.world_size)
        self.shared_dict["expert_maps"] = self.adaptor.get_global_expert_map()
        self.compute_and_set_moe_load()

        src_tensor = torch.empty((1,), device=self.device)

        comm_op_list = []
        reqs = []

        for dst_rank in range(self.comm_group.world_size):
            if dst_rank == self.comm_group.rank_in_group:
                continue
            global_dst = self.comm_group.ranks[dst_rank]
            comm_op_list.append(dist.P2POp(dist.isend, src_tensor, global_dst, group=self.comm_group.device_group))

        for src_rank in range(self.comm_group.world_size):
            if src_rank == self.comm_group.rank_in_group:
                continue
            global_src = self.comm_group.ranks[src_rank]
            comm_op_list.append(dist.P2POp(dist.irecv, src_tensor, global_src, group=self.comm_group.device_group))
        if comm_op_list:
            reqs = dist.batch_isend_irecv(comm_op_list)

        for req in reqs:
            req.wait()
        logger.info("[eplb/updator] EPLB warm-up completed")

    def shutdown(self):
        """
        Clean up the EPLB process.
        """
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
            logger.info("[eplb/updator] EPLB subprocess terminated")
