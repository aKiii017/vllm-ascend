// SPDX-License-Identifier: MIT
// This file is part of the LPLB NPU port; see the LICENSE file in the repository root.

/*!
 * \file lplb_kernel.cpp
 * \brief Ascend C direct-launch kernels for ``count_idx`` and ``map_idx``.
 *
 * Semantics follow ``lplb/resources/csrc-tmpl/minilp.cu`` (LPLB commit 0490f79,
 * L404-515) with the CUDA block/grid programming model replaced by SIMD vector
 * plus scalar work on one AI Core per launched block:
 *
 *  * ``count_idx``: the reference performs a per-segment histogram followed by a
 *    cross-block inclusive prefix scan (cooperative-groups grid sync).  Instead
 *    of synchronising blocks, each block ``pid`` histograms the whole prefix
 *    ``[0, split_and_align(n, pid + 1, n_sms, align))`` so that its histogram is
 *    exactly the inclusive prefix row of the reference.  Blocks are therefore
 *    independent and ``n_sms`` may exceed the number of physical AI cores.
 *  * ``map_idx``: every block rebuilds the ``total``/``expected``/``current``/
 *    ``log2r`` tables from global memory and walks its own segment.  The CUDA
 *    ``atomicAdd`` only reserves the per-expert sequence number; a serial scan
 *    reproduces the same multiset ``{0 .. total-1}`` and thus the same aggregate
 *    selection counts (the tests never require the CUDA thread order).
 */

#include "kernel_operator.h"

#include "lplb_launch.h"

using namespace AscendC;

namespace {

//: Elements loaded per MTE2 tile.  2048 int64 = 16 KB of UB, well below the
//: 192 KB unified buffer of the DAV_2201 target.
constexpr int32_t kTileElements = 2048;
//: Counter slots: 256 logical experts plus a 32 B aligned tail pad.
constexpr int32_t kCounterSlots = 264;

//! CUDA ``split_and_align`` (minilp.cu L404-409), integer arithmetic.
__aicore__ inline int32_t SplitAndAlign(int32_t n, int32_t par_rank, int32_t par_size,
                                        int32_t align)
{
    int32_t n_per_rank = (n + par_size - 1) / par_size;
    n_per_rank = (n_per_rank + align - 1) / align * align;
    const int64_t upper = static_cast<int64_t>(n_per_rank) * static_cast<int64_t>(par_rank);
    return upper < static_cast<int64_t>(n) ? static_cast<int32_t>(upper) : n;
}

//! Byte length of ``count`` elements of ``T`` for the DataCopyPad extent field.
template <typename T>
__aicore__ inline uint32_t ByteSize(int32_t count)
{
    return static_cast<uint32_t>(count * static_cast<int32_t>(sizeof(T)));
}

//! Copy ``len`` int64 elements of a global segment into ``dst`` (MTE2).
__aicore__ inline void CopyInInt64(const LocalTensor<int64_t>& dst,
                                   const GlobalTensor<int64_t>& src, int32_t len)
{
    DataCopyExtParams copy_params{1, ByteSize<int64_t>(len), 0, 0, 0};
    DataCopyPadExtParams<int64_t> pad_params{false, 0, 0, 0};
    DataCopyPad(dst, src, copy_params, pad_params);
}

}  // namespace

// ---------------------------------------------------------------------------
// count_idx
//
// v2 (2026-11-12): two stream-ordered launches replace the original one-kernel
// "every block rescans [0, its prefix end)" design.  The original spent
// O(n * n_sms / 2) scalar histogram updates with the slowest block scanning
// the whole input, which dominated the measured 59-840 us service range.  The
// split keeps the observable contract identical (inclusive-prefix matrix rows
// + grand total, segment semantics of ``split_and_align`` unchanged):
//
//  1. ``LplbCountSegKernel`` (grid = n_sms): block ``pid`` histograms ONLY its
//     own segment ``[split(pid), split(pid + 1))`` into matrix row ``pid``;
//     the segments chain exactly (``split(pid)`` is ``split(pid + 1)`` of the
//     previous block), so the per-segment rows partition every prefix.
//  2. ``LplbCountPrefixKernel`` (grid = 1): inclusive row prefix over the
//     matrix (batched in the unified buffer, vector int32 adds) so row ``p``
//     becomes the histogram of ``[0, split(p + 1))``; the last row is the
//     total.  The launch boundary provides the cross-block ordering.
// ---------------------------------------------------------------------------
template <int32_t N_LOGICAL>
__global__ __aicore__ void LplbCountSegKernel(GM_ADDR idx_addr, GM_ADDR matrix_addr,
                                              int32_t n_elements, int32_t n_sms, int32_t align)
{
    const int32_t pid = static_cast<int32_t>(GetBlockIdx());

    TPipe pipe;
    TBuf<TPosition::VECCALC> idx_buf;
    TBuf<TPosition::VECCALC> idx32_buf;
    TBuf<TPosition::VECCALC> counter_buf;
    pipe.InitBuffer(idx_buf, kTileElements * static_cast<int32_t>(sizeof(int64_t)));
    pipe.InitBuffer(idx32_buf, kTileElements * static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(counter_buf, kCounterSlots * static_cast<int32_t>(sizeof(int32_t)));

    LocalTensor<int64_t> idx_local = idx_buf.Get<int64_t>();
    LocalTensor<int32_t> idx32 = idx32_buf.Get<int32_t>();
    LocalTensor<int32_t> counters = counter_buf.Get<int32_t>();

    GlobalTensor<int64_t> idx_gm;
    GlobalTensor<int32_t> matrix_gm;
    idx_gm.SetGlobalBuffer((__gm__ int64_t*)idx_addr);
    matrix_gm.SetGlobalBuffer((__gm__ int32_t*)matrix_addr);

    Duplicate<int32_t>(counters, 0, kCounterSlots);
    int32_t event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(event_id);
    WaitFlag<HardEvent::V_S>(event_id);

    const int32_t start = SplitAndAlign(n_elements, pid, n_sms, align);
    const int32_t end = SplitAndAlign(n_elements, pid + 1, n_sms, align);
    for (int32_t base = start; base < end; base += kTileElements) {
        int32_t len = end - base;
        if (len > kTileElements) {
            len = kTileElements;
        }
        CopyInInt64(idx_local, idx_gm[base], len);
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event_id);
        WaitFlag<HardEvent::MTE2_V>(event_id);
        Cast<int32_t, int64_t>(idx32, idx_local, RoundMode::CAST_NONE, static_cast<uint32_t>(len));
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(event_id);
        WaitFlag<HardEvent::V_S>(event_id);
        for (int32_t i = 0; i < len; ++i) {
            const int32_t value = idx32.GetValue(i);
            if (value >= 0 && value < N_LOGICAL) {
                counters.SetValue(value, counters.GetValue(value) + 1);
            }
        }
        // The next tile's Cast overwrites ``idx32``, so the vector pipeline must
        // wait until the scalar loop above has finished reading it (S -> V).
        // ``idx_local`` is already protected by the V_S wait that follows Cast.
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(event_id);
        WaitFlag<HardEvent::S_V>(event_id);
    }

    event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(event_id);
    WaitFlag<HardEvent::S_MTE3>(event_id);
    DataCopyExtParams copy_out{1, ByteSize<int32_t>(N_LOGICAL), 0, 0, 0};
    DataCopyPad(matrix_gm[pid * N_LOGICAL], counters, copy_out);
}

//: Rows of the prefix pass processed per unified-buffer batch.
constexpr int32_t kPrefixBatchRows = 16;

template <int32_t N_LOGICAL>
__global__ __aicore__ void LplbCountPrefixKernel(GM_ADDR matrix_addr, GM_ADDR total_addr,
                                                 int32_t n_sms)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> rows_buf;
    TBuf<TPosition::VECCALC> acc_buf;
    pipe.InitBuffer(rows_buf, kPrefixBatchRows * N_LOGICAL * static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(acc_buf, N_LOGICAL * static_cast<int32_t>(sizeof(int32_t)));

    LocalTensor<int32_t> rows = rows_buf.Get<int32_t>();
    LocalTensor<int32_t> acc = acc_buf.Get<int32_t>();

    GlobalTensor<int32_t> matrix_gm;
    GlobalTensor<int32_t> total_gm;
    matrix_gm.SetGlobalBuffer((__gm__ int32_t*)matrix_addr);
    total_gm.SetGlobalBuffer((__gm__ int32_t*)total_addr);

    Duplicate<int32_t>(acc, 0, N_LOGICAL);
    int32_t event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(event_id);
    WaitFlag<HardEvent::V_S>(event_id);

    for (int32_t row0 = 0; row0 < n_sms; row0 += kPrefixBatchRows) {
        const int32_t nrows = row0 + kPrefixBatchRows <= n_sms ? kPrefixBatchRows : n_sms - row0;
        const int32_t len = nrows * N_LOGICAL;  // matrix rows are contiguous
        DataCopyExtParams copy_in{1, ByteSize<int32_t>(len), 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad_in{false, 0, 0, 0};
        DataCopyPad(rows, matrix_gm[row0 * N_LOGICAL], copy_in, pad_in);
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event_id);
        WaitFlag<HardEvent::MTE2_V>(event_id);
        // Inclusive prefix inside the batch, carrying ``acc`` (the prefix of
        // all previous rows).  Vector pipe ops are in-order, so the cascade
        // needs no per-row sync; ``acc`` is carried by an add-zero copy.
        for (int32_t r = 0; r < nrows; ++r) {
            LocalTensor<int32_t> row = rows[r * N_LOGICAL];
            Add<int32_t>(row, row, acc, N_LOGICAL);
            Adds<int32_t>(acc, row, 0, N_LOGICAL);
        }
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event_id);
        WaitFlag<HardEvent::V_MTE3>(event_id);
        DataCopyExtParams copy_out{1, ByteSize<int32_t>(len), 0, 0, 0};
        DataCopyPad(matrix_gm[row0 * N_LOGICAL], rows, copy_out);
        // The next batch's load overwrites ``rows``; order it after the store.
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(event_id);
        WaitFlag<HardEvent::MTE3_MTE2>(event_id);
    }

    event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(event_id);
    WaitFlag<HardEvent::V_MTE3>(event_id);
    DataCopyExtParams copy_total{1, ByteSize<int32_t>(N_LOGICAL), 0, 0, 0};
    DataCopyPad(total_gm, acc, copy_total);
}

// ---------------------------------------------------------------------------
// map_idx
// ---------------------------------------------------------------------------
template <int32_t GROUP_SIZE, int32_t DUP_PER_RANK, bool Translate = false>
__global__ __aicore__ void LplbMapIdxKernel(GM_ADDR mapping_idx_addr, GM_ADDR o_weight_addr,
                                            GM_ADDR workload_by_sm_addr, GM_ADDR o2r_addr,
                                            GM_ADDR phy2log_addr, GM_ADDR out_addr,
                                            int32_t n_elements, int32_t n_sms, int32_t align,
                                            int32_t n_group, int32_t n_local_experts,
                                            int32_t n_combined_experts, GM_ADDR translate_addr)
{
    const int32_t pid = static_cast<int32_t>(GetBlockIdx());
    const int32_t n_local_logical = n_local_experts - DUP_PER_RANK * n_combined_experts;
    const int32_t n_logical = n_group * GROUP_SIZE * n_local_logical;
    const int32_t n_routed = n_group * GROUP_SIZE * n_local_experts;
    const int32_t n_weight = n_group * GROUP_SIZE * DUP_PER_RANK;
    const int32_t n_dup = n_group * GROUP_SIZE * n_combined_experts * DUP_PER_RANK;

    TPipe pipe;
    TBuf<TPosition::VECCALC> idx_buf;
    TBuf<TPosition::VECCALC> idx32_buf;
    TBuf<TPosition::VECCALC> out32_buf;
    TBuf<TPosition::VECCALC> out64_buf;
    TBuf<TPosition::VECCALC> table_buf;
    TBuf<TPosition::VECCALC> small_buf;
    pipe.InitBuffer(idx_buf, kTileElements * static_cast<int32_t>(sizeof(int64_t)));
    pipe.InitBuffer(idx32_buf, kTileElements * static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(out32_buf, kTileElements * static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(out64_buf, kTileElements * static_cast<int32_t>(sizeof(int64_t)));
    pipe.InitBuffer(table_buf, 5 * n_logical * static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(small_buf, (n_routed + GROUP_SIZE * DUP_PER_RANK) *
                                       static_cast<int32_t>(sizeof(int32_t)) +
                                   n_weight * static_cast<int32_t>(sizeof(float)));

    LocalTensor<int64_t> idx_local = idx_buf.Get<int64_t>();
    LocalTensor<int32_t> idx32 = idx32_buf.Get<int32_t>();
    LocalTensor<int32_t> out32 = out32_buf.Get<int32_t>();
    LocalTensor<int64_t> out64 = out64_buf.Get<int64_t>();
    LocalTensor<int32_t> total_count = table_buf.Get<int32_t>();
    LocalTensor<int32_t> expected_count = total_count[n_logical];
    LocalTensor<int32_t> current_count = expected_count[n_logical];
    LocalTensor<int32_t> log2r = current_count[n_logical];
    LocalTensor<int32_t> phy2log = small_buf.Get<int32_t>();
    LocalTensor<int32_t> o2r = phy2log[n_routed];
    LocalTensor<float> o_weight = o2r[GROUP_SIZE * DUP_PER_RANK].ReinterpretCast<float>();

    TBuf<TPosition::VECCALC> translate_buf;
    LocalTensor<int64_t> translate;
    GlobalTensor<int32_t> physical_out;
    if constexpr (Translate) {
        pipe.InitBuffer(translate_buf, ((n_routed + 3) / 4) * 32);
        translate = translate_buf.Get<int64_t>();
        GlobalTensor<int64_t> source;
        source.SetGlobalBuffer((__gm__ int64_t*)translate_addr);
        DataCopyExtParams copy{1, ByteSize<int64_t>(n_routed), 0, 0, 0};
        DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
        DataCopyPad(translate, source, copy, pad);
        physical_out.SetGlobalBuffer((__gm__ int32_t*)out_addr);
    }
    GlobalTensor<int64_t> idx_gm;
    GlobalTensor<int64_t> out_gm;
    GlobalTensor<int32_t> wbs_gm;
    GlobalTensor<int32_t> o2r_gm;
    GlobalTensor<int32_t> phy2log_gm;
    GlobalTensor<float> o_weight_gm;
    idx_gm.SetGlobalBuffer((__gm__ int64_t*)mapping_idx_addr);
    out_gm.SetGlobalBuffer((__gm__ int64_t*)out_addr);
    wbs_gm.SetGlobalBuffer((__gm__ int32_t*)workload_by_sm_addr);
    o2r_gm.SetGlobalBuffer((__gm__ int32_t*)o2r_addr);
    phy2log_gm.SetGlobalBuffer((__gm__ int32_t*)phy2log_addr);
    o_weight_gm.SetGlobalBuffer((__gm__ float*)o_weight_addr);

    // ---- load the tables owned by this block --------------------------------
    DataCopyExtParams copy_n{1, ByteSize<int32_t>(n_logical), 0, 0, 0};
    DataCopyPadExtParams<int32_t> pad_int{false, 0, 0, 0};
    DataCopyPad(total_count, wbs_gm[(n_sms - 1) * n_logical], copy_n, pad_int);
    if (pid == 0) {
        Duplicate<int32_t>(current_count, 0, n_logical);
    } else {
        DataCopyPad(current_count, wbs_gm[(pid - 1) * n_logical], copy_n, pad_int);
    }
    DataCopyExtParams copy_phy{1, ByteSize<int32_t>(n_routed), 0, 0, 0};
    DataCopyPad(phy2log, phy2log_gm, copy_phy, pad_int);
    DataCopyExtParams copy_o2r{1, ByteSize<int32_t>(GROUP_SIZE * DUP_PER_RANK), 0, 0, 0};
    DataCopyPad(o2r, o2r_gm, copy_o2r, pad_int);
    DataCopyExtParams copy_weight{1, ByteSize<float>(n_weight), 0, 0, 0};
    DataCopyPadExtParams<float> pad_float{false, 0, 0, 0};
    DataCopyPad(o_weight, o_weight_gm, copy_weight, pad_float);
    int32_t event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(event_id);
    WaitFlag<HardEvent::MTE2_S>(event_id);
    event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(event_id);
    WaitFlag<HardEvent::V_S>(event_id);

    // ---- first table pass: log2r original slots, expected = total -----------
    for (int32_t i = 0; i < n_logical; ++i) {
        const int32_t total = total_count.GetValue(i);
        expected_count.SetValue(i, total);
        const int32_t index_with_redundants =
            (i / n_local_logical) * n_local_experts + (i % n_local_logical);
        log2r.SetValue(phy2log.GetValue(index_with_redundants) * 2, index_with_redundants);
        log2r.SetValue(i * 2 + 1, -1);
    }

    // ---- second table pass: duplicate slots and expected ratios -------------
    for (int32_t i = 0; i < n_dup; ++i) {
        const int32_t ep_rank = i / (n_combined_experts * DUP_PER_RANK);
        const int32_t local_expert_idx = i % (n_combined_experts * DUP_PER_RANK);
        const int32_t logical_expert =
            phy2log.GetValue(ep_rank * n_local_experts + local_expert_idx);
        const float expected = o_weight.GetValue(ep_rank * DUP_PER_RANK +
                                                 local_expert_idx % DUP_PER_RANK) *
                               static_cast<float>(total_count.GetValue(logical_expert));
        // The CUDA reference stores the float product into an ``int`` array, so
        // the value is truncated towards zero.  Keep the same conversion here.
        expected_count.SetValue(logical_expert, static_cast<int32_t>(expected));

        const int32_t i_group = ep_rank / GROUP_SIZE;
        const int32_t group_rank = ep_rank % GROUP_SIZE;
        const int32_t dup_index =
            (i_group * GROUP_SIZE +
             o2r.GetValue(group_rank * DUP_PER_RANK + local_expert_idx % DUP_PER_RANK) + 1) *
                n_local_experts -
            n_combined_experts * DUP_PER_RANK + local_expert_idx;
        log2r.SetValue(logical_expert * 2 + 1, dup_index);
    }

    // ---- main pass over this block's segment --------------------------------
    const int32_t start = SplitAndAlign(n_elements, pid, n_sms, align);
    const int32_t end = SplitAndAlign(n_elements, pid + 1, n_sms, align);
    // The unfused adapter indexes out_translate[-1] for an invalid virtual ID.
    const int32_t invalid_out = Translate ? static_cast<int32_t>(translate.GetValue(n_routed - 1)) : -1;
    for (int32_t base = start; base < end; base += kTileElements) {
        int32_t len = end - base;
        if (len > kTileElements) {
            len = kTileElements;
        }
        CopyInInt64(idx_local, idx_gm[base], len);
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event_id);
        WaitFlag<HardEvent::MTE2_V>(event_id);
        Cast<int32_t, int64_t>(idx32, idx_local, RoundMode::CAST_NONE, static_cast<uint32_t>(len));
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(event_id);
        WaitFlag<HardEvent::V_S>(event_id);
        for (int32_t i = 0; i < len; ++i) {
            const int32_t logical = idx32.GetValue(i);
            int32_t mapped = invalid_out;
            if (logical >= 0 && logical < n_logical) {
                const int32_t total = total_count.GetValue(logical);
                if (total > 0) {
                    int32_t computed = current_count.GetValue(logical);
                    current_count.SetValue(logical, computed + 1);
                    computed = (computed * 499 + 41) % total;
                    const int32_t branch = computed >= expected_count.GetValue(logical) ? 1 : 0;
                    mapped = log2r.GetValue(logical * 2 + branch);
                if constexpr (Translate) {
                    mapped = mapped < 0 ? invalid_out : static_cast<int32_t>(translate.GetValue(mapped));
                }
                }
            }
            out32.SetValue(i, mapped);
        }
        if constexpr (Translate) {
            auto ready = GetTPipePtr()->FetchEventID(HardEvent::S_MTE3);
            SetFlag<HardEvent::S_MTE3>(ready);
            WaitFlag<HardEvent::S_MTE3>(ready);
            DataCopyExtParams copy{1, ByteSize<int32_t>(len), 0, 0, 0};
            DataCopyPad(physical_out[base], out32, copy);
            auto done = GetTPipePtr()->FetchEventID(HardEvent::MTE3_S);
            SetFlag<HardEvent::MTE3_S>(done);
            WaitFlag<HardEvent::MTE3_S>(done);
        } else {
            event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(event_id);
            WaitFlag<HardEvent::S_V>(event_id);
            Cast<int64_t, int32_t>(out64, out32, RoundMode::CAST_NONE, static_cast<uint32_t>(len));
            event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(event_id);
            WaitFlag<HardEvent::V_MTE3>(event_id);
            DataCopyExtParams copy_out{1, ByteSize<int64_t>(len), 0, 0, 0};
            DataCopyPad(out_gm[base], out64, copy_out);
            // The next tile's Cast overwrites ``out64``; order the MTE3 read of the
            // current tile before it (MTE3 -> V) instead of flushing every pipeline.
            event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(event_id);
            WaitFlag<HardEvent::MTE3_V>(event_id);
        }
    }
}

// ---------------------------------------------------------------------------
// Launch wrappers (regular C functions, callable from the g++ plugin)
// ---------------------------------------------------------------------------
extern "C" {

void launch_lplb_count_idx(GM_ADDR idx, GM_ADDR matrix_out, GM_ADDR total_out, int32_t n_elements,
                           int32_t n_sms, int32_t align, void* stream)
{
    // Stream-ordered: the launch boundary makes the per-segment rows of the
    // first kernel visible to the prefix pass without any cross-block sync.
    LplbCountSegKernel<LPLB_N_LOGICAL><<<n_sms, nullptr, stream>>>(idx, matrix_out, n_elements,
                                                                   n_sms, align);
    LplbCountPrefixKernel<LPLB_N_LOGICAL><<<1, nullptr, stream>>>(matrix_out, total_out, n_sms);
}

void launch_lplb_map_idx(GM_ADDR mapping_idx, GM_ADDR o_weight, GM_ADDR workload_by_sm,
                         GM_ADDR o2r, GM_ADDR phy2log, GM_ADDR mapping_idx_out,
                         int32_t n_elements, int32_t n_sms, int32_t align, int32_t n_group,
                         int32_t n_local_experts, int32_t n_combined_experts, void* stream)
{
    LplbMapIdxKernel<LPLB_GROUP_SIZE, LPLB_DUP_PER_RANK><<<n_sms, nullptr, stream>>>(
        mapping_idx, o_weight, workload_by_sm, o2r, phy2log, mapping_idx_out, n_elements,
        n_sms, align, n_group, n_local_experts, n_combined_experts, nullptr);
}

void launch_lplb_map_translated(GM_ADDR mapping_idx, GM_ADDR o_weight, GM_ADDR workload_by_sm,
                         GM_ADDR o2r, GM_ADDR phy2log, GM_ADDR mapping_idx_out, GM_ADDR translate,
                         int32_t n_elements, int32_t n_sms, int32_t align, int32_t n_group,
                         int32_t n_local_experts, int32_t n_combined_experts, void* stream)
{
    LplbMapIdxKernel<LPLB_GROUP_SIZE, LPLB_DUP_PER_RANK, true><<<n_sms, nullptr, stream>>>(
        mapping_idx, o_weight, workload_by_sm, o2r, phy2log, mapping_idx_out, n_elements,
        n_sms, align, n_group, n_local_experts, n_combined_experts, translate);
}

}  // extern "C"

// Real expert IDs are normalized with the same negative-index convention as
// log2fake[ids]. The planner selects this specialization for valid EP8 inputs.
__global__ __aicore__ void RealCountPrefix(GM_ADDR matrix_addr, GM_ADDR total_addr,
                                                 int32_t n_sms, int32_t N_LOGICAL)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> rows_buf;
    TBuf<TPosition::VECCALC> acc_buf;
    pipe.InitBuffer(rows_buf, kPrefixBatchRows * N_LOGICAL * static_cast<int32_t>(sizeof(int32_t)));
    pipe.InitBuffer(acc_buf, N_LOGICAL * static_cast<int32_t>(sizeof(int32_t)));

    LocalTensor<int32_t> rows = rows_buf.Get<int32_t>();
    LocalTensor<int32_t> acc = acc_buf.Get<int32_t>();

    GlobalTensor<int32_t> matrix_gm;
    GlobalTensor<int32_t> total_gm;
    matrix_gm.SetGlobalBuffer((__gm__ int32_t*)matrix_addr);
    total_gm.SetGlobalBuffer((__gm__ int32_t*)total_addr);

    Duplicate<int32_t>(acc, 0, N_LOGICAL);
    int32_t event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(event_id);
    WaitFlag<HardEvent::V_S>(event_id);

    for (int32_t row0 = 0; row0 < n_sms; row0 += kPrefixBatchRows) {
        const int32_t nrows = row0 + kPrefixBatchRows <= n_sms ? kPrefixBatchRows : n_sms - row0;
        const int32_t len = nrows * N_LOGICAL;  // matrix rows are contiguous
        DataCopyExtParams copy_in{1, ByteSize<int32_t>(len), 0, 0, 0};
        DataCopyPadExtParams<int32_t> pad_in{false, 0, 0, 0};
        DataCopyPad(rows, matrix_gm[row0 * N_LOGICAL], copy_in, pad_in);
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event_id);
        WaitFlag<HardEvent::MTE2_V>(event_id);
        // Inclusive prefix inside the batch, carrying ``acc`` (the prefix of
        // all previous rows).  Vector pipe ops are in-order, so the cascade
        // needs no per-row sync; ``acc`` is carried by an add-zero copy.
        for (int32_t r = 0; r < nrows; ++r) {
            LocalTensor<int32_t> row = rows[r * N_LOGICAL];
            Add<int32_t>(row, row, acc, N_LOGICAL);
            Adds<int32_t>(acc, row, 0, N_LOGICAL);
        }
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event_id);
        WaitFlag<HardEvent::V_MTE3>(event_id);
        DataCopyExtParams copy_out{1, ByteSize<int32_t>(len), 0, 0, 0};
        DataCopyPad(matrix_gm[row0 * N_LOGICAL], rows, copy_out);
        // The next batch's load overwrites ``rows``; order it after the store.
        event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(event_id);
        WaitFlag<HardEvent::MTE3_MTE2>(event_id);
    }

    event_id = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(event_id);
    WaitFlag<HardEvent::V_MTE3>(event_id);
    DataCopyExtParams copy_total{1, ByteSize<int32_t>(N_LOGICAL), 0, 0, 0};
    DataCopyPad(total_gm, acc, copy_total);
}

template <bool Map, bool Ordered=false>
__global__ __aicore__ void RealRoutesKernel(GM_ADDR ids_addr, GM_ADDR prefix_addr,
                                            GM_ADDR tables_addr, GM_ADDR weights_addr,
                                            GM_ADDR out_addr, int32_t n, int32_t E, int32_t n_weight) {
    constexpr int S = 24;
    const int pid = GetBlockIdx();
    const int lo = SplitAndAlign(n, pid, S, 256);
    const int hi = SplitAndAlign(n, pid + 1, S, 256);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, (2*kTileElements + 7*E + n_weight)*4);
    auto all = buf.Get<int32_t>();
    auto ids = all;
    auto out = all[kTileElements];
    auto counts = all[2*kTileElements];
    auto total = counts[E];
    auto home = total[E];
    auto copy = home[E];
    auto slot = copy[E];
    auto threshold = slot[E];
    auto weights = threshold[E].ReinterpretCast<float>();
    GlobalTensor<int32_t> in, matrix, result, placement;
    GlobalTensor<float> weight_gm;
    in.SetGlobalBuffer((__gm__ int32_t*)ids_addr);
    matrix.SetGlobalBuffer((__gm__ int32_t*)prefix_addr);
    if constexpr (Map) {
        placement.SetGlobalBuffer((__gm__ int32_t*)tables_addr);
        result.SetGlobalBuffer((__gm__ int32_t*)out_addr);
        weight_gm.SetGlobalBuffer((__gm__ float*)weights_addr);
        DataCopy(home, placement, 3*E);
        if constexpr (Ordered) {
            GlobalTensor<int32_t> target;
            target.SetGlobalBuffer((__gm__ int32_t*)weights_addr);
            DataCopy(threshold,target,E);
        } else {
            DataCopy(weights, weight_gm, n_weight);
        }
        DataCopy(total, matrix[(S-1)*E], E);
        if (pid > 0) DataCopy(counts, matrix[(pid-1)*E], E);
    }
    if (!Map || pid==0) Duplicate<int32_t>(counts,0,E);
    auto vs=pipe.FetchEventID(HardEvent::V_S);
    SetFlag<HardEvent::V_S>(vs); WaitFlag<HardEvent::V_S>(vs);
    if constexpr (Map) {
        auto ms=pipe.FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(ms); WaitFlag<HardEvent::MTE2_S>(ms);
        if constexpr (!Ordered) for(int e=0;e<E;++e) {
            int w=slot.GetValue(e);
            const int32_t population = total.GetValue(e);
            threshold.SetValue(e,w>=0 ? static_cast<int32_t>(weights.GetValue(w)*population) : -1);
            if (w >= 0 && population > 0) {
                // The preceding blocks fix the same per-expert ordinal as the reference map.
                const int32_t seq = counts.GetValue(e);
                const int32_t seed = seq == population ? 0 : seq;
                counts.SetValue(e, (seed * 499 + 41) % population);
                slot.SetValue(e, 499 % population);
            }
        }
    }
    for(int base=lo;base<hi;base+=kTileElements) {
        int len=hi-base < kTileElements ? hi-base:kTileElements;
        DataCopyExtParams extent{1,ByteSize<int32_t>(len),0,0,0};
        DataCopyPadExtParams<int32_t> pad{false,0,0,0};
        DataCopyPad(ids,in[base],extent,pad);
        auto ms=pipe.FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(ms); WaitFlag<HardEvent::MTE2_S>(ms);
        for(int j=0;j<len;++j) {
            int e=ids.GetValue(j);
            if(e<0) e+=E;
            if(e<0 || e>=E) {
                if constexpr(Map) out.SetValue(j,-1);
                continue;
            }
            if constexpr(Map) {
                int h=home.GetValue(e);
                const int t=Ordered && slot.GetValue(e)<0 ? -1 : threshold.GetValue(e);
                if(t>=0) {
                    const int pseudo = counts.GetValue(e);
                    if constexpr (Ordered) {
                        counts.SetValue(e, pseudo + 1);
                    } else {
                        const int32_t population = total.GetValue(e);
                        const int32_t next = pseudo + slot.GetValue(e);
                        counts.SetValue(e, next >= population ? next - population : next);
                    }
                    if(pseudo>=t) h=copy.GetValue(e);
                }
                out.SetValue(j,h);
            } else {
                counts.SetValue(e, counts.GetValue(e)+1);
            }
        }
        auto next=pipe.FetchEventID(HardEvent::S_MTE2);
        SetFlag<HardEvent::S_MTE2>(next); WaitFlag<HardEvent::S_MTE2>(next);
        if constexpr(Map) {
            auto ready=pipe.FetchEventID(HardEvent::S_MTE3);
            SetFlag<HardEvent::S_MTE3>(ready); WaitFlag<HardEvent::S_MTE3>(ready);
            DataCopyPad(result[base],out,extent);
            auto done=pipe.FetchEventID(HardEvent::MTE3_S);
            SetFlag<HardEvent::MTE3_S>(done); WaitFlag<HardEvent::MTE3_S>(done);
        }
    }
    if constexpr(!Map) {
        auto ready=pipe.FetchEventID(HardEvent::S_MTE3);
        SetFlag<HardEvent::S_MTE3>(ready); WaitFlag<HardEvent::S_MTE3>(ready);
        DataCopy(matrix[pid*E],counts,E);
    }
}

extern "C" void real_count(GM_ADDR ids, GM_ADDR matrix, int n, int E, int n_weight, void* stream) {
    RealRoutesKernel<false><<<24,nullptr,stream>>>(ids,matrix,nullptr,nullptr,nullptr,n,E,n_weight);
}
extern "C" void real_prefix(GM_ADDR matrix, GM_ADDR hist, int E, void* stream) {
    RealCountPrefix<<<1,nullptr,stream>>>(matrix,hist,24,E);
}
extern "C" void real_map(GM_ADDR ids, GM_ADDR matrix, GM_ADDR table, GM_ADDR weights,
                         GM_ADDR result, int n, int E, int n_weight, void* stream) {
    RealRoutesKernel<true><<<24,nullptr,stream>>>(ids,matrix,table,weights,result,n,E,n_weight);
}

// Multi-replica relief apply for the relief chain only (binary/gj paths keep
// RealRoutesKernel<true>). Table is [8,E]: rows phy_0..phy_3 | wslot_0..wslot_2 | K.
// Per expert the K-1 cumulative float thresholds t_j = (int32)(cum_j * pop)
// replicate the binary kernel's expression exactly, so K=2 with a home-first
// table is decision-identical to it; the last replica takes the remainder.
// K<=1 (or garbage K) keeps the static binding and, like slot<0 in the binary
// kernel, does not advance the per-expert LCG sequence.
//
// v3 (2026-12-02): decision-table (dtab) + pointer walk. The type2 window
// msprof pinned this kernel as Scalar Bound (aiv_scalar_ratio 0.96): the v2
// hot loop costs 11 scalar UB accesses per token. v3 pre-bakes each expert's
// LCG decisions into a UB table with vector ops and reduces the walk to 5
// scalar accesses (ids read, ptr read, dtab read, ptr write, out write).
// Algebra: p_m = (cursor0 + m*stride) mod pop is the exact flattening of the
// iterated cursor (499*m == m*(499 mod pop) mod pop), seeded per block from
// the prefix row exactly like v2. The mod is a float-reciprocal divide with
// two-sided +-1 fixup (rem<0 -> +pop, rem>=pop -> -pop): the q_hat cast error
// is absorbed exactly; validity needs R=x/pop < 2^22 and the plugin gate
// n <= INT_MAX/499 bounds R by ~block_size, far inside. Segment starts are
// padded to 8 lanes (32B vector-write alignment); full-width 256-lane tail
// chunks may scribble past a segment into the next expert's head, which the
// ascending-e build order overwrites afterwards (unread when cnt==0). Blocks
// whose padded table exceeds the UB budget fall back to the v2 iterated walk
// (semantics unchanged). Equivalence: 31-case numpy sim (random / garbage-K /
// invalid ids / mod-stress n>1M / tile-cross, trunc AND round-nearest casts)
// is bit-exact against the v2 mirror and relief_multi_ref (sim_v3_dtab.py);
// chained with the 48-case device parity of v2 vs the frozen .so this gives
// v3 == v2 == production kernel. Production pin stays the frozen _C.abi3.so
// (045b4c18...); do NOT rebuild this file as the production kernel.
__global__ __aicore__ void RealRoutesMultiKernel(GM_ADDR ids_addr, GM_ADDR prefix_addr,
                                                 GM_ADDR tables_addr, GM_ADDR weights_addr,
                                                 GM_ADDR out_addr, int32_t n, int32_t E, int32_t n_weight) {
    constexpr int S = 24;
    constexpr int VL = 256;              // v3 构建向量宽度（256 int32 = 1KB，32B 对齐前提）
    constexpr int32_t kI32Max = 0x7fffffff;
    const int pid = GetBlockIdx();
    const int lo = SplitAndAlign(n, pid, S, 256);
    const int hi = SplitAndAlign(n, pid + 1, S, 256);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    // GM->UB 拷贝按 32B 块向下对齐：weights 必须按 8 元素向上取整拷贝
    //（分配器按 32B 填充，越界读安全；多出的槽位无人读），否则尾部槽位读到残留值。
    const int nw_pad = (n_weight + 7) & ~7;
    // v3 临时向量区 25*VL*4B：共享 iota/zero/one 3 + 专家常量 sV,pV,thrV,dV0..2 共 6 +
    // chunk 暂存 bV,tm,tx,tq,qp,rem,tt,iHi,iLo,b0,b1,b2,vv 共 12（int32）+ 浮点 xf,rf,rcpV 共 3。
    // dtab 预算沿用插件 160KB UB 口径扣除固定区与 4KB 余量。
    int32_t dtab_cap = (160*1024 - (2*kTileElements + 18*E + nw_pad)*4 - 25*VL*4 - 4096) / 4;
    dtab_cap &= ~7;                      // 段基 8 lane 对齐的前提
    pipe.InitBuffer(buf, (2*kTileElements + 18*E + nw_pad)*4 + 25*VL*4 + dtab_cap*4);
    auto all = buf.Get<int32_t>();
    auto ids = all;
    auto out = all[kTileElements];
    auto tbl = all[2*kTileElements];      // tbl[8][E]: rows phy_0..phy_3 | wslot_0..wslot_2 | K
    auto t0 = tbl[8*E];                   // t0[E]: 累计阈值 1（-1 = 静态绑定，不劈不分流）
    auto t1 = t0[E];                      // t1[E]: 累计阈值 2（-1 = 无）
    auto t2 = t1[E];                      // t2[E]: 累计阈值 3（-1 = 无）
    auto cursor = t2[E];                  // cursor[E]: LCG 游标（K>=2 且 pop>0 使用）
    auto stride = cursor[E];              // stride[E]: 499 % population
    auto total = stride[E];               // total[E]: 全调用每专家 token 数
    auto seedrow = total[E];              // seedrow[E]: 本块之前每专家累计（播种行）
    auto weights = seedrow[E].ReinterpretCast<float>();
    auto currow = seedrow[E + nw_pad];    // currow[E]: 本块结束时每专家累计（矩阵行 pid）
    auto cnt = currow[E];                 // cnt[E]: 本块每专家 token 数 = currow - seedrow
    auto off = cnt[E];                    // off[E]: dtab 段基（构建后兼作行走指针）
    auto dtab = off[E];                   // dtab[dtab_cap]: 每专家按块内序数的路由决策值
    auto iota = dtab[dtab_cap];           // iota[VL]: 0..255 常量斜坡（每核铺一次）
    auto zeroV = iota[VL]; auto oneV = zeroV[VL];
    auto sV = oneV[VL]; auto pV = sV[VL]; auto thrV = pV[VL];
    auto dV0 = thrV[VL]; auto dV1 = dV0[VL]; auto dV2 = dV1[VL];
    auto bV = dV2[VL]; auto tm = bV[VL]; auto tx = tm[VL]; auto tq = tx[VL];
    auto qp = tq[VL]; auto rem = qp[VL]; auto tt = rem[VL];
    auto iHi = tt[VL]; auto iLo = iHi[VL];
    auto b0 = iLo[VL]; auto b1 = b0[VL]; auto b2 = b1[VL]; auto vv = b2[VL];
    auto xf = vv[VL].ReinterpretCast<float>();
    auto rf = xf[VL]; auto rcpV = rf[VL];
    GlobalTensor<int32_t> in, matrix, result, placement;
    GlobalTensor<float> weight_gm;
    in.SetGlobalBuffer((__gm__ int32_t*)ids_addr);
    matrix.SetGlobalBuffer((__gm__ int32_t*)prefix_addr);
    placement.SetGlobalBuffer((__gm__ int32_t*)tables_addr);
    result.SetGlobalBuffer((__gm__ int32_t*)out_addr);
    weight_gm.SetGlobalBuffer((__gm__ float*)weights_addr);
    DataCopy(tbl, placement, 8*E);
    DataCopy(weights, weight_gm, nw_pad);
    DataCopy(total, matrix[(S-1)*E], E);
    DataCopy(currow, matrix[pid*E], E);
    if (pid > 0) DataCopy(seedrow, matrix[(pid-1)*E], E);
    if (pid==0) Duplicate<int32_t>(seedrow,0,E);
    auto vs=pipe.FetchEventID(HardEvent::V_S);
    SetFlag<HardEvent::V_S>(vs); WaitFlag<HardEvent::V_S>(vs);
    auto ms=pipe.FetchEventID(HardEvent::MTE2_S);
    SetFlag<HardEvent::MTE2_S>(ms); WaitFlag<HardEvent::MTE2_S>(ms);
    // ---- setup：按专家预计算累计阈值行 + LCG 播种（-1 哨兵 = 静态绑定）----
    for(int e=0;e<E;++e) {
        const int32_t population = total.GetValue(e);
        const int32_t k = tbl.GetValue(e+7*E);
        const bool live = k>=2 && k<=4 && population>0;
        float cum = 0.0f;
        if (live) {
            cum += weights.GetValue(tbl.GetValue(e+4*E));
            t0.SetValue(e, static_cast<int32_t>(cum*population));
            // Same walk continuation as the binary kernel: preceding blocks
            // already consumed seedrow.GetValue(e) ordinals for this expert.
            const int32_t seq = seedrow.GetValue(e);
            const int32_t seed = seq == population ? 0 : seq;
            cursor.SetValue(e, (seed * 499 + 41) % population);
            stride.SetValue(e, 499 % population);
        } else {
            t0.SetValue(e, -1);
        }
        if (live && k>2) {
            cum += weights.GetValue(tbl.GetValue(e+5*E));
            t1.SetValue(e, static_cast<int32_t>(cum*population));
        } else {
            t1.SetValue(e, -1);
        }
        if (live && k>3) {
            cum += weights.GetValue(tbl.GetValue(e+6*E));
            t2.SetValue(e, static_cast<int32_t>(cum*population));
        } else {
            t2.SetValue(e, -1);
        }
    }
    // ---- v3 段扫描：cnt（本块每专家计数）与 8 lane 对齐的 dtab 段基 ----
    int32_t acc = 0;
    for(int e=0;e<E;++e) {
        const int32_t c = currow.GetValue(e) - seedrow.GetValue(e);
        cnt.SetValue(e, c);
        off.SetValue(e, acc);
        acc += (c + 7) & ~7;
    }
    const bool fast = acc + VL <= dtab_cap;
    if (fast) {
        for(int i=0;i<VL;++i) iota.SetValue(i,i);
        auto sv=pipe.FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(sv); WaitFlag<HardEvent::S_V>(sv);
        Duplicate<int32_t>(zeroV,0,VL);
        Duplicate<int32_t>(oneV,1,VL);
        // ---- v3 构建：按专家升序；尾块整宽越界写由后写专家覆盖（cnt==0 段无人读）----
        for(int e=0;e<E;++e) {
            const int32_t c = cnt.GetValue(e);
            if(c<=0) continue;
            const int32_t seg = off.GetValue(e);
            const int32_t k = tbl.GetValue(e+7*E);
            const int32_t population = total.GetValue(e);
            const bool live = k>=2 && k<=4 && population>0 && t0.GetValue(e)>=0;
            if(!live) {
                Duplicate<int32_t>(dtab[seg], tbl.GetValue(e), c);
                continue;
            }
            const int32_t st = stride.GetValue(e);
            const float rcp = 1.0f / static_cast<float>(population);
            Duplicate<int32_t>(sV, st, VL);
            Duplicate<int32_t>(pV, population, VL);
            Duplicate<float>(rcpV, rcp, VL);
            const int32_t pj[4] = {tbl.GetValue(e), tbl.GetValue(e+E),
                                   tbl.GetValue(e+2*E), tbl.GetValue(e+3*E)};
            Duplicate<int32_t>(dV0, pj[1]-pj[0], VL);
            Duplicate<int32_t>(dV1, pj[2]-pj[1], VL);
            Duplicate<int32_t>(dV2, pj[3]-pj[2], VL);
            const int32_t tj[3] = {t0.GetValue(e),
                                   k>2 ? t1.GetValue(e) : kI32Max,
                                   k>3 ? t2.GetValue(e) : kI32Max};
            int32_t basev = cursor.GetValue(e);
            for(int32_t b=0;b<c;b+=VL) {
                Duplicate<int32_t>(bV, basev, VL);
                basev += VL * st;
                Mul<int32_t>(tm, iota, sV, VL);
                Add<int32_t>(tx, tm, bV, VL);              // x = cursor0 + m*stride
                Cast<float, int32_t>(xf, tx, RoundMode::CAST_NONE, VL);
                Mul<float>(rf, xf, rcpV, VL);
                Cast<int32_t, float>(tq, rf, RoundMode::CAST_TRUNC, VL);  // q̂，±1 由双侧修正吸收
                Mul<int32_t>(qp, tq, pV, VL);
                Sub<int32_t>(rem, tx, qp, VL);             // rem ∈ (−pop, 2·pop)
                // 下折：rem − pop·[rem ≥ pop]（整数指示：rem−pop+1 夹到 {0,1}）
                Sub<int32_t>(tt, rem, pV, VL);
                Add<int32_t>(tt, tt, oneV, VL);
                Max<int32_t>(tt, tt, zeroV, VL);
                Min<int32_t>(iHi, tt, oneV, VL);
                Mul<int32_t>(tt, iHi, pV, VL);
                Sub<int32_t>(rem, rem, tt, VL);
                // 上折：rem + pop·[rem < 0]
                Sub<int32_t>(tt, zeroV, rem, VL);
                Max<int32_t>(tt, tt, zeroV, VL);
                Min<int32_t>(iLo, tt, oneV, VL);
                Mul<int32_t>(tt, iLo, pV, VL);
                Add<int32_t>(rem, rem, tt, VL);            // pm = x mod pop，精确
                // 阈值指示 b_j = [pm ≥ t_j]（无效阈值用 INT_MAX 哨兵，恒假）
                for(int j=0;j<3;++j) {
                    Duplicate<int32_t>(thrV, tj[j], VL);
                    Sub<int32_t>(tt, rem, thrV, VL);
                    Add<int32_t>(tt, tt, oneV, VL);
                    Max<int32_t>(tt, tt, zeroV, VL);
                    if(j==0)      Min<int32_t>(b0, tt, oneV, VL);
                    else if(j==1) Min<int32_t>(b1, tt, oneV, VL);
                    else          Min<int32_t>(b2, tt, oneV, VL);
                }
                // 望远镜拼值：v = p0 + Σ b_j·(p_{j+1} − p_j)
                Duplicate<int32_t>(vv, pj[0], VL);
                Mul<int32_t>(tt, b0, dV0, VL); Add<int32_t>(vv, vv, tt, VL);
                Mul<int32_t>(tt, b1, dV1, VL); Add<int32_t>(vv, vv, tt, VL);
                Mul<int32_t>(tt, b2, dV2, VL); Add<int32_t>(vv, vv, tt, VL);
                Add<int32_t>(dtab[seg + b], vv, zeroV, VL);  // 整宽写（段基 8 lane 对齐）
            }
        }
        auto bv=pipe.FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(bv); WaitFlag<HardEvent::V_S>(bv);
    }
    for(int base=lo;base<hi;base+=kTileElements) {
        int len=hi-base < kTileElements ? hi-base:kTileElements;
        DataCopyExtParams extent{1,ByteSize<int32_t>(len),0,0,0};
        DataCopyPadExtParams<int32_t> pad{false,0,0,0};
        DataCopyPad(ids,in[base],extent,pad);
        auto sync=pipe.FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(sync); WaitFlag<HardEvent::MTE2_S>(sync);
        if (fast) {
            // v3 行走：每 token 5 次标量 UB 访问（非法 id 不推进指针，同 v2/ref）
            for(int j=0;j<len;++j) {
                int e=ids.GetValue(j);
                if(e<0) e+=E;
                if(e<0 || e>=E) { out.SetValue(j,-1); continue; }
                const int idx=off.GetValue(e);
                out.SetValue(j, dtab.GetValue(idx));
                off.SetValue(e, idx+1);
            }
        } else {
            // v2 迭代路径回退（dtab 超预算的大块）：与冻结内核语义一致
            for(int j=0;j<len;++j) {
                int e=ids.GetValue(j);
                if(e<0) e+=E;
                if(e<0 || e>=E) { out.SetValue(j,-1); continue; }
                int h=tbl.GetValue(e);
                const int t=t0.GetValue(e);
                if(t>=0) {
                    const int pseudo=cursor.GetValue(e);
                    const int32_t population=total.GetValue(e);
                    const int32_t next=pseudo+stride.GetValue(e);
                    cursor.SetValue(e, next>=population ? next-population : next);
                    int c=0;
                    if(pseudo>=t) {
                        c=1;
                        const int tu=t1.GetValue(e);
                        if(tu>=0 && pseudo>=tu) {
                            c=2;
                            const int tv=t2.GetValue(e);
                            if(tv>=0 && pseudo>=tv) c=3;
                        }
                    }
                    h=tbl.GetValue(e+c*E);
                }
                out.SetValue(j,h);
            }
        }
        auto next2=pipe.FetchEventID(HardEvent::S_MTE2);
        SetFlag<HardEvent::S_MTE2>(next2); WaitFlag<HardEvent::S_MTE2>(next2);
        auto ready=pipe.FetchEventID(HardEvent::S_MTE3);
        SetFlag<HardEvent::S_MTE3>(ready); WaitFlag<HardEvent::S_MTE3>(ready);
        DataCopyPad(result[base],out,extent);
        auto done=pipe.FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(done); WaitFlag<HardEvent::MTE3_S>(done);
    }
}
extern "C" void real_map_multi(GM_ADDR ids, GM_ADDR matrix, GM_ADDR table, GM_ADDR weights,
                               GM_ADDR result, int n, int E, int n_weight, void* stream) {
    RealRoutesMultiKernel<<<24,nullptr,stream>>>(ids,matrix,table,weights,result,n,E,n_weight);
}

extern "C" void ordered_map(GM_ADDR ids, GM_ADDR matrix, GM_ADDR table, GM_ADDR limits,
                            GM_ADDR out, int n, int experts, void* stream) {
    RealRoutesKernel<true,true><<<24,nullptr,stream>>>(ids,matrix,table,limits,out,n,experts,0);
}
