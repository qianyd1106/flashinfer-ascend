/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_mhc_hc_pre_cube.h
 * \brief mega_mhc 阶段 B：hc_pre Cube（AIC 消费，DESIGN.md §3.5.4 / P1 性能迭代）
 *
 * 每个 (M tile, K chunk) 迭代内：
 *   1) B 操作数（hcFn 的 24 路 gate）按 Nd2Nz 装入 L1（nValue = 24，srcDValue = k，
 *      dstNzC0Stride = 32）：
 *      - AT = float（兼容路径）：单槽 FP32 hcFn；
 *      - AT = bfloat16_t（零 staging 快路）：hi / lo 各占槽位对中的一槽（槽位 2k / 2k+1），
 *        每组 K=32 做两次 BF16 Mmad 累加到同一 L0C，等价 FP32 乘积精度。
 *   2) A 操作数按 Nd2Nz 装入 L1（nValue = curML1，dValue = 32 对齐后的 K）：
 *      - 快路：直接读 BF16 h，srcDValue = k，源偏移 = mTile * k（零 staging）；
 *      - 兼容路径：读 wsHq 的 FP32 staging，srcDValue = kStagingPitch，
 *        源偏移 = parity * mL1Size * kStagingPitch。
 *   3) 投影：Mmad{m = CeilAlign(curML1,16), n = 24, k = 32}，K 方向在 L0C 内持续累加；
 *   4) 写回：nz2nd，目标 wsMix[kBlk][mTile][0:24]。
 *
 * 相对迭代一实现删除：Gram 平方和（MmadA2 / LoadAToL0B → NZ→NZ Fixpipe）与 wsSquareSum 读写
 * ——阶段 C 的 rstd 由 AIV 侧重读 BF16 h 现算（见 mega_mhc_hc_pre_vector.h），不再需要 Gram。
 *
 * 保留的显式依赖：FIX_M（Fixpipe 读 L0C -> 下一次 Mmad 写 L0C）。
 * 跨核握手粒度随路径不同，必须与 AIV 生产者（mega_mhc_hc_post*.h）严格配平：
 *   - 快路（AT = bfloat16_t）：粒度 = M tile。本 tile 的首个 K chunk 在 CopyInB1 之后 Wait 8 号
 *     flag（AIV 已写完本 tile 全部行、全部 K 的 h），tile 内全部 chunk 算完并写回后 Set 一次 9 号；
 *   - 兼容路径（AT = float）：粒度 = (M tile, K chunk)。逐 chunk Wait 8 号（AIV 已写好该 chunk 的
 *     wsHq slot）-> 计算 -> Set 9 号（该 slot 已消费，AIV 方可写下一 chunk）。
 *   两者不可混用：nK>1 时按 tile 汇聚会使 AIV 少收 (nK-1) 个 9 号信用（L1_018 实测挂死），
 *   且 AIC 会在 AIV 写第 2 个 chunk 之前读走脏 slot。
 */

#ifndef __MEGA_MHC_HC_PRE_CUBE_H__
#define __MEGA_MHC_HC_PRE_CUBE_H__

#include "mega_mhc_common.h"
#include "mega_mhc_tiling_data.h"

namespace MegaMhc {

template <typename AT>
class MegaMhcHcPreCube {
public:
    __aicore__ inline MegaMhcHcPreCube() {}

    // fnA / fnB / aSrc 的语义随 AT 变化（见文件头）：
    //   AT = float      : fnA = hcFn(FP32)，fnB 未用，aSrc = wsHq staging
    //   AT = bfloat16_t : fnA = hcFn 的 hi，fnB = hcFn 的 lo，aSrc = BF16 h
    __aicore__ inline void Init(GM_ADDR fnA, GM_ADDR fnB, GM_ADDR aSrc, GM_ADDR wsMix,
        const MegaMhcTilingData* tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        fnHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AT*>(fnA));
        if constexpr (sizeof(AT) == 2U) {
            fnLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AT*>(fnB));
        }
        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AT*>(aSrc));
        mixGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsMix));

        TBuf<TPosition::A1> l1aBuf;
        pipe->InitBuffer(l1aBuf, 2U * kASlotElems * static_cast<uint32_t>(sizeof(AT)));
        l1a_ = l1aBuf.Get<AT>();

        TBuf<TPosition::B1> l1bBuf;
        pipe->InitBuffer(l1bBuf, kBSlots * A_L1_SIZE * static_cast<uint32_t>(sizeof(AT)));
        l1b_ = l1bBuf.Get<AT>();

        TBuf<TPosition::A2> l0aBuf;
        pipe->InitBuffer(l0aBuf, 2U * L0AB_BUF_OFFSET * static_cast<uint32_t>(sizeof(AT)));
        l0a_ = l0aBuf.Get<AT>();

        TBuf<TPosition::B2> l0bBuf;
        pipe->InitBuffer(l0bBuf, 2U * L0AB_BUF_OFFSET * static_cast<uint32_t>(sizeof(AT)));
        l0b_ = l0bBuf.Get<AT>();

        TBuf<TPosition::CO1> l0cBuf;
        pipe->InitBuffer(l0cBuf, L0C_ALLOC_BYTES);
        l0c_ = l0cBuf.Get<float>();

        for (uint32_t i = 0U; i < kBufNum; ++i) {
            SetFlag<HardEvent::MTE1_MTE2>(EV_MTE1_MTE2_A + static_cast<int32_t>(i));
            SetFlag<HardEvent::MTE1_MTE2>(EV_MTE1_MTE2_B + static_cast<int32_t>(i));
        }
        SetFlag<HardEvent::FIX_M>(EV_FIX_M);
    }

    // 区间 [mBase, mEnd) x [kBase, kEnd)，粒度 mL1Size / kChunkSize
    __aicore__ inline void Process(uint32_t mBase, uint32_t mEnd, uint32_t kBase, uint32_t kEnd)
    {
        const uint32_t mL1Size = tiling_->mL1Size;
        const uint32_t kChunkSize = tiling_->kChunkSize;
        for (uint32_t mTile = mBase; mTile < mEnd; mTile += mL1Size) {
            const uint32_t realMSize = MinU(mL1Size, mEnd - mTile);
            [[maybe_unused]] bool waitTile = true;
            for (uint32_t kChunk = kBase; kChunk < kEnd; kChunk += kChunkSize) {
                const uint32_t realK = MinU(kChunkSize, kEnd - kChunk);
                MmParams mm;
                mm.curML1 = realMSize;
                mm.curKL1 = tiling_->kL1Size;
                mm.curNL1 = MIX_HC;
                mm.singleCoreK = realK;
                mm.nOutSize = tiling_->mixHcAlign;
                mm.kGmBaseOffset = kChunk;
                mm.mGmBase = mTile;
                mm.kGmSize = tiling_->k;
                mm.isLastK = (kChunk + kChunkSize >= kEnd);
                mm.isFirstK = (kChunk == kBase);

                // B 操作数预取：只依赖 GM，先于 CrossCoreWaitFlag(8) 发起
                WaitBL1Mte1ToMte2Flag();
                CopyInB1(kChunk, realK, mm);

                if constexpr (sizeof(AT) == 4U) {
                    // 8 号 flag（兼容路径，逐 chunk）：等待配对的 2 个 AIV 子核把本 chunk 的
                    // wsHq slot 写完。与 mega_mhc_hc_post.h 的逐 (M tile, K chunk) 生产粒度配平。
                    CrossCoreWaitFlag(FLAG_AIV_TO_AIC);
                } else {
                    // 8 号 flag（快路，逐 tile）：AIV 每 tile 写完 h 的全部 K 后只 Set 一次，
                    // 本 tile 的首个 chunk 前等待即可（后续 chunk 直接读 GM h，无 staging 覆盖风险）。
                    if (waitTile) {
                        CrossCoreWaitFlag(FLAG_AIV_TO_AIC);
                        waitTile = false;
                    }
                }
                ComputeChunk(mTile, mm);
                SetBL1Mte1ToMte2Flag();
                l1aParity_ ^= 1U;
                if constexpr (sizeof(AT) == 4U) {
                    // 9 号 flag（兼容路径，逐 chunk）：本 chunk 的 wsHq slot 已消费，
                    // AIV 可写下一 chunk（双缓冲 slot 奇偶与 AIV 的 parity 一致）。
                    CrossCoreSetFlag<SYNC_MODE2_VAL, PIPE_FIX>(FLAG_AIC_TO_AIV);
                }
            }
            if constexpr (sizeof(AT) == 2U) {
                // 9 号 flag（快路，逐 tile）：本 M tile 消费完毕（广播给配对的 2 个 AIV 子块）
                CrossCoreSetFlag<SYNC_MODE2_VAL, PIPE_FIX>(FLAG_AIC_TO_AIV);
            }
        }
    }

    __aicore__ inline void End()
    {
        for (uint32_t i = 0U; i < kBufNum; ++i) {
            WaitFlag<HardEvent::MTE1_MTE2>(EV_MTE1_MTE2_A + static_cast<int32_t>(i));
            WaitFlag<HardEvent::MTE1_MTE2>(EV_MTE1_MTE2_B + static_cast<int32_t>(i));
        }
        WaitFlag<HardEvent::FIX_M>(EV_FIX_M);
    }

private:
    struct MmParams {
        uint32_t curML1;
        uint32_t curKL1;
        uint32_t curNL1;
        uint32_t singleCoreK;
        uint32_t nOutSize;
        uint32_t kGmBaseOffset;
        uint32_t mGmBase;
        uint32_t kGmSize;
        bool isLastK;
        bool isFirstK;
    };

    static constexpr uint32_t kBufNum = 2U;
    // C0 元素数：BF16 = 16，FP32 = 8
    static constexpr uint32_t kC0 = BLOCK_BYTES / static_cast<uint32_t>(sizeof(AT));
    // A 槽位元素数：128 KiB / sizeof(AT)（BF16 时元素数翻倍，字节数不变）
    static constexpr uint32_t kASlotElems = (128U * 1024U) / static_cast<uint32_t>(sizeof(AT));
    // B 槽位数：FP32 两槽（各 128 KiB），BF16 四槽（各 64 KiB）——总字节数均 256 KiB
    static constexpr uint32_t kBSlots = (sizeof(AT) == 2U) ? 4U : 2U;
    // 每个双缓冲序号占用的槽数：BF16 的 hi / lo 必须是互不重叠的槽位对（2k / 2k+1），
    // 否则第 k 拍的 hi 会覆盖第 k-1 拍的 lo，而 MTE1_MTE2_B 信用只保护同奇偶的槽位。
    static constexpr uint32_t kBSlotPair = (sizeof(AT) == 2U) ? 2U : 1U;
    // P5：16 bit 快路把单个 Mmad 的 K 从 32 提到 256/128/64（一条指令覆盖 16/8/4 个 k 分组），
    // L0 子块迭代数随之降到 1/8、1/4、1/2 ⇒ 按比例省去 MTE1/M 成对同步与 Mmad 发射。
    // 约束：L0A 单 tile 只占 slot 0（16384 个元素），要求 ceil(m,16)*kStep <= 16384：
    //   mAligned <= 64  → k=256；mAligned <= 128 → k=128；更大 → k=64（恒成立）。
    // L0B：hi/lo 各占 ceil(n,16)*kStep 元素（k=256、n=32 时为 8192，恰为半个 L0B 缓冲）。
    // FP32 兼容路径保持 K=32（其 C0=8，L0B 的 k 分组数与 16 bit 不同）。
    static constexpr uint32_t kL0Step = (sizeof(AT) == 2U) ? 256U : K_L0_SIZE;
    static constexpr uint32_t kL0StepMid = (sizeof(AT) == 2U) ? 128U : K_L0_SIZE;
    static constexpr uint32_t kL0StepNarrow = (sizeof(AT) == 2U) ? 64U : K_L0_SIZE;
    static constexpr uint32_t kL0RowsWide = 64U;  // mAligned <= 64 时可用 256-K 的 Mmad
    static constexpr uint32_t kL0RowsMid = 128U;  // mAligned <= 128 时可用 128-K 的 Mmad
    // L0B 内 hi / lo 两份的分隔元素数（n 平面 32 x 最大 kStep=256 → 8192 元素 = 16 KiB）
    static constexpr uint32_t kL0BSplitElems = 32U * kL0Step;
    // Mmad 的 n 必须按分形对齐：16 bit 的 MMA 原子为 m16n16k16，n 须为 16 的整数倍，
    // 24 不合法（会在 cube 侧触发 L0C 读写冲突）；FP32 原子为 m16n8k*，n = 24 合法。
    // B 的 L1 n 平面本已是 CeilAlign(24,16)=32，故 16 bit 只需把 n 抬到 32，
    // 多出的 24..31 列落在 wsMix 行内 128 元素的对齐区内，阶段 C 只读 0..23，不受影响。
    static constexpr uint32_t kMmadN = (sizeof(AT) == 2U) ? 32U : MIX_HC;

    // 事件 ID 分配原则：长信用（跨子块存活）各占独立 ID；相邻 Set+Wait 的成对同步
    // 统一用 EV_L0_PAIR（同一时刻只有一个在飞行），避免不同流水对复用同一 ID 导致
    // 信用被错误消费（实测会表现为随机挂死 + L0 数据丢失）。
    static constexpr int32_t EV_MTE2_MTE1_A = 0;  // MTE2->MTE1 : A 的 L1 双缓冲（ID 0/1）
    static constexpr int32_t EV_MTE1_MTE2_A = 2;  // MTE1->MTE2 : A 的 L1 双缓冲（ID 2/3）
    static constexpr int32_t EV_MTE1_MTE2_B = 4;  // MTE1->MTE2 : B 的 L1 四槽（ID 4/5）
    static constexpr int32_t EV_FIX_M = 6;        // FIX->M    : L0C 复用
    static constexpr int32_t EV_L0_PAIR = 7;      // 相邻成对：MTE1->M / M->MTE1

    // ---------------------------------------------------------------
    // B 操作数（hcFn，hi / lo 两槽仅在 16 bit 快路使用）
    // ---------------------------------------------------------------
    __aicore__ inline void CopyInB1(uint32_t kChunk, uint32_t realK, const MmParams& mm)
    {
        const uint32_t slot = (l1bLoopIdx_ % kBufNum) * kBSlotPair;
        // B tile 必须覆盖整个 chunk：ComputeChunk 内按 kL1Size 切成多个 L1 子块，
        // 每个子块都从同一份 B tile 取 chunk 内绝对 K 段（与基线 hc_pre 同口径）。
        const uint32_t kL1 = realK;
        const uint32_t nPlane = CeilAlignU(mm.curNL1, BLOCK_CUBE); // dstNzC0Stride = 32
        // K 尾段补齐（仅 FP32 兼容路径可命中：快路 k % 32 == 0，realK 恒 32 对齐）：
        // L1 B tile 的 K 分组 g = k/kC0 起始地址 = g * (nPlane * kC0)，
        // [kL1, RoundUp(kL1,32)) 若不清理则是上一拍残留，会与 A 侧 0 相乘产生 NaN/inf。
        if constexpr (sizeof(AT) == 4U) {
            if ((kL1 % K_L0_SIZE) != 0U) {
                const uint32_t kGroupStart = (kL1 / kC0) * kC0;
                const uint32_t kGroupEnd = CeilAlignU(kL1, K_L0_SIZE);
                // 每个 K 分组占 nPlane 个 32 B block：[(kGroupStart..kGroupEnd) / kC0] 组
                const uint32_t padBlocks = ((kGroupEnd - kGroupStart) / kC0) * nPlane;
                Fill(l1b_[slot * A_L1_SIZE + kGroupStart * nPlane],
                    InitConstValueParams<AT>{1U, static_cast<uint16_t>(padBlocks), 0U, static_cast<AT>(0.0F)});
            }
        }
        Nd2NzParams p;
        p.ndNum = 1U;
        p.nValue = static_cast<uint16_t>(mm.curNL1);
        p.dValue = static_cast<uint16_t>(kL1);
        p.srcNdMatrixStride = 1U;
        p.srcDValue = static_cast<uint16_t>(mm.kGmSize);
        p.dstNzC0Stride = static_cast<uint16_t>(nPlane);
        p.dstNzNStride = 1U;
        p.dstNzMatrixStride = 1U;
        DataCopy(l1b_[slot * A_L1_SIZE], fnHiGm_[static_cast<int64_t>(kChunk)], p);
        if constexpr (sizeof(AT) == 2U) {
            DataCopy(l1b_[(slot + 1U) * A_L1_SIZE], fnLoGm_[static_cast<int64_t>(kChunk)], p);
        }
    }

    __aicore__ inline void SetBL1Mte1ToMte2Flag()
    {
        SetFlag<HardEvent::MTE1_MTE2>(EV_MTE1_MTE2_B + static_cast<int32_t>(l1bLoopIdx_ % kBufNum));
        ++l1bLoopIdx_;
    }

    __aicore__ inline void WaitBL1Mte1ToMte2Flag()
    {
        WaitFlag<HardEvent::MTE1_MTE2>(EV_MTE1_MTE2_B + static_cast<int32_t>(l1bLoopIdx_ % kBufNum));
    }

    // ---------------------------------------------------------------
    // 一个 (M tile, K chunk) 的 K 子块流水（与基线 ComputeDecode 同构）
    // ---------------------------------------------------------------
    __aicore__ inline void ComputeChunk(uint32_t mTile, const MmParams& mm)
    {
        curML1_ = mm.curML1;
        if (mm.isFirstK) {
            // FIX_M：上一个 M tile 的 Fixpipe 读完 L0C 后，本 tile 才能重新写 L0C
            WaitFlag<HardEvent::FIX_M>(EV_FIX_M);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EV_MTE1_MTE2_A + static_cast<int32_t>(l1aLoopIdx_ % kBufNum));
        uint32_t kGmOffset = 0U;
        uint32_t curKL1Size = MinU(mm.curKL1, mm.singleCoreK - kGmOffset);
        CopyInA1(curKL1Size, kGmOffset, l1aLoopIdx_, mm);
        SetFlag<HardEvent::MTE2_MTE1>(EV_MTE2_MTE1_A + static_cast<int32_t>(l1aLoopIdx_ % kBufNum));
        kGmOffset += mm.curKL1;

        while (kGmOffset < mm.singleCoreK) {
            WaitFlag<HardEvent::MTE1_MTE2>(EV_MTE1_MTE2_A + static_cast<int32_t>((l1aLoopIdx_ + 1U) % kBufNum));
            const uint32_t nextKL1Size = MinU(mm.curKL1, mm.singleCoreK - kGmOffset);
            CopyInA1(nextKL1Size, kGmOffset, l1aLoopIdx_ + 1U, mm);
            SetFlag<HardEvent::MTE2_MTE1>(EV_MTE2_MTE1_A + static_cast<int32_t>((l1aLoopIdx_ + 1U) % kBufNum));

            WaitFlag<HardEvent::MTE2_MTE1>(EV_MTE2_MTE1_A + static_cast<int32_t>(l1aLoopIdx_ % kBufNum));
            ComputeKSubBlocks(curKL1Size, kGmOffset - mm.curKL1, l1aLoopIdx_, false, mm);
            SetFlag<HardEvent::MTE1_MTE2>(EV_MTE1_MTE2_A + static_cast<int32_t>(l1aLoopIdx_ % kBufNum));
            ++l1aLoopIdx_;
            kGmOffset += mm.curKL1;
            curKL1Size = nextKL1Size;
        }

        WaitFlag<HardEvent::MTE2_MTE1>(EV_MTE2_MTE1_A + static_cast<int32_t>(l1aLoopIdx_ % kBufNum));
        ComputeKSubBlocks(curKL1Size, kGmOffset - mm.curKL1, l1aLoopIdx_, mm.isLastK, mm);
        SetFlag<HardEvent::MTE1_MTE2>(EV_MTE1_MTE2_A + static_cast<int32_t>(l1aLoopIdx_ % kBufNum));
        ++l1aLoopIdx_;

        if (mm.isLastK) {
            Fixp(mTile, mm);
        }
    }

    // A 操作数：快路直接读 BF16 h（行 pitch = k），兼容路径读 FP32 staging（行 pitch = kStagingPitch）
    __aicore__ inline void CopyInA1(uint32_t kL1Size, uint32_t kL1Offset, uint32_t l1LoopIdx, const MmParams& mm)
    {
        const uint32_t dValue = MinU(mm.curKL1, CeilAlignU(kL1Size, K_L0_SIZE));
        int64_t aSrcBase = 0;
        uint32_t aSrcPitch = 0;
        if constexpr (sizeof(AT) == 4U) {
            aSrcBase = static_cast<int64_t>(l1aParity_) * static_cast<int64_t>(tiling_->mL1Size) *
                static_cast<int64_t>(tiling_->kStagingPitch);
            aSrcPitch = tiling_->kStagingPitch;
        } else {
            // 快路 A 直接来自 GM 的整行 h（行 pitch = k），因此 chunk 内的相对偏移必须叠加
            // 本 chunk 在整行中的绝对起点 mm.kGmBaseOffset：兼容路径的 staging 每 chunk 重新
            // 落盘（AIV 只写本 chunk 的列），故只需相对偏移；快路若漏加，k > kChunkSize 时
            // 每个 chunk 都会重复读 h 的第 0 段（实测 L0_011 d=1024 k=4096 投影整体错误）。
            aSrcBase = static_cast<int64_t>(mm.mGmBase) * static_cast<int64_t>(tiling_->k) +
                static_cast<int64_t>(mm.kGmBaseOffset);
            aSrcPitch = tiling_->k;
        }
        Nd2NzParams p;
        p.ndNum = 1U;
        p.nValue = static_cast<uint16_t>(mm.curML1);
        p.dValue = static_cast<uint16_t>(dValue);
        p.srcNdMatrixStride = 1U;
        p.srcDValue = static_cast<uint16_t>(aSrcPitch);
        p.dstNzC0Stride = static_cast<uint16_t>(CeilAlignU(mm.curML1, BLOCK_CUBE));
        p.dstNzNStride = 1U;
        p.dstNzMatrixStride = 1U;
        DataCopy(l1a_[(l1LoopIdx % kBufNum) * kASlotElems], aGm_[aSrcBase + static_cast<int64_t>(kL1Offset)], p);
    }

    __aicore__ inline void ComputeKSubBlocks(uint32_t curKL1Size, uint32_t kChunkPos, uint32_t l1LoopIdx,
        bool isLastChunk, const MmParams& mm)
    {
        // 16 bit：按 mAligned 选 Mmad 的 K（L0A slot 容量允许的最大档），FP32 恒为 32
        const uint32_t mAlignedK = CeilAlignU(mm.curML1, BLOCK_CUBE);
        uint32_t kMaxStep = kL0StepNarrow;
        if constexpr (sizeof(AT) == 2U) {
            if (mAlignedK <= kL0RowsWide) {
                kMaxStep = kL0Step;
            } else if (mAlignedK <= kL0RowsMid) {
                kMaxStep = kL0StepMid;
            }
        }
        for (uint32_t kL1Offset = 0U; kL1Offset < curKL1Size; kL1Offset += kMaxStep) {
            // 16 bit 快路：k % 32 == 0 但未必与 kMaxStep 对齐（例如 d = 40 ⇒ k = 160），
            // 末子块按剩余量收尾（剩余量仍是 32 的倍数 ⇒ channelSize 合法）。
            // FP32 兼容路径**必须**保持 K=32：其 chunk 的实际 K 可小于 32（d=1/4/5 等 k<32 的
            // shape），原实现的 L1 B tile 已把 [kL1, RoundUp(kL1,32)) 零填充、Mmad 固定按 k=32 计算；
            // 若按剩余量收缩（如 k=4），FP32 Mmad 的 K 对齐（kDirectionAlign，8 的倍数）不满足，
            // 会得到错误的投影（P5 回归实测 L1_014/016/086/111/136 等 110 个 k<32 用例失败）。
            const uint32_t kStep = (sizeof(AT) == 4U) ? K_L0_SIZE : MinU(kMaxStep, curKL1Size - kL1Offset);
            const bool isLastL0 = isLastChunk && ((kL1Offset + kStep) >= curKL1Size);
            const bool isFirstL0 = mm.isFirstK && ((kChunkPos + kL1Offset) == 0U);

            // ⚠ L0 侧一律单槽 + 逐子块排空（与穿刺 bf16_mmad_20261117 的 l0Double=0 口径一致）。
            //   双缓冲 + 跨子块信用在本平台实测不可靠：hi/lo 两次 LoadData 中偶发丢失（表现为
            //   投影少一半 lo 项）以及随机挂死。
            LoadAToL0A(kL1Offset, l1LoopIdx, mm, kStep);
            LoadBToL0B(kL1Offset, kChunkPos, mm, 0U, kStep);
            if constexpr (sizeof(AT) == 2U) {
                LoadBToL0B(kL1Offset, kChunkPos, mm, 1U, kStep);
            }
            MegaSyncNow<HardEvent::MTE1_M>(EV_L0_PAIR);
            if constexpr (sizeof(AT) == 2U) {
                // hi 与 lo 两次 Mmad 累加到同一 L0C；FINAL 落在 lo（本 chunk 最后一组）。
                // ⚠ 两次 Mmad 复用同一 L0A/L0B 基址，中间必须有 M-pipe 屏障：
                //   否则硬件会把相邻 MAD 合并/乱序，L0C 结果整体错乱（穿刺 bf16_mmad_20261117 复现并验证）。
                MmadAB(isFirstL0, false, 0U, kStep);
                PipeBarrier<PIPE_M>();
                MmadAB(false, isLastL0, 1U, kStep);
            } else {
                MmadAB(isFirstL0, isLastL0, 0U, kStep);
            }
            // 排空 M 流水后下一子块才能改写 L0A/L0B
            MegaSyncNow<HardEvent::M_MTE1>(EV_L0_PAIR);
        }
    }

    // 一次 3D 载入 kStep 个 K。FP32 兼容路径沿用原口径（channelSize = kExtension = 32，
    // 由 L1 B/ A 的零填充补足 k < 32 的尾块）；16 bit 快路把 channelSize / kExtension
    // 直接取 kStep（64/128/256，均为 N*16 的合法值），由硬件按 k 分组写入 L0A 的
    // [k1][m1][16][16] 排布。L0A 缓冲为 2 个 slot（共 16384 元素），单 tile 只用
    // slot 0，故按 §kL0RowsWide/kL0RowsMid 选档保证 ceil(m,16)*kStep <= 16384。
    __aicore__ inline void LoadAToL0A(uint32_t kL1Offset, uint32_t l1LoopIdx, const MmParams& mm, uint32_t kStep)
    {
        static constexpr IsResetLoad3dConfig LOAD3DV2_CONFIG = {true, true};
        LoadData3DParamsV2<AT> p;
        p.l1H = static_cast<uint16_t>(CeilDivU(mm.curML1, BLOCK_CUBE));
        p.l1W = static_cast<uint16_t>(BLOCK_CUBE);
        p.channelSize = static_cast<uint16_t>(K_L0_SIZE);
        p.padList[0] = 0;
        p.padList[1] = 0;
        p.padList[2] = 0;
        p.padList[3] = 255; // 尾部数据不影响滑窗结果
        p.mExtension = static_cast<uint16_t>(CeilAlignU(mm.curML1, BLOCK_CUBE));
        p.kExtension = static_cast<uint16_t>(K_L0_SIZE);
        p.mStartPt = 0;
        p.kStartPt = 0;
        p.strideW = 1;
        p.strideH = 1;
        p.filterW = 1;
        p.filterSizeW = (1 >> 8) & 255;
        p.filterH = 1;
        p.filterSizeH = (1 >> 8) & 255;
        p.dilationFilterW = 1;
        p.dilationFilterH = 1;
        p.enTranspose = 0;
        p.fMatrixCtrl = 0;
        const uint32_t mAligned = CeilAlignU(mm.curML1, BLOCK_CUBE);
        if constexpr (sizeof(AT) == 2U) {
            // 16 bit：一次搬完 kStep（channelSize 取 N*16，kExtension 覆盖目的 width 的
            // 全部 k 分组），目的 L0A 的分形顺序与 Mmad 的 [k 分组][m 分组] 口径一致
            p.channelSize = static_cast<uint16_t>(kStep);
            p.kExtension = static_cast<uint16_t>(kStep);
        }
        LocalTensor<AT> l1Base = l1a_[(l1LoopIdx % kBufNum) * kASlotElems + mAligned * kL1Offset];
        LoadData<AT, LOAD3DV2_CONFIG>(l0a_[0], l1Base, p);
    }

    // which = 0 取 L1 的 hi 槽，1 取 lo 槽（仅 16 bit 快路使用 1）
    __aicore__ inline void LoadBToL0B(uint32_t kL1Offset, uint32_t kChunkPos, const MmParams& mm, uint32_t which,
        uint32_t kStep)
    {
        LoadData2DParams p;
        p.startIndex = 0;
        // 一个 repeat 覆盖 ceil(n,16) x C0 的 L0 fractal；kStep 需要 kStep/C0 个
        p.repeatTimes = static_cast<uint8_t>(CeilDivU(mm.curNL1, BLOCK_CUBE) * CeilDivU(kStep, kC0));
        p.srcStride = 1;
        p.dstGap = 0;
        const uint32_t chunkKPos = kChunkPos + kL1Offset;
        const uint32_t srcSlot = (l1bLoopIdx_ % kBufNum) * kBSlotPair + which;
        LoadData(l0b_[which * kL0BSplitElems],
            l1b_[srcSlot * A_L1_SIZE + CeilAlignU(mm.curNL1, BLOCK_CUBE) * chunkKPos], p);
    }

    // which = 0 用 L0B 的 hi 段，1 用 lo 段（仅 16 bit 快路使用 1）
    __aicore__ inline void MmadAB(bool isFirstL0, bool isLastL0, uint32_t which, uint32_t kStep)
    {
        if constexpr (sizeof(AT) == 4U) {
            // 投影必须是完整 FP32 精度：HF32 会把 L0A/L0B 的 FP32 操作数舍入到 10-bit 尾数，
            // 使 24 路 gate 产生 ~1e-3 的绝对误差；combOut 容差 (2^-10, 2^-16) 无法覆盖
            SetHF32Mode(AscendC::HF32Mode::DISABLE);
        }
        MmadParams p;
        p.m = CeilAlignU(curML1_, BLOCK_CUBE);
        p.n = static_cast<uint16_t>(kMmadN);
        p.k = static_cast<uint16_t>(kStep);
        p.cmatrixInitVal = isFirstL0;
        p.cmatrixSource = false;
        p.unitFlag = isLastL0 ? UNIT_FLAG_FINAL : UNIT_FLAG_NON_FINAL;
        const uint32_t l0bOff = (sizeof(AT) == 2U) ? (which * kL0BSplitElems) : 0U;
        Mmad(l0c_[L0C_A2_BUF_OFFSET], l0a_[0], l0b_[l0bOff], p);
        if constexpr (sizeof(AT) == 4U) {
            SetHF32Mode(AscendC::HF32Mode::DISABLE);
        }
    }

    // ---------------------------------------------------------------
    // 写回（只覆盖 curML1 行）
    // ---------------------------------------------------------------
    __aicore__ inline void Fixp(uint32_t mTile, const MmParams& mm)
    {
        // 投影：nz2nd，目标 wsMix[kBlk][mTile][0:24]
        SetFixpipeNz2ndFlag(1, 1, 1);
        DataCopyCO12DstParams projP;
        // 与 Mmad 写入 L0C 的 n 列数保持一致（16 bit 为 32，FP32 为 24）
        projP.nSize = static_cast<uint16_t>(kMmadN);
        projP.mSize = static_cast<uint16_t>(mm.curML1);
        projP.quantPre = QuantMode_t::NoQuant;
        projP.nz2ndEn = true;
        projP.srcStride = static_cast<uint16_t>(CeilAlignU(mm.curML1, BLOCK_CUBE));
        projP.dstStride = static_cast<uint16_t>(mm.nOutSize);
        projP.unitFlag = UNIT_FLAG_FINAL;
        DataCopy(mixGm_[static_cast<int64_t>(mTile) * MIX_HC_ALIGN], l0c_[L0C_A2_BUF_OFFSET], projP);

        SetFlag<HardEvent::FIX_M>(EV_FIX_M);
    }

    const MegaMhcTilingData* tiling_ = nullptr;
    uint32_t curML1_ = 0U;    // Mmad 使用的当前 M tile 行数
    uint32_t l1aParity_ = 0U; // FP32 兼容路径的 wsHq 双缓冲槽位号

    uint32_t l1aLoopIdx_ = 0U;
    uint32_t l1bLoopIdx_ = 0U;

    GlobalTensor<AT> fnHiGm_;
    GlobalTensor<AT> fnLoGm_;
    GlobalTensor<AT> aGm_;
    GlobalTensor<float> mixGm_;

    LocalTensor<AT> l1a_;
    LocalTensor<AT> l1b_;
    LocalTensor<AT> l0a_;
    LocalTensor<AT> l0b_;
    LocalTensor<float> l0c_;
};

} // namespace MegaMhc

#endif // __MEGA_MHC_HC_PRE_CUBE_H__
