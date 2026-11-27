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
 * \file mega_mhc.h
 * \brief mega_mhc 融合主流程编排（DESIGN.md §3.5.1 / §3.5.2 / P1 性能迭代）
 *
 * 单 TilingKey（partition = 0）。按 tiling->stageABf16 选择阶段 A/B 的实现：
 *   1（快路，k % 32 == 0）：
 *     - AIV 序言：SplitFn 把 hcFn(FP32) 拆成 BF16 hi/lo 两份写入 wsFn，随后一次全局 SyncAll；
 *     - 阶段 A（AIV，token-major 流式）：x/res 融合后直接写 BF16 h，并逐 K chunk 与 AIC 握手；
 *     - 阶段 B（AIC）：直接读 BF16 h 作 A 操作数、读 BF16 hi/lo 作 B 操作数，投影写 wsMix；
 *   0（兼容路径）：阶段 A 写 FP32 wsHq staging，Cube 读 wsHq + FP32 hcFn。
 * 两条路径共用阶段 C（AIV，按 token 行独立分核，流式写 y 与 postOut/combOut）。
 *
 * 逻辑块映射（F3）：AIC 的 GetBlockIdx() 即逻辑块号；AIV 侧 blk/2 为配对的 AIC 逻辑块号，
 * blk%2 为配对块内的物理子核号。所有分核参数均来自 TilingData（Host 依据平台查询求解）。
 */

#ifndef __MEGA_MHC_H__
#define __MEGA_MHC_H__

#include "mega_mhc_common.h"
#include "mega_mhc_tiling_data.h"
#include "mega_mhc_tiling_key.h"
#include "mega_mhc_hc_post.h"
#include "mega_mhc_hc_post_fast.h"
#include "mega_mhc_hc_pre_cube.h"
#include "mega_mhc_hc_pre_vector.h"

namespace MegaMhc {

template <typename T, uint32_t partition>
class MegaMhcKernel {
public:
    __aicore__ inline MegaMhcKernel() {}

    __aicore__ inline void Init(GM_ADDR xSrc, GM_ADDR residual, GM_ADDR post, GM_ADDR comb, GM_ADDR hcFn,
        GM_ADDR hcScale, GM_ADDR hcBase, GM_ADDR h, GM_ADDR y, GM_ADDR postOut, GM_ADDR combOut, GM_ADDR workspace,
        const MegaMhcTilingData* tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        hcFn_ = hcFn;
        if (tiling_->isEmpty != 0U) {
            return;
        }
        const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t uBlk = tiling_->cubeBlockDimM * tiling_->cubeBlockDimK;
        const bool bf16 = (tiling_->stageABf16 != 0U);

        // workspace 三段基址（各段自身已 512 B 对齐，见 DESIGN §3.9.3）；快路下 wsHq 区间复用为 wsFn
        const uint64_t wsHqBytes = tiling_->wsHq;
        const uint64_t wsMixBytes = tiling_->wsMix;
        const uint64_t mixStride = static_cast<uint64_t>(tiling_->bs) * MIX_HC_ALIGN;

        if ASCEND_IS_AIV {
            if (bf16) {
                postFast_.Init(xSrc, residual, post, comb, h, workspace, tiling_, pipe);
            } else {
                post_.Init(xSrc, residual, post, comb, h, workspace, tiling_, pipe);
            }
            vec_.Init(h, y, postOut, combOut, hcScale, hcBase, tiling_, pipe);
            vec_.SetWs(workspace + wsHqBytes);
        } else {
            if (blk < uBlk) {
                const uint32_t kBlk = blk % tiling_->cubeBlockDimK;
                const uint64_t mixOff = wsHqBytes + static_cast<uint64_t>(kBlk) * mixStride * sizeof(float);
                if (bf16) {
                    // 快路：B = wsFn 的 hi/lo，A = BF16 h（零 staging）
                    const uint64_t fnLoOff = static_cast<uint64_t>(tiling_->wsFn) / 2U;
                    cubeBf_.Init(workspace, workspace + fnLoOff, h, workspace + mixOff, tiling_, pipe);
                } else {
                    // 兼容路径：每个 AIC 逻辑块独占 wsHq 的双缓冲 slot
                    const uint64_t hqOff = static_cast<uint64_t>(blk) * 2U *
                        static_cast<uint64_t>(tiling_->mL1Size) *
                        static_cast<uint64_t>(tiling_->kStagingPitch) * static_cast<uint64_t>(sizeof(float));
                    cubeFp_.Init(hcFn, nullptr, workspace + hqOff, workspace + mixOff, tiling_, pipe);
                }
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (tiling_->isEmpty != 0U) {
            return;
        }
        if constexpr (partition == 0U) {
            const uint32_t blk = static_cast<uint32_t>(GetBlockIdx());
            const uint32_t kBlkNum = tiling_->cubeBlockDimK;
            const uint32_t uBlk = tiling_->cubeBlockDimM * kBlkNum;

            // F3 取号：AIC 自身即逻辑块号；AIV 需折半配对
            uint32_t cube = blk;
            uint32_t sub = 0U;
            if ASCEND_IS_AIV {
                cube = blk / 2U;
                sub = blk % 2U;
            }
            const uint32_t mBlk = cube / kBlkNum;
            const uint32_t kBlk = cube % kBlkNum;
            const uint32_t mBase = mBlk * tiling_->multCoreSplitMSize;
            const uint32_t kBase = kBlk * tiling_->splitKSize;
            const uint32_t mEnd = MinU(mBase + tiling_->multCoreSplitMSize, tiling_->bs);
            const uint32_t kEnd = MinU(kBase + tiling_->splitKSize, tiling_->k);

            // 生产-消费握手（正信用模型；两条路径粒度不同，必须与 AIV 生产者严格配平）：
            //   兼容路径（FP32 staging）：粒度 = (M tile, K chunk)
            //     AIC: 预置 2 个 9 号信用 -> 每 chunk Wait(8) -> 算完 Set(9)
            //     AIV: 每 chunk Wait(9) -> 写本 chunk 的 wsHq -> Set(8) -> 末尾各收尾等 2 次 9 号
            //   快路（零 staging）：粒度 = M tile
            //     AIC: 预置 2 个 9 号信用 -> 每 tile 首 chunk 前 Wait(8) -> 全部 chunk 算完 Set(9)
            //     AIV: 每 tile Wait(9) -> 写本 tile 的 BF16 h -> Set(8) -> 末尾各收尾等 2 次 9 号
            // 兼容粒度即迭代一实现（其 ST 全集 624/624 已验证）；快路粒度为 P1 新增。快路早期曾
            // 改为「先 Set(8) 后 Wait(9)」的 lock-step 变体，实测在 L0_005 上出现一次不可恢复的
            // 挂死（rtStreamSynchronize 空转 >5 min），故回到已验证模型。0 tile 逻辑块两侧都不参与。
            if ASCEND_IS_AIC {
                if (cube < uBlk) {
                    CrossCoreSetFlag<SYNC_MODE2_VAL, PIPE_FIX>(FLAG_AIC_TO_AIV);
                    CrossCoreSetFlag<SYNC_MODE2_VAL, PIPE_FIX>(FLAG_AIC_TO_AIV);
                }
            }

            // 零 staging 序言：hcFn 的 BF16 hi/lo 拆分。
            // ISSUE-012 方向 A：不再依赖 SyncAll<false> 的 AIC 侧等待（GE FFTS+ 启动下该等待
            // 未生效，AIC 会在 SplitFn 写入前完成 B 预取，投影恒 0）。改为：
            //   AIV SplitFn -> AIV-only 全局屏障（AIV 侧同步在 GE 下已验证有效）-> 配对 AIV
            //   用 8 号 CrossCore flag 通知 AIC -> AIC 在 B 预取前 Wait(8)。
            // 该 flag 与下方每 tile 的 8 号信用严格配平（每 tile 两个子核各 Set 一次）。
            if (tiling_->stageABf16 != 0U) {
                if ASCEND_IS_AIV {
                    if (blk < tiling_->aivProdBlocks) {
                        postFast_.SplitFn(hcFn_);
                    }
                    // 所有 AIV 都参与（含非生产者），保证屏障计数一致
                    SyncAll<true>();
                    if (blk < tiling_->aivProdBlocks) {
                        // PIPE_MTE3 触发：保证此前的 MTE3 写（wsFn）完成后才发布 flag
                        CrossCoreSetFlag<SYNC_MODE2_VAL, PIPE_MTE3>(FLAG_AIV_TO_AIC);
                    }
                }
                if ASCEND_IS_AIC {
                    if (cube < uBlk) {
                        // B 预取（cubeBf_.Process 内）之前先等 wsFn 就绪
                        CrossCoreWaitFlag(FLAG_AIV_TO_AIC);
                    }
                }
            }

            // P4-2 阶段 C 流式化（仅 prod-like 快路 shape，选择条件与 P4-1 的 mSplit 相同）：
            // 生产完 M 子 tile j 后立即对本核 tile j-2 的 token 行执行阶段 C，取消全局
            // SyncAll<false>()；8/9 号逐 tile 信用保证 tile j-2 的 h/平方和（本核 MTE3 写，
            // ProcessRows 入口补局部 MTE3->MTE2 同步）与 wsMix（配对 AIC 已 Set(9)）均可读。
            // mid/small 等 stageCStream=0 的形状走下方原路径，逐字节不变。
            if ((tiling_->stageABf16 != 0U) && (tiling_->stageCStream != 0U)) {
                if ASCEND_IS_AIV {
                    if (blk < tiling_->aivProdBlocks) {
                        StageCStreamProducer(sub, mBase, mEnd);
                    }
                }
                if ASCEND_IS_AIC {
                    if (cube < uBlk) {
                        cubeBf_.Process(mBase, mEnd, kBase, kEnd);
                        cubeBf_.End();
                    }
                }
                return;
            }

            if ASCEND_IS_AIV {
                if (blk < tiling_->aivProdBlocks) {
                    if (tiling_->stageABf16 != 0U) {
                        postFast_.Process(cube, sub, mBase, mEnd);
                    } else {
                        post_.Process(cube, sub, mBase, mEnd, kBase, kEnd);
                    }
                }
            }

            if ASCEND_IS_AIC {
                if (cube < uBlk) {
                    if (tiling_->stageABf16 != 0U) {
                        cubeBf_.Process(mBase, mEnd, kBase, kEnd);
                        cubeBf_.End();
                    } else {
                        cubeFp_.Process(mBase, mEnd, kBase, kEnd);
                        cubeFp_.End();
                    }
                }
            }

            // A/B 全部结束后唯一的全局 barrier
            SyncAll<false>();

            // 阶段 C：独立行分核；blk >= cBlockNum 不进入，与 SyncAll 汇合后安全退出
            if ASCEND_IS_AIV {
                if (blk < tiling_->cBlockNum) {
                    vec_.Process(blk);
                }
            }
        }
    }

private:
    // ---------------------------------------------------------------
    // P4-2 流式编排（仅 AIV 生产者调用）
    //
    // 同一 AIV 先生产后消费：每个 M 子 tile 仍走 Wait(9) -> 写 h/平方和 -> Set(8)；
    // 生产完 tile j 后，tile j 的 Wait(9) 已消耗 AIC 完成的第 j-2 个 tile 信用，
    // 故立即对 tile j-2 执行阶段 C（其 mix 与 h/平方和均就绪）。
    // 收尾信用顺序为 [AIC 预置 2 个, AIC(tile0), AIC(tile1), ...]：
    //   - 生产循环消耗 cnt 个信用后还剩 2 个（AIC 的最后两个 tile）；
    //   - 第 j 次收尾 Wait 对应 tile cnt-2+j（j = 0/1），仅 idx >= 0 时执行阶段 C。
    // cnt=1（bs=745 类形状的最后一块）与 cnt=0（空 M 范围）都依赖该偏移规则。
    // ---------------------------------------------------------------
    __aicore__ inline void StageCStreamProducer(uint32_t sub, uint32_t mBase, uint32_t mEnd)
    {
        const uint32_t mL1Size = tiling_->mL1Size;
        uint32_t tileCnt = 0U;
        for (uint32_t mTile = mBase; mTile < mEnd; mTile += mL1Size) {
            ++tileCnt;
        }
        uint32_t produced = 0U;
        for (uint32_t mTile = mBase; mTile < mEnd; mTile += mL1Size) {
            postFast_.ProcessTile(mTile, MinU(mL1Size, mEnd - mTile), sub);
            ++produced;
            if (produced > 2U) {
                RunStageCStreamTile(produced - 3U, sub, mBase, mEnd);
            }
        }
        // P7：单 tile 流式（small-like）时，阶段 C 的 sq 搬运与 rstd 只依赖本核阶段 A 的输出，
        // 提前到 AIC 9 号信用等待之前完成，用 AIC（B 预取 + Cube）的等待时间覆盖这段计算。
        if ((tileCnt == 1U) && (mBase < mEnd)) {
            const uint32_t realMSize = MinU(mL1Size, mEnd - mBase);
            const uint32_t rowLo = MegaMhcHcPostFast<T>::SubRowLo(realMSize, sub);
            const uint32_t rows = MegaMhcHcPostFast<T>::SubRows(realMSize, sub);
            vec_.ProcessRowsPreAic(mBase + rowLo, rows);
        }
        // 回收 Init 预置的 event 信用，随后阶段 C 才复用同一 event ID 空间
        postFast_.FinishCredits();
        const int32_t creditBase = static_cast<int32_t>(tileCnt) - 2;
        for (int32_t j = 0; j < 2; ++j) {
            CrossCoreWaitFlag(FLAG_AIC_TO_AIV);
            const int32_t idx = creditBase + j;
            if ((idx >= 0) && (idx < static_cast<int32_t>(tileCnt))) {
                RunStageCStreamTile(static_cast<uint32_t>(idx), sub, mBase, mEnd);
            }
        }
    }

    // 对一个已由配对 AIC 消费完的 M 子 tile 执行本 AIV 子核负责的半行阶段 C。
    __aicore__ inline void RunStageCStreamTile(uint32_t idx, uint32_t sub, uint32_t mBase, uint32_t mEnd)
    {
        const uint32_t mL1Size = tiling_->mL1Size;
        const uint32_t mTile = mBase + idx * mL1Size;
        if (mTile >= mEnd) {
            return;
        }
        const uint32_t realMSize = MinU(mL1Size, mEnd - mTile);
        const uint32_t rowLo = MegaMhcHcPostFast<T>::SubRowLo(realMSize, sub);
        const uint32_t rows = MegaMhcHcPostFast<T>::SubRows(realMSize, sub);
        vec_.ProcessRows(mTile + rowLo, rows);
    }

    const MegaMhcTilingData* tiling_ = nullptr;
    GM_ADDR hcFn_ = nullptr; // SplitFn 序言需要
    MegaMhcHcPost<T> post_;
    MegaMhcHcPostFast<T> postFast_;
    MegaMhcHcPreCube<float> cubeFp_;
    MegaMhcHcPreCube<T> cubeBf_;
    MegaMhcHcPreVector<T> vec_;
};

} // namespace MegaMhc

#endif // __MEGA_MHC_H__
