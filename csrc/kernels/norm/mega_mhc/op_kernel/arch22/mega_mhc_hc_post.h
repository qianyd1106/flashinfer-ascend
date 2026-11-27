/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MEGACHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_mhc_hc_post.h
 * \brief mega_mhc 阶段 A：hc_post（AIV 生产，DESIGN.md §3.5.3）
 *
 * 对每个 (M tile, K chunk) 迭代，配对的 2 个 AIV 子核各生产自己那一半行：
 *   h[t][i][dd] = post[t][i] * x[t][dd] + sum_j comb[t][j][i] * residual[t][j][dd]
 * 量化点：h 以 CAST_RINT（RNE）量化到 BF16 写出 GM，并把「BF16 回扩后的 FP32」
 * 写入 wsHq 的 staging 行（[0, realK) 有效值 + [realK, kStagingPitch) 补 0）。
 *
 * UB 预算（元素/字节口径见文件末尾注释，Host 侧由 MegaMhcTiling::StageABytes 复算）：
 *   40 * dSegMaxAl + 4960 字节，dSegMaxAl = max(RoundUp(dSegMax, 16), 16)
 */

#ifndef __MEGA_MHC_HC_POST_H__
#define __MEGA_MHC_HC_POST_H__

#include "mega_mhc_common.h"
#include "mega_mhc_tiling_data.h"


namespace MegaMhc {

template <typename T>
class MegaMhcHcPost {
public:
    __aicore__ inline MegaMhcHcPost() {}

    __aicore__ inline void Init(GM_ADDR xSrc, GM_ADDR residual, GM_ADDR post, GM_ADDR comb, GM_ADDR h,
        GM_ADDR wsHq, const MegaMhcTilingData* tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xSrc));
        resGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residual));
        postGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(post));
        combGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(comb));
        hGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(h));
        hqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsHq));

        dSegMaxAl_ = RoundUp16(tiling->dSegMax);
        if (dSegMaxAl_ < 16U) {
            dSegMaxAl_ = 16U;
        }

        pipe->InitBuffer(xBfBuf_, dSegMaxAl_ * sizeof(T));
        pipe->InitBuffer(resBfBuf_, HC_MULT * dSegMaxAl_ * sizeof(T));
        pipe->InitBuffer(postRowBuf_, HC_MULT_ALIGN * sizeof(float));
        pipe->InitBuffer(combRowBuf_, HC_MULT * HC_MULT * sizeof(float));
        pipe->InitBuffer(xCastBuf_, dSegMaxAl_ * sizeof(float));
        pipe->InitBuffer(resCastBuf_, HC_MULT * dSegMaxAl_ * sizeof(float));
        pipe->InitBuffer(prodBuf_, dSegMaxAl_ * sizeof(float));
        pipe->InitBuffer(prodBfBuf_, dSegMaxAl_ * sizeof(T));
        pipe->InitBuffer(tmpBuf_, dSegMaxAl_ * sizeof(float));
        pipe->InitBuffer(postBrcbBuf_, HC_MULT_ALIGN * FLOAT_C0_SIZE * sizeof(float));
        pipe->InitBuffer(combBrcbBuf_, HC_MULT * HC_MULT * FLOAT_C0_SIZE * sizeof(float));
        pipe->InitBuffer(zeroBufBuf_, kZeroBufFloats * sizeof(float));

        xBf_ = xBfBuf_.Get<T>();
        resBf_ = resBfBuf_.Get<T>();
        postRow_ = postRowBuf_.Get<float>();
        combRow_ = combRowBuf_.Get<float>();
        xCast_ = xCastBuf_.Get<float>();
        resCast_ = resCastBuf_.Get<float>();
        prod_ = prodBuf_.Get<float>();
        prodBf_ = prodBfBuf_.Get<T>();
        tmp_ = tmpBuf_.Get<float>();
        postBrcb_ = postBrcbBuf_.Get<float>();
        combBrcb_ = combBrcbBuf_.Get<float>();
        zeroBuf_ = zeroBufBuf_.Get<float>();

        // 一次性常量：zero 缓冲（chunk 尾部补 0 的源）、postRow 的无效尾块、广播块预置
        Duplicate(zeroBuf_, 0.0F, static_cast<int32_t>(kZeroBufFloats));
        Duplicate(postRow_, 0.0F, static_cast<int32_t>(HC_MULT_ALIGN));
        // RED-5：xCast_/resCast_ 的尾段会被按 8 对齐批量读取，先清零
        Duplicate(xCast_, 0.0F, static_cast<int32_t>(dSegMaxAl_));
        Duplicate(resCast_, 0.0F, static_cast<int32_t>(HC_MULT * dSegMaxAl_));
        PipeBarrier<PIPE_V>();
        MegaSyncNow<HardEvent::V_MTE3>(EV_ZERO_TO_MTE3);
        MegaSyncNow<HardEvent::V_MTE2>(EV_ZERO_TO_MTE2);
    }

    // cube: 配对 AIC 逻辑块号；sub: 配对块内子核号；区间 [mBase, mEnd) x [kBase, kEnd)
    __aicore__ inline void Process(uint32_t cube, uint32_t sub, uint32_t mBase, uint32_t mEnd, uint32_t kBase,
        uint32_t kEnd)
    {
        const uint32_t mL1Size = tiling_->mL1Size;
        const uint32_t kChunkSize = tiling_->kChunkSize;
        uint32_t parity = 0U;

        for (uint32_t mTile = mBase; mTile < mEnd; mTile += mL1Size) {
            const uint32_t realMSize = MinU(mL1Size, mEnd - mTile);
            const uint32_t myRowLo = (sub == 0U) ? 0U : ((realMSize + 1U) >> 1U);
            const uint32_t myRows = (sub == 0U) ? ((realMSize + 1U) >> 1U) : (realMSize - ((realMSize + 1U) >> 1U));
            for (uint32_t kChunk = kBase; kChunk < kEnd; kChunk += kChunkSize) {
                const uint32_t realK = MinU(kChunkSize, kEnd - kChunk);
                // 9 号 flag：等待配对的 AIC 消费完上一拍（初始 2 个信用由 AIC 预置）
                CrossCoreWaitFlag(FLAG_AIC_TO_AIV);
                ProduceChunk(cube, mTile, myRowLo, myRows, kChunk, realK, parity);
                // 8 号 flag：本 (M tile, K chunk) 的全部 staging 行写完后只发一次
                CrossCoreSetFlag<SYNC_MODE2_VAL, PIPE_MTE3>(FLAG_AIV_TO_AIC);
                parity ^= 1U;
            }
        }
        // 末尾回收 AIC 预置的 2 个 9 号 flag
        CrossCoreWaitFlag(FLAG_AIC_TO_AIV);
        CrossCoreWaitFlag(FLAG_AIC_TO_AIV);
    }

private:
    __aicore__ inline void ProduceChunk(uint32_t cube, uint32_t mTile, uint32_t myRowLo, uint32_t myRows,
        uint32_t kChunk, uint32_t realK, uint32_t parity)
    {
        const uint32_t d = tiling_->d;
        const uint32_t kStagingPitch = tiling_->kStagingPitch;
        const int64_t slotBase = static_cast<int64_t>(cube * 2U + parity) * static_cast<int64_t>(tiling_->mL1Size) *
            static_cast<int64_t>(kStagingPitch);
        const uint32_t kEndPos = kChunk + realK;

        for (uint32_t r = 0U; r < myRows; ++r) {
            const uint32_t t = mTile + myRowLo + r;
            const int64_t hqRowBase = slotBase + static_cast<int64_t>(myRowLo + r) * static_cast<int64_t>(kStagingPitch);
            const int64_t hRowBase = static_cast<int64_t>(t) * HC_MULT * static_cast<int64_t>(d);
            const int64_t xRowBase = static_cast<int64_t>(t) * static_cast<int64_t>(d);
            const int64_t resRowBase = static_cast<int64_t>(t) * HC_MULT * static_cast<int64_t>(d);

            // ---- 逐行搬入 post[t][0:4] 与 comb[t][0:4][0:4]（各 1 次单块搬入）----
            DataCopyPad(postRow_, postGm_[static_cast<int64_t>(t) * HC_MULT],
                DataCopyExtParams{1U, HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            DataCopyPad(combRow_, combGm_[static_cast<int64_t>(t) * HC_MULT * HC_MULT],
                DataCopyExtParams{1U, HC_MULT * HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_TO_V);

            // Brcb：post 展开为 8 个广播块（块 i = post[i] 重复 8 次）；
            //       comb 展开为 16 个广播块（块 j*4+i = comb[j][i] 重复 8 次）
            Brcb(postBrcb_, postRow_, 1U, BrcbRepeatParams{1U, 1U});
            Brcb(combBrcb_, combRow_, 2U, BrcbRepeatParams{1U, 8U});
            PipeBarrier<PIPE_V>();

            // ---- k 段分解：k = i * d + dd，逐段推进到 kEndPos ----
            uint32_t kLo = kChunk;
            while (kLo < kEndPos) {
                const uint32_t i = kLo / d;
                const uint32_t dLo = kLo - i * d;
                const uint32_t dLen = MinU(d - dLo, kEndPos - kLo);
                const uint32_t segOff = kLo - kChunk;
                const uint32_t resPitch = RoundUp16(dLen);

                // 搬入 x[t][dLo:dHi]（dLen 个 BF16）
                DataCopyPad(xBf_, xGm_[xRowBase + static_cast<int64_t>(dLo)],
                    DataCopyExtParams{1U, dLen * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0.0F)});
                // 搬入 residual[t][0:4][dLo:dHi]
                const uint32_t resRowBytes = dLen * static_cast<uint32_t>(sizeof(T));
                if ((d * sizeof(T)) % BLOCK_BYTES == 0U && resRowBytes >= BLOCK_BYTES) {
                    DataCopyPad(resBf_, resGm_[resRowBase + static_cast<int64_t>(dLo)],
                        DataCopyExtParams{static_cast<uint16_t>(HC_MULT), resRowBytes,
                            (d - dLen) * static_cast<uint32_t>(sizeof(T)), 0U, 0U},
                        DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0.0F)});
                } else {
                    for (uint32_t j = 0U; j < HC_MULT; ++j) {
                        DataCopyPad(resBf_[j * resPitch],
                            resGm_[resRowBase + static_cast<int64_t>(j * d + dLo)],
                            DataCopyExtParams{1U, resRowBytes, 0U, 0U, 0U},
                            DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0.0F)});
                    }
                }
                MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_TO_V);

                // 升精度
                Cast(xCast_, xBf_, RoundMode::CAST_NONE, static_cast<int32_t>(dLen));
                Cast(resCast_, resBf_, RoundMode::CAST_NONE, static_cast<int32_t>(HC_MULT * resPitch));
                PipeBarrier<PIPE_V>();

                // 混合项：prod = post[i] * x + sum_j comb[j][i] * res_j
                const uint32_t repTimes = CeilDivU(dLen, FLOAT_C0_SIZE);
                Mul(prod_, xCast_, postBrcb_[i * FLOAT_C0_SIZE], static_cast<uint64_t>(FLOAT_C0_SIZE), repTimes,
                    BinaryRepeatParams{1U, 1U, 0U, 1U, 1U, 0U});
                for (uint32_t j = 0U; j < HC_MULT; ++j) {
                    Mul(tmp_, resCast_[j * resPitch], combBrcb_[(j * HC_MULT + i) * FLOAT_C0_SIZE],
                        static_cast<uint64_t>(FLOAT_C0_SIZE), repTimes,
                        BinaryRepeatParams{1U, 1U, 0U, 1U, 1U, 0U});
                    PipeBarrier<PIPE_V>();
                    Add(prod_, prod_, tmp_, static_cast<uint64_t>(FLOAT_C0_SIZE), repTimes,
                        BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 1U});
                    PipeBarrier<PIPE_V>();
                }

                // 量化点：CAST_RINT（RNE）-> h(BF16) -> 回扩 FP32 写入 staging
                Cast(prodBf_, prod_, RoundMode::CAST_RINT, static_cast<int32_t>(dLen));
                Cast(prod_, prodBf_, RoundMode::CAST_NONE, static_cast<int32_t>(dLen));
                PipeBarrier<PIPE_V>();
                MegaSyncNow<HardEvent::V_MTE2>(EV_V_TO_MTE2);
                MegaSyncNow<HardEvent::V_MTE3>(EV_V_TO_MTE3);

                // 写 h[t][i][dLo:dHi]（单块）
                DataCopyPad(hGm_[hRowBase + static_cast<int64_t>(i) * d + static_cast<int64_t>(dLo)], prodBf_,
                    DataCopyExtParams{1U, dLen * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U});
                // 写 wsHq staging 的 chunk 内偏移 segOff
                DataCopyPad(hqGm_[hqRowBase + static_cast<int64_t>(segOff)], prod_,
                    DataCopyExtParams{1U, dLen * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
                MegaSyncNow<HardEvent::MTE3_V>(EV_MTE3_TO_V);

                kLo += dLen;
            }

            // chunk 尾部补 0：保证 staging 的 [realK, kStagingPitch) 为 0（Cube 侧按对齐长度装载）
            if (realK < kStagingPitch) {
                DataCopyPad(hqGm_[hqRowBase + static_cast<int64_t>(realK)], zeroBuf_,
                    DataCopyExtParams{1U, (kStagingPitch - realK) * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
            }
        }
    }

    static constexpr uint32_t kZeroBufFloats = 1024U; // = kChunkSize 上界

    static constexpr int32_t EV_MTE2_TO_V = 0;
    static constexpr int32_t EV_V_TO_MTE2 = 1;
    static constexpr int32_t EV_V_TO_MTE3 = 2;
    static constexpr int32_t EV_MTE3_TO_V = 3;
    static constexpr int32_t EV_ZERO_TO_MTE3 = 4;
    static constexpr int32_t EV_ZERO_TO_MTE2 = 5;

    const MegaMhcTilingData* tiling_ = nullptr;
    uint32_t dSegMaxAl_ = 16U;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> resGm_;
    GlobalTensor<T> hGm_;
    GlobalTensor<float> postGm_;
    GlobalTensor<float> combGm_;
    GlobalTensor<float> hqGm_;

    TBuf<TPosition::VECCALC> xBfBuf_;
    TBuf<TPosition::VECCALC> resBfBuf_;
    TBuf<TPosition::VECCALC> postRowBuf_;
    TBuf<TPosition::VECCALC> combRowBuf_;
    TBuf<TPosition::VECCALC> xCastBuf_;
    TBuf<TPosition::VECCALC> resCastBuf_;
    TBuf<TPosition::VECCALC> prodBuf_;
    TBuf<TPosition::VECCALC> prodBfBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> postBrcbBuf_;
    TBuf<TPosition::VECCALC> combBrcbBuf_;
    TBuf<TPosition::VECCALC> zeroBufBuf_;

    LocalTensor<T> xBf_;
    LocalTensor<T> resBf_;
    LocalTensor<float> postRow_;
    LocalTensor<float> combRow_;
    LocalTensor<float> xCast_;
    LocalTensor<float> resCast_;
    LocalTensor<float> prod_;
    LocalTensor<T> prodBf_;
    LocalTensor<float> tmp_;
    LocalTensor<float> postBrcb_;
    LocalTensor<float> combBrcb_;
    LocalTensor<float> zeroBuf_;
};

} // namespace MegaMhc

#endif // __MEGA_MHC_HC_POST_H__
