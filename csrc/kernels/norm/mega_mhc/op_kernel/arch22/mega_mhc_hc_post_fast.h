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
 * \file mega_mhc_hc_post_fast.h
 * \brief mega_mhc 阶段 A 快路：hc_post 零 staging（AIV 生产，DESIGN.md §3.5.3 / P0 性能迭代）
 *
 * 与兼容路径（mega_mhc_hc_post.h，写 FP32 wsHq staging）的区别：
 *   1) 零 staging：只把 CAST_RINT 量化后的 BF16 h 写回 GM，Cube 直接读 h 作为 A 操作数；
 *   2) token 主序 + 4 路同算：每个 token 只搬一次 x、一次 residual（4 行）与一次 post/comb，
 *      d 分块内一次算出 i = 0..3 四行，x 的读放大从 4 次降到 1 次；
 *   3) hcFn 的 BF16 hi/lo 拆分（SplitFn）在本核 Init 后一次完成，供 Cube 以两次 BF16 Mmad
 *      等价 FP32 精度；
 *   4) 8/9 号 flag 的粒度为「每个 M tile」：Cube 一次消费整个 M tile（所有行、所有 K），
 *      故本核必须把本 tile 的全部行全部写完才发一次 8 号 flag，避免 Cube 读到未写完的行。
 *      P0 曾把行区间切成约 3 个 M tile，因对 prod A/B 相无收益（0.5189 vs 0.5156 ms）且
 *      mid 变差（0.1335 -> 0.1507 ms）而回滚；P4-1 依据穿刺 stagec_stream_20261121 的
 *      A/B-only 数据（0.401570 -> 0.377760 ms，−5.9%，逐位一致）由 **host tiling** 重新
 *      启用“一分为二”：仅当每核 token 数在 [32, 256] 且 2*aicNum == aivNum 时
 *      mL1Size = ceil(rows/2)，生产 harness 中仅 prod 命中，mid/small 仍为单 tile。
 *      本类按 tiling 的 mL1Size 循环，信用模型（每 tile 一次 Wait(9)/Set(8)）不变；
 *   5) P1 起本核顺带把**每 token 的 4 行平方和**（对 CAST_RINT 后的 BF16 h 取平方、64 路归约）
 *      写入 wsSquareSum[t*16]，阶段 C 不再二次读 h。累加顺序（64 元素块递增、d 分块递增）
 *      与阶段 C 原 SquareSumPass 完全一致，且 BF16 值的平方在 FP32 中可精确表示，
 *      故平方和（rstd）与改动前逐位一致。
 *      P0 起 comb 累加改为 MulAddDst（单次舍入），h 因此与兼容路径最多差 1 个 BF16 ulp，
 *      y 随之有 <= 1 ulp 级差异（仍在 spec 容差内；ST 全量 + float64 golden 复验）。
 *
 * 流水结构（P0）：输入双缓冲（槽 = d 分块序号 & 1）与输出双缓冲（槽 = 全局 chunk 序号 & 1）
 * 各用 2 组独立 event（每个 ID 严格 1:1 Set/Wait，禁止在同一 ID 上预置多信用）：
 *   输入：  (MTE2_V,5)/(V_MTE2,7) 槽 0， (MTE2_V,6)/(V_MTE2,2) 槽 1
 *   输出：  (V_MTE3,1)/(MTE3_V,3) 槽 0，  (V_MTE3,0)/(MTE3_V,4) 槽 1
 * 释放方向（V_MTE2 / MTE3_V）各预置 1 个信用（首轮不阻塞），末尾各回收 1 个；
 * 数据就绪方向（MTE2_V / V_MTE3）不预置，逐次 1:1 配对，末尾自然为 0。
 * 门控（post/comb）搬入并入「每个 token 首个 d 分块」的 MTE2 批次：既省 2 个 event ID，
 * 又让门控装载与上一 chunk 的向量计算重叠；其 WAR 保护由该槽的 V_MTE2 信用链给出
 * （门控搬运排在该槽的 V_MTE2 等待之后，而该信用 Set 于上一消费者的 V 计算完成点，
 * 晚于上一 token 对门控缓冲的 Brcb 读取）。
 *
 * UB 预算（字节）：66*dA + 1728，dA = dSegMax（64 对齐，64 <= dA <= 1024），
 * 与 op_host 的 STAGE_A_FAST_* 逐项一致。
 */

#ifndef __MEGA_MHC_HC_POST_FAST_H__
#define __MEGA_MHC_HC_POST_FAST_H__

#include "mega_mhc_common.h"
#include "mega_mhc_tiling_data.h"

namespace MegaMhc {

template <typename T>
class MegaMhcHcPostFast {
public:
    __aicore__ inline MegaMhcHcPostFast() {}

    __aicore__ inline void Init(GM_ADDR xSrc, GM_ADDR residual, GM_ADDR post, GM_ADDR comb, GM_ADDR h, GM_ADDR wsFn,
        const MegaMhcTilingData* tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(xSrc));
        resGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(residual));
        postGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(post));
        combGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(comb));
        hGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(h));
        fnHiGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsFn));
        fnLoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(wsFn) + static_cast<int64_t>(MIX_HC) *
            static_cast<int64_t>(tiling->k));
        // wsSquareSum 段（阶段 A 写每 token 的 4 行平方和，阶段 C 读）：workspace + wsHq + wsMix
        sqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsFn) +
            (tiling->wsHq + tiling->wsMix) / static_cast<uint64_t>(sizeof(float)));

        dA_ = tiling->dSegMax;
        if (dA_ < kDAlign || (dA_ % kDAlign) != 0U) {
            dA_ = kDAlign;
        }
        if (dA_ > kDMax) {
            dA_ = kDMax;
        }

        pipe->InitBuffer(inX0Buf_, dA_ * static_cast<uint32_t>(sizeof(T)));
        pipe->InitBuffer(inX1Buf_, dA_ * static_cast<uint32_t>(sizeof(T)));
        pipe->InitBuffer(inR0Buf_, HC_MULT * dA_ * static_cast<uint32_t>(sizeof(T)));
        pipe->InitBuffer(inR1Buf_, HC_MULT * dA_ * static_cast<uint32_t>(sizeof(T)));
        pipe->InitBuffer(xCastBuf_, dA_ * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(resCastBuf_, dA_ * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(outAccBuf_, HC_MULT * dA_ * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(outBfBuf_, 2U * HC_MULT * dA_ * static_cast<uint32_t>(sizeof(T)));
        pipe->InitBuffer(postRowBuf_, HC_MULT_ALIGN * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(combRowBuf_, HC_MULT * HC_MULT * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(postBrcbBuf_, HC_MULT_ALIGN * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(combBrcbBuf_, HC_MULT * HC_MULT * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(accSqBuf_, 64U * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(sqScalBuf_, kSqGroupRows * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(compatBuf_, dA_ * static_cast<uint32_t>(sizeof(T)));

        inX0_ = inX0Buf_.Get<T>();
        inX1_ = inX1Buf_.Get<T>();
        inR0_ = inR0Buf_.Get<T>();
        inR1_ = inR1Buf_.Get<T>();
        xCast_ = xCastBuf_.Get<float>();
        resCast_ = resCastBuf_.Get<float>();
        outAcc_ = outAccBuf_.Get<float>();
        outBf_ = outBfBuf_.Get<T>();
        postRow_ = postRowBuf_.Get<float>();
        combRow_ = combRowBuf_.Get<float>();
        postBrcb_ = postBrcbBuf_.Get<float>();
        combBrcb_ = combBrcbBuf_.Get<float>();
        accSq_ = accSqBuf_.Get<float>();
        sqScal_ = sqScalBuf_.Get<float>();
        compatHi_ = compatBuf_.Get<T>();
        // P3 宽平方和累加器：resCast_（dA_ floats）承接 4 行平方，共 dA_/64 个 64 路分组。
        // 为实现这一点，comb 累加的逐 j FP32 残差改由 xCast_ 承载（其 x 值在 4 条初始
        // Mul 之后已消费），resCast_ 全程只作平方和累加器（跨 chunk 保持）。
        sqBanks_ = dA_ / 64U;

        // postRow_ 只有前 HC_MULT 个 float 被逐 token 覆盖，Brcb 一次读满 8 个 float，
        // 故先把高 4 个归零（Brcb 结果里这些通道不使用，仅为确定性）。
        Duplicate(postRow_, 0.0F, static_cast<int32_t>(HC_MULT_ALIGN));
        // RED-5：xCast_/resCast_ 的尾段会被 MulAddDst 按 64 对齐批量读取，先清零
        Duplicate(xCast_, 0.0F, static_cast<int32_t>(dA_));
        Duplicate(resCast_, 0.0F, static_cast<int32_t>(dA_));
        PipeBarrier<PIPE_V>();
        // 释放方向的初始信用（SetFlag 在 V 流水上，故天然排在 Duplicate 之后）
        SetFlag<HardEvent::V_MTE2>(EV_IN_V_TO_MTE2_0);
        SetFlag<HardEvent::V_MTE2>(EV_IN_V_TO_MTE2_1);
        SetFlag<HardEvent::MTE3_V>(EV_OUT_MTE3_TO_V_0);
        SetFlag<HardEvent::MTE3_V>(EV_OUT_MTE3_TO_V_1);
    }

    // ---------------------------------------------------------------
    // hcFn 的 BF16 hi/lo 拆分（等价 FP32 乘积：hi + lo，hi = RNE(fn)，lo = RNE(fn - hi)）
    // 由全部生产 AIV 均分：每个 AIV 负责一段连续的 ceil(24*K/aivNum) 元素（256 B 对齐），
    // 段内按 dA_ 分块；调用后须有一次全局 SyncAll 才能进入阶段 B。
    //
    // 同步（P0 起不再使用 PipeBarrier<PIPE_ALL>）：段内成对搬运，每对用 4 组 event 串行化
    //   MTE2 搬入 -> V 计算 -> MTE3 搬出 -> 下一对 V 覆盖。event ID 取 Process 与阶段 C
    //   都未使用的编号（MTE2_V=4 / V_MTE2=6 / V_MTE3=6 / MTE3_V=6），因此不会与 Init 预置的
    //   信用链共享计数（旧实现复用 Process 的 ID 时曾因预置信用导致等待立即返回、搬运读到
    //   被覆盖的 UB）。释放方向（V_MTE2 / MTE3_V）各预置 1 个信用，函数末尾各回收 1 个；
    //   数据就绪方向（MTE2_V / V_MTE3）逐次 1:1 配对，末尾自然为 0。
    //   P7：每对处理 2*dA_ 元素（两次源 DMA 一次等齐、hi/lo 各合成一次连续搬运），
    //   事件数约为逐块处理的一半；计算逐元素不变，故 hi/lo 结果与旧实现逐位一致。
    // ---------------------------------------------------------------
    __aicore__ inline void SplitFn(GM_ADDR hcFn)
    {
        GlobalTensor<float> fnGm;
        fnGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hcFn));
        const uint32_t total = MIX_HC * tiling_->k;
        const uint32_t aivNum = (tiling_->aivProdBlocks == 0U) ? 1U : tiling_->aivProdBlocks;
        const uint32_t myIdx = static_cast<uint32_t>(GetBlockIdx());
        // 每核一段连续区间；整除时正好铺满，否则最后一核取尾段
        const uint32_t segLen = CeilAlignU(CeilDivU(total, aivNum), 64U);
        const uint32_t myOff = myIdx * segLen;
        if (myOff >= total) {
            return;
        }
        const uint32_t len = MinU(segLen, total - myOff);
        const uint32_t steps = CeilDivU(len, dA_);
        // 固定步数的计数循环（不使用 while：带跨流水同步的 while 循环在该编译器上
        // 实测会被错误收缩，导致部分分块既不计算也不落盘）
        SetFlag<HardEvent::V_MTE2>(EV_SPLIT_V_TO_MTE2); // xCast_/resCast_ 初始可用
        SetFlag<HardEvent::MTE3_V>(EV_SPLIT_MTE3_TO_V); // hi/lo 输出缓冲初始可用
        // P7：两两成对处理（每次 2*dA_ 元素）——两次源 DMA 一次等齐、两次输出合成
        // 连续的一次 hi + 一次 lo 搬运，把每对的事件数由 ~14 降到 7。
        // 源：xCast_（第 1 步）、resCast_（第 2 步，阶段 A 的首个 chunk 会重新清零）；
        // 中间：outAcc_（hi 的 FP32 回读，阶段 A 计算前会重写）；
        // 输出：outBf_ 前 2*dA_ 为 hi（两步连续），随后 2*dA_ 为 lo（两步连续）。
        // 尾块只有 1 步时 cnt1=0，等价于单步路径；GM 侧两段仍连续（第 2 步起点 = 第 1 步 + dA_）。
        const uint32_t pairs = CeilDivU(steps, 2U);
        for (uint32_t p = 0U; p < pairs; ++p) {
            const uint32_t pos0 = 2U * p * dA_;
            if (pos0 >= len) {
                break;
            }
            const uint32_t cnt0 = MinU(dA_, len - pos0);
            const uint32_t pos1 = pos0 + dA_;
            const uint32_t cnt1 = (pos1 < len) ? MinU(dA_, len - pos1) : 0U;
            const int64_t g0 = static_cast<int64_t>(myOff + pos0);
            WaitFlag<HardEvent::V_MTE2>(EV_SPLIT_V_TO_MTE2);
            DataCopyPad(xCast_, fnGm[g0],
                DataCopyExtParams{1U, cnt0 * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            if (cnt1 > 0U) {
                DataCopyPad(resCast_, fnGm[g0 + static_cast<int64_t>(dA_)],
                    DataCopyExtParams{1U, cnt1 * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            }
            SetFlag<HardEvent::MTE2_V>(EV_SPLIT_MTE2_TO_V);
            WaitFlag<HardEvent::MTE2_V>(EV_SPLIT_MTE2_TO_V);
            WaitFlag<HardEvent::MTE3_V>(EV_SPLIT_MTE3_TO_V);
            // 第 1 步：hi = RINT(src)，lo = RINT(src - hi)
            Cast(outBf_, xCast_, RoundMode::CAST_RINT, static_cast<int32_t>(cnt0));
            Cast(outAcc_, outBf_, RoundMode::CAST_NONE, static_cast<int32_t>(cnt0));
            Sub(outAcc_, xCast_, outAcc_, static_cast<int32_t>(cnt0));
            Cast(outBf_[static_cast<int64_t>(2U) * dA_], outAcc_, RoundMode::CAST_RINT,
                static_cast<int32_t>(cnt0));
            if (cnt1 > 0U) {
                // 第 2 步：hi 放在 [dA_, dA_+cnt1)，lo 放在 [3*dA_, 3*dA_+cnt1)
                Cast(outBf_[static_cast<int64_t>(dA_)], resCast_, RoundMode::CAST_RINT,
                    static_cast<int32_t>(cnt1));
                Cast(outAcc_, outBf_[static_cast<int64_t>(dA_)], RoundMode::CAST_NONE,
                    static_cast<int32_t>(cnt1));
                Sub(outAcc_, resCast_, outAcc_, static_cast<int32_t>(cnt1));
                Cast(outBf_[static_cast<int64_t>(3U) * dA_], outAcc_, RoundMode::CAST_RINT,
                    static_cast<int32_t>(cnt1));
            }
            const uint32_t outCnt = cnt0 + cnt1;
            SetFlag<HardEvent::V_MTE2>(EV_SPLIT_V_TO_MTE2);
            SetFlag<HardEvent::V_MTE3>(EV_SPLIT_V_TO_MTE3);
            WaitFlag<HardEvent::V_MTE3>(EV_SPLIT_V_TO_MTE3);
            DataCopyPad(fnHiGm_[g0], outBf_,
                DataCopyExtParams{1U, outCnt * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U});
            DataCopyPad(fnLoGm_[g0], outBf_[static_cast<int64_t>(2U) * dA_],
                DataCopyExtParams{1U, outCnt * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U});
            // 释放 hi/lo 缓冲供下一对覆盖（下一对开头 Wait 该信用）
            SetFlag<HardEvent::MTE3_V>(EV_SPLIT_MTE3_TO_V);
        }
        // 收尾：等最后一次搬出完成并回收预置信用（随后是全局 SyncAll，无需再全流水排空）
        WaitFlag<HardEvent::MTE3_V>(EV_SPLIT_MTE3_TO_V);
        WaitFlag<HardEvent::V_MTE2>(EV_SPLIT_V_TO_MTE2);
    }

    // cube: 配对 AIC 逻辑块号；sub: 配对块内子核号；行区间 [mBase, mEnd)
    // 非流式编排：逐个 M 子 tile 生产，随后回收 2 个 9 号信用并清理 Init 预置信用。
    // P4-2 流式编排（mega_mhc.h）改用 ProcessTile + FinishCredits 自行交错阶段 C；
    // 本函数的调用序列与 P4-1 完全一致，保证非流式形状逐字节不变。
    __aicore__ inline void Process(uint32_t cube, uint32_t sub, uint32_t mBase, uint32_t mEnd)
    {
        (void)cube;
        const uint32_t mL1Size = tiling_->mL1Size;
        for (uint32_t mTile = mBase; mTile < mEnd; mTile += mL1Size) {
            ProcessTile(mTile, MinU(mL1Size, mEnd - mTile), sub);
        }
        // 收尾：各回收 2 个 9 号信用（与 AIC 预置的 2 个严格配平，同兼容路径）
        CrossCoreWaitFlag(FLAG_AIC_TO_AIV);
        CrossCoreWaitFlag(FLAG_AIC_TO_AIV);
        FinishCredits();
    }

    // ---------------------------------------------------------------
    // 生产一个 M 子 tile：Wait(9) -> 写本 tile 全部行的 h/平方和 -> Set(8)
    //
    // 与兼容路径完全相同的信用模型（该模型已由 ST 全集 624/624 验证）：
    //   AIV: Wait(9)（背压：等配对 AIC 消费完上一 tile）-> 写本 tile 全部行的 h -> Set(8)
    //   AIC: 预置 2 个 9 号信用 -> 每 tile Wait(8) -> 算完 Set(9)
    //   AIV 收尾再各等 2 次 9 号（Process 的尾巴），与 AIC 的 2 个预置严格配平。
    // 早期版本用「先 Set(8) 后 Wait(9)」的 lock-step 变体，实测在 L0_005 上出现
    // 一次不可恢复的挂死（rtStreamSynchronize 空转 >5 min），故回到已验证模型。
    // 流式路径由编排层在 tile 之间插入阶段 C；tile 边界上本类的全部 event 信用已配平。
    // ---------------------------------------------------------------
    __aicore__ inline void ProcessTile(uint32_t mTile, uint32_t realMSize, uint32_t sub)
    {
        const uint32_t d = tiling_->d;
        const uint32_t nD = CeilDivU(d, dA_);
        const uint32_t myRowLo = SubRowLo(realMSize, sub);
        const uint32_t myRows = SubRows(realMSize, sub);
        CrossCoreWaitFlag(FLAG_AIC_TO_AIV);
        if (myRows == 0U) {
            // 空子核也必须配平 8/9 号 flag 的计数
            CrossCoreSetFlag<SYNC_MODE2_VAL, PIPE_MTE3>(FLAG_AIV_TO_AIC);
            return;
        }
        sqRows_ = 0U;
        sqBase_ = mTile + myRowLo;

        const uint32_t total = myRows * nD;
        // P7：本 sub-tile 行数不超过平方和组容量（16 行）时，把 FlushSq 推迟到 tile 末尾一次完成。
        // 收益：① 去掉每 token 的 PIPE_ALL 全流水排空（nD<3 的 shape 原先每个 token 都排空，
        // 连刚发出的 WriteH MTE3 一起等）；② 每 tile 只发一次 sq DMA。
        // 正确性：延迟期间只有 ReduceSq 逐 lane 写 sqScal_[t]，无 WAR；末尾 FlushSq 后不再写该缓冲。
        // 非流式阶段 C 由 SyncAll<PIPE_ALL> 保证可见，流式由 ProcessRows 的 MTE3->MTE2 保证。
        const bool deferSq = (myRows <= kSqGroupRows);
        // 首 chunk 的搬入（槽 0；含首 token 的 post/comb）
        IssueChunk(mTile + myRowLo, 0U, 0U);
        for (uint32_t k = 0U; k < total; ++k) {
            const uint32_t r = k / nD;
            const uint32_t dc = k - r * nD;
            const uint32_t t = mTile + myRowLo + r;
            const uint32_t s = dc & 1U;
            const uint32_t dLo = dc * dA_;
            const uint32_t dLen = MinU(dA_, d - dLo);
            // 预取下一 chunk（跨行时连带下一 token 的 post/comb），与本 chunk 计算重叠
            if (k + 1U < total) {
                const uint32_t k1 = k + 1U;
                const uint32_t r1 = k1 / nD;
                const uint32_t dc1 = k1 - r1 * nD;
                IssueChunk(mTile + myRowLo + r1, dc1, dc1 & 1U);
            }
            WaitFlag<HardEvent::MTE2_V>(Mte2ToVId(s));
            if (dc == 0U) {
                // 门控展开（本 token 的输入已落 UB）；平方和累加器由 ComputeChunk 首块初始化
                Brcb(postBrcb_, postRow_, 1U, BrcbRepeatParams{1U, 1U});
                Brcb(combBrcb_, combRow_, 2U, BrcbRepeatParams{1U, 8U});
            }
            const uint32_t p = k & 1U;
            // 输出槽 p 的 WAR：等 MTE3 写完该槽上一轮的内容后才允许 V 覆盖（Init 预置 2 个信用）
            WaitFlag<HardEvent::MTE3_V>(Mte3ToVId(p));
            ComputeChunk(s, p, dLen, dc == 0U);
            // 本 token 末 chunk：把宽累加器的 64 路部分和归约成 1 个标量（写入组缓冲的 lane 0）
            const bool lastDChunk = (dc + 1U) == nD;
            if (lastDChunk) {
                ReduceSq();
            }
            SetFlag<HardEvent::V_MTE2>(VToMte2Id(s));
            // 输出：先发布「本槽数据就绪」（V 侧，含上面的归约），再由 MTE3 侧等待后写 h
            SetFlag<HardEvent::V_MTE3>(VToMte3Id(p));
            WaitFlag<HardEvent::V_MTE3>(VToMte3Id(p));
            WriteH(t, dLo, dLen, p);
            SetFlag<HardEvent::MTE3_V>(Mte3ToVId(p));
            // 组满 16 行或本 tile 末行时把平方和标量刷到 wsSquareSum[t*16]
            if (lastDChunk) {
                ++sqRows_;
                if ((!deferSq) && (sqRows_ == kSqGroupRows || r + 1U == myRows)) {
                    FlushSq(nD, true);
                }
            }
        }
        if (deferSq && (sqRows_ > 0U)) {
            FlushSq(nD, false);
        }
        CrossCoreSetFlag<SYNC_MODE2_VAL, PIPE_MTE3>(FLAG_AIV_TO_AIC);
    }

    // 回收 Init 预置的信用：本核随后还要跑阶段 C（同一 event ID 空间），
    // 残留信用会让阶段 C 的相邻 Set+Wait 提前放行（等于丢掉一次同步）。
    //   - MTE3_V(3/4)：输出双缓冲两个槽各预置 1 个，末尾各回收 1 个；
    //   - V_MTE2(7/2)：输入双缓冲两个槽各预置 1 个，末尾各回收 1 个。
    // 数据就绪方向（MTE2_V 5/6、V_MTE3 1/0）逐次 1:1 配对，末尾自然为 0，无需回收。
    __aicore__ inline void FinishCredits()
    {
        WaitFlag<HardEvent::MTE3_V>(EV_OUT_MTE3_TO_V_0);
        WaitFlag<HardEvent::MTE3_V>(EV_OUT_MTE3_TO_V_1);
        WaitFlag<HardEvent::V_MTE2>(EV_IN_V_TO_MTE2_0);
        WaitFlag<HardEvent::V_MTE2>(EV_IN_V_TO_MTE2_1);
    }

    // 一个 M 子 tile 内的行切分（编排层与生产循环共用同一公式）：
    // sub0 取 ceil(realMSize/2) 行（起点 0），sub1 取剩余行（起点 = sub0 行数）。
    __aicore__ inline static uint32_t SubRowLo(uint32_t realMSize, uint32_t sub)
    {
        return (sub == 0U) ? 0U : ((realMSize + 1U) >> 1U);
    }

    __aicore__ inline static uint32_t SubRows(uint32_t realMSize, uint32_t sub)
    {
        const uint32_t lo = SubRowLo(realMSize, sub);
        return (sub == 0U) ? ((realMSize + 1U) >> 1U) : (realMSize - lo);
    }

private:
    static constexpr uint32_t kDAlign = 64U;
    static constexpr uint32_t kDMax = 1024U;
    static constexpr uint32_t kSqGroupRows = 16U; // 平方和标量组行数（与 wsSquareSum 的 16 元素行距一致）

    // event ID 均为 0..7（QUE_MAX_EVENT = 8，见 kernel_macros.h）。
    // 每个 ID 只用于一种方向，且严格 1:1 Set/Wait（禁止在同一 ID 上预置多信用）。
    // SplitFn 专用 ID：本类 Process 与阶段 C（mega_mhc_hc_pre_vector.h）都未使用：
    //   本类 Process: MTE2_V {5,6}、V_MTE2 {7,2}、V_MTE3 {1,0}、MTE3_V {3,4}
    //   阶段 C:       MTE2_V {0,3}、V_MTE2 {5}、V_MTE3 {1}、MTE3_V {2}、V_S {4}、MTE3_MTE2 {6}
    static constexpr int32_t EV_SPLIT_MTE2_TO_V = 4; // hcFn 分块输入落 UB
    static constexpr int32_t EV_SPLIT_V_TO_MTE2 = 6; // xCast_ 可被下一分块覆盖（预置 1）
    static constexpr int32_t EV_SPLIT_V_TO_MTE3 = 6; // hi/lo 就绪
    static constexpr int32_t EV_SPLIT_MTE3_TO_V = 6; // hi/lo 可被下一分块覆盖（预置 1）
    static constexpr int32_t EV_IN_MTE2_TO_V_0 = 5;  // 输入槽 0：数据落 UB
    static constexpr int32_t EV_IN_MTE2_TO_V_1 = 6;  // 输入槽 1：数据落 UB
    static constexpr int32_t EV_IN_V_TO_MTE2_0 = 7;  // 输入槽 0：计算完成（Init 预置 1）
    static constexpr int32_t EV_IN_V_TO_MTE2_1 = 2;  // 输入槽 1：计算完成（Init 预置 1）
    static constexpr int32_t EV_OUT_V_TO_MTE3_0 = 1; // 输出槽 0：数据就绪
    static constexpr int32_t EV_OUT_V_TO_MTE3_1 = 0; // 输出槽 1：数据就绪
    static constexpr int32_t EV_OUT_MTE3_TO_V_0 = 3; // 输出槽 0：搬运完成（Init 预置 1）
    static constexpr int32_t EV_OUT_MTE3_TO_V_1 = 4; // 输出槽 1：搬运完成（Init 预置 1）

    static constexpr int32_t VToMte2Id(uint32_t s)
    {
        return (s == 0U) ? EV_IN_V_TO_MTE2_0 : EV_IN_V_TO_MTE2_1;
    }
    static constexpr int32_t Mte2ToVId(uint32_t s)
    {
        return (s == 0U) ? EV_IN_MTE2_TO_V_0 : EV_IN_MTE2_TO_V_1;
    }
    static constexpr int32_t VToMte3Id(uint32_t p)
    {
        return (p == 0U) ? EV_OUT_V_TO_MTE3_0 : EV_OUT_V_TO_MTE3_1;
    }
    static constexpr int32_t Mte3ToVId(uint32_t p)
    {
        return (p == 0U) ? EV_OUT_MTE3_TO_V_0 : EV_OUT_MTE3_TO_V_1;
    }

    // 搬入一个 (token, d 分块)；dc == 0 时连带该 token 的 post/comb（并入同一 MTE2 批次）
    __aicore__ inline void IssueChunk(uint32_t t, uint32_t dc, uint32_t s)
    {
        IssueCopy(t, dc * dA_, MinU(dA_, tiling_->d - dc * dA_), s, dc == 0U);
    }

    // 搬入 x[t][dLo:dHi] 与 residual[t][0:4][dLo:dHi]（与本槽的 V 计算信用配对）；
    // withGates 时把该 token 的 post/comb 一并搬入。门控必须排在本槽的 V_MTE2 等待**之后**：
    // 门控缓冲单份复用，其 WAR 保护依赖该信用（Set 于上一消费者的 V 计算完成点，晚于上一
    // token 的 Brcb 读取）。若放在等待之前，MTE2 可能在下标 r 的 Brcb 读之前覆盖 postRow_。
    __aicore__ inline void IssueCopy(uint32_t t, uint32_t dLo, uint32_t dLen, uint32_t s, bool withGates)
    {
        const uint32_t d = tiling_->d;
        const uint32_t dLenBytes = dLen * static_cast<uint32_t>(sizeof(T));
        const uint32_t ubPitchBytes = dA_ * static_cast<uint32_t>(sizeof(T));
        LocalTensor<T> xs = (s == 0U) ? inX0_ : inX1_;
        LocalTensor<T> rs = (s == 0U) ? inR0_ : inR1_;
        WaitFlag<HardEvent::V_MTE2>(VToMte2Id(s));
        if (withGates) {
            DataCopyPad(postRow_, postGm_[static_cast<int64_t>(t) * HC_MULT],
                DataCopyExtParams{1U, HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            DataCopyPad(combRow_, combGm_[static_cast<int64_t>(t) * HC_MULT * HC_MULT],
                DataCopyExtParams{1U, HC_MULT * HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        }
        const int64_t xBase = static_cast<int64_t>(t) * d + static_cast<int64_t>(dLo);
        DataCopyPad(xs, xGm_[xBase],
            DataCopyExtParams{1U, dLenBytes, 0U, 0U, 0U},
            DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0.0F)});
        const int64_t resBase = static_cast<int64_t>(t) * HC_MULT * d + static_cast<int64_t>(dLo);
        // DataCopyPadExtParams 的行距单位（重要）：GM->UB 时 srcStride = GM 侧间隔（字节），
        // dstStride = UB 侧间隔（32 B block 数）；UB->GM 时恰好相反。见 CANN 内置算子
        // fp8_dynamic_quant_pertoken.h 的 gmStrideBytes / ubStrideBlocks 用法。
        const uint32_t dstGapBlocks = (ubPitchBytes - CeilAlignU(dLenBytes, BLOCK_BYTES)) / BLOCK_BYTES;
        if ((dLenBytes % BLOCK_BYTES) == 0U) {
            DataCopyPad(rs, resGm_[resBase],
                DataCopyExtParams{static_cast<uint16_t>(HC_MULT), dLenBytes,
                    (d - dLen) * static_cast<uint32_t>(sizeof(T)), dstGapBlocks, 0U},
                DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0.0F)});
        } else {
            for (uint32_t j = 0U; j < HC_MULT; ++j) {
                DataCopyPad(rs[j * dA_], resGm_[resBase + static_cast<int64_t>(j * d)],
                    DataCopyExtParams{1U, dLenBytes, 0U, 0U, 0U},
                    DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0.0F)});
            }
        }
        SetFlag<HardEvent::MTE2_V>(Mte2ToVId(s));
    }

    // outAcc_[i*dA : i*dA+dLen] = sum_j comb[j][i] * res[j] + post[i] * x（i = 0..3）
    // 之后把 CAST_RINT 后的 BF16 h（outBf 槽 p）4 行平方累加到宽累加器 resCast_
    // （dA 个 float = repMax 个 64 路分组；token 末尾由 ReduceSq 归约成 1 个标量）。
    // 所有指令均为 PIPE_V，按序执行，故除跨流水同步外不需要 PipeBarrier<PIPE_V>；
    // P0 起 comb 累加用 MulAddDst（单次舍入），h 与兼容路径不再逐位一致（<= 1 ulp FP32），
    // 精度由 ST 全量与 float64 golden 复验。
    __aicore__ inline void ComputeChunk(uint32_t s, uint32_t p, uint32_t dLen, bool firstDChunk)
    {
        LocalTensor<T> xs = (s == 0U) ? inX0_ : inX1_;
        LocalTensor<T> rs = (s == 0U) ? inR0_ : inR1_;
        LocalTensor<T> outBfSlot = outBf_[static_cast<int64_t>(p) * HC_MULT * dA_];
        const uint32_t rep = CeilDivU(dLen, 64U);
        const uint8_t repU8 = static_cast<uint8_t>(rep);
        Cast(xCast_, xs, RoundMode::CAST_NONE, static_cast<int32_t>(dLen));
        for (uint32_t i = 0U; i < HC_MULT; ++i) {
            Mul(outAcc_[i * dA_], xCast_, postBrcb_[i * FLOAT_C0_SIZE], static_cast<uint64_t>(64U), repU8,
                BinaryRepeatParams{1U, 1U, 0U, 8U, 8U, 0U});
        }
        for (uint32_t j = 0U; j < HC_MULT; ++j) {
            // P3：逐 j 的 FP32 残差改放 xCast_（其在上面 4 条 Mul 后已空闲），
            // resCast_ 保留为平方和宽累加器（跨 chunk 保持；见下方平方和段）。
            Cast(xCast_, rs[j * dA_], RoundMode::CAST_NONE, static_cast<int32_t>(dLen));
            for (uint32_t i = 0U; i < HC_MULT; ++i) {
                // P0：Mul + Add（两次舍入）-> 单条 MulAddDst（一次舍入）。
                // 阶段 A 每 chunk 的向量指令数由 ~53 降到 ~37，UB 流量由 28 KB/(j,i)
                // 降到 16 KB/(j,i)。代价：comb 累加只有 1 次舍入，h 不再与兼容路径逐位一致
                // （FP32 差 <= 1 ulp；CAST_RINT 后个别元素差 1 个 BF16 ulp），
                // 仍在 spec 容差内，须由 ST 全量与 float64 golden 复验。
                MulAddDst(outAcc_[i * dA_], xCast_, combBrcb_[(j * HC_MULT + i) * FLOAT_C0_SIZE],
                    static_cast<uint64_t>(64U), repU8, BinaryRepeatParams{1U, 1U, 0U, 8U, 8U, 0U});
            }
        }
        for (uint32_t i = 0U; i < HC_MULT; ++i) {
            Cast(outBfSlot[i * dA_], outAcc_[i * dA_], RoundMode::CAST_RINT, static_cast<int32_t>(dLen));
        }
        // 平方和（P3：无依赖链的宽累加器实现）
        //   旧实现 dstRepStride=0 把所有 64 元素块累加到同一组 64 lane：一条指令内的
        //   repeat 之间构成严格 RAW 链（prod 每 chunk 链长 64），向量流水无法重叠。
        //   现改为宽累加器 resCast_（dA_ floats = dA_/64 个 64 路分组，跨 chunk 保持）：
        //   MulAddDst 的 dstRepStride=8 让各 repeat 写入互不重叠的分组 ⇒ 无 RAW 链；
        //   chunk 内块序与累加顺序不变（每 lane 依次累加 4 行的各块），token 末由
        //   ReduceSq() 把各分组合并成 1 个标量。
        //   整 chunk（dLen == dA_，性能 shape 的全部 d 分块都命中）：一次 4 行 Cast
        //   （写入 outAcc_，其 RINT 输出已消费）+ 4 条 MulAddDst（每行一条）。
        //   尾块（dLen < dA_）：逐行 Cast 到 xCast_，块内 repeat 用真实块数、末块用
        //   真实 lane mask（累加器首块的清零保证未写 lane 为 0）。
        const uint32_t fullBlocks = dLen / 64U;
        const uint32_t tailLanes = dLen - fullBlocks * 64U;
        if (firstDChunk) {
            Duplicate(resCast_, 0.0F, static_cast<int32_t>(dA_));
        }
        if (dLen == dA_) {
            Cast(outAcc_, outBfSlot, RoundMode::CAST_NONE, static_cast<int32_t>(HC_MULT * dLen));
            for (uint32_t i = 0U; i < HC_MULT; ++i) {
                MulAddDst(resCast_, outAcc_[static_cast<int64_t>(i) * dA_],
                    outAcc_[static_cast<int64_t>(i) * dA_], static_cast<uint64_t>(64U), repU8,
                    BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 8U});
            }
        } else {
            for (uint32_t i = 0U; i < HC_MULT; ++i) {
                Cast(xCast_, outBfSlot[i * dA_], RoundMode::CAST_NONE, static_cast<int32_t>(dLen));
                if (fullBlocks > 0U) {
                    MulAddDst(resCast_, xCast_, xCast_, static_cast<uint64_t>(64U),
                        static_cast<uint8_t>(fullBlocks), BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 8U});
                }
                if (tailLanes > 0U) {
                    const int64_t tailOff = static_cast<int64_t>(fullBlocks) * 64;
                    MulAddDst(resCast_[tailOff], xCast_[tailOff], xCast_[tailOff],
                        static_cast<uint64_t>(tailLanes), 1U,
                        BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 8U});
                }
            }
        }
    }

    // 宽累加器 resCast_（sqBanks_ = dA_/64 个 64 路分组）合并为 1 个标量写入 sqScal_[sqRows_]。
    // P5：改为**树形合并**——把分组数补到 2 的幂后按 stride 减半逐层 Add（每层一条指令、
    // repeat = stride），依赖链由 15 条降到 ceil(log2(banks)) 条；非 2 的幂分组先线性
    // 合并尾部（≤ banks - pow2 条），再走树。最后仍用硬件 WholeReduceSum 求 64 lane 和。
    // 数值影响：分组间由线性相加改为树形相加（FP32 结合顺序变化，≤ 1 ulp），由 ST 全量
    // 与 float64 golden 复核；分组内（64 lane 的累加顺序）不变。
    __aicore__ inline void ReduceSq()
    {
        uint32_t pow2 = 1U;
        while ((pow2 << 1U) <= sqBanks_) {
            pow2 <<= 1U;
        }
        for (uint32_t g = pow2; g < sqBanks_; ++g) {
            Add(resCast_, resCast_, resCast_[static_cast<int64_t>(g) * 64], static_cast<uint64_t>(64U), 1U,
                BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 8U});
        }
        for (uint32_t lvl = 0U; lvl < 5U; ++lvl) { // dA<=1024 ⇒ pow2<=16 ⇒ 最多 4 层（上限 5 留余量）
            const uint32_t stride = pow2 >> (lvl + 1U);
            if (stride == 0U) {
                break;
            }
            Add(resCast_, resCast_, resCast_[static_cast<int64_t>(stride) * 64], static_cast<uint64_t>(64U),
                static_cast<uint8_t>(stride), BinaryRepeatParams{1U, 1U, 1U, 8U, 8U, 8U});
        }
        WholeReduceSum(sqScal_[static_cast<int64_t>(sqRows_)], resCast_,
            static_cast<int32_t>(64U), 1, 1, 1, 8);
    }

    // 把 sqScal_ 前 sqRows_ 个标量（每 token 1 个 float，紧凑排列）一次刷入 wsSquareSum[sqBase_..]。
    // 布局：wsSquareSum 按 token 平铺（token t 对应 float 下标 t），容量公式不变（bs*16 float），
    // 阶段 C 用一次连续搬运即可拿到紧凑的 rCur 个标量（与兼容路径 sRed_ 的布局一致）。
    // needWarp=true：本 tile 之后还会继续写 sqScal_（下一组），nD<3 时输出双缓冲不足以覆盖
    //   组缓冲的 WAR，需 PIPE_ALL 串行化；
    // needWarp=false：tile 末的最后一次冲刷，此后本类不再写 sqScal_，无需排空（P7）。
    __aicore__ inline void FlushSq(uint32_t nD, bool needWarp)
    {
        // 组缓冲的下一轮覆盖（下一个 token 的归约）发生在 nD 个 chunk 之后；输出双缓冲只保证
        // V 领先 MTE3 两个 chunk，故 nD < 3 时用软件屏障彻底串行化，其余情况由 MTE3 序保证。
        if (needWarp && (nD < 3U)) {
            PipeBarrier<PIPE_ALL>();
        }
        DataCopyPad(sqGm_[static_cast<int64_t>(sqBase_)], sqScal_,
            DataCopyExtParams{1U, sqRows_ * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
        sqBase_ += sqRows_;
        sqRows_ = 0U;
    }

    // 写 h[t][0:4][dLo:dHi]（4 行批量；dLen 非 32 B 整数倍时逐行），源为输出槽 p
    __aicore__ inline void WriteH(uint32_t t, uint32_t dLo, uint32_t dLen, uint32_t p)
    {
        const uint32_t d = tiling_->d;
        const uint32_t dLenBytes = dLen * static_cast<uint32_t>(sizeof(T));
        const uint32_t ubPitchBytes = dA_ * static_cast<uint32_t>(sizeof(T));
        LocalTensor<T> outBfSlot = outBf_[static_cast<int64_t>(p) * HC_MULT * dA_];
        const int64_t base = static_cast<int64_t>(t) * HC_MULT * d + static_cast<int64_t>(dLo);
        if ((dLenBytes % BLOCK_BYTES) == 0U) {
            // UB->GM：srcStride = UB 侧间隔（32 B block 数），dstStride = GM 侧间隔（字节）
            const uint32_t srcGapBlocks = (ubPitchBytes - CeilAlignU(dLenBytes, BLOCK_BYTES)) / BLOCK_BYTES;
            DataCopyPad(hGm_[base], outBfSlot,
                DataCopyExtParams{static_cast<uint16_t>(HC_MULT), dLenBytes,
                    srcGapBlocks,
                    (d - dLen) * static_cast<uint32_t>(sizeof(T)), 0U});
        } else {
            for (uint32_t i = 0U; i < HC_MULT; ++i) {
                DataCopyPad(hGm_[base + static_cast<int64_t>(i * d)], outBfSlot[i * dA_],
                    DataCopyExtParams{1U, dLenBytes, 0U, 0U, 0U});
            }
        }
    }

    const MegaMhcTilingData* tiling_ = nullptr;
    uint32_t dA_ = kDAlign;
    uint32_t sqRows_ = 0U; // 当前平方和组已积累的 token 行数
    uint32_t sqBase_ = 0U; // 当前平方和组首 token 的全局行号

    GlobalTensor<T> xGm_;
    GlobalTensor<T> resGm_;
    GlobalTensor<T> hGm_;
    GlobalTensor<T> fnHiGm_;
    GlobalTensor<T> fnLoGm_;
    GlobalTensor<float> postGm_;
    GlobalTensor<float> combGm_;
    GlobalTensor<float> sqGm_;

    TBuf<TPosition::VECCALC> inX0Buf_;
    TBuf<TPosition::VECCALC> inX1Buf_;
    TBuf<TPosition::VECCALC> inR0Buf_;
    TBuf<TPosition::VECCALC> inR1Buf_;
    TBuf<TPosition::VECCALC> xCastBuf_;
    TBuf<TPosition::VECCALC> resCastBuf_;
    TBuf<TPosition::VECCALC> outAccBuf_;
    TBuf<TPosition::VECCALC> outBfBuf_;
    TBuf<TPosition::VECCALC> postRowBuf_;
    TBuf<TPosition::VECCALC> combRowBuf_;
    TBuf<TPosition::VECCALC> postBrcbBuf_;
    TBuf<TPosition::VECCALC> combBrcbBuf_;
    TBuf<TPosition::VECCALC> accSqBuf_;
    TBuf<TPosition::VECCALC> sqScalBuf_;
    TBuf<TPosition::VECCALC> compatBuf_;

    LocalTensor<T> inX0_;
    LocalTensor<T> inX1_;
    LocalTensor<T> inR0_;
    LocalTensor<T> inR1_;
    LocalTensor<float> xCast_;
    LocalTensor<float> resCast_;
    LocalTensor<float> outAcc_;
    LocalTensor<T> outBf_;
    LocalTensor<float> postRow_;
    LocalTensor<float> combRow_;
    LocalTensor<float> postBrcb_;
    LocalTensor<float> combBrcb_;
    LocalTensor<float> accSq_;
    LocalTensor<float> sqScal_;
    LocalTensor<T> compatHi_;
    uint32_t sqBanks_ = 1U;     // 宽累加器分组数（resCast_ 内 64 路分组数 = dA_/64）
};

} // namespace MegaMhc

#endif // __MEGA_MHC_HC_POST_FAST_H__
