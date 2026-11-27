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
 * \file mega_mhc_hc_pre_vector.h
 * \brief mega_mhc 阶段 C：hc_pre Vector（AIV，DESIGN.md §3.5.5 / §3.5.6）
 *
 * 跨 token 批处理实现（P1 性能迭代，源自穿刺 mmstagec2 的门控原型并修正尾块 stride）：
 *   每个 AIV 块负责 cRowsPerCore 个 token，按 activeRowFactor 行一批循环：
 *     1) 行平方和：逐 d 分块、逐 hc 路重读 BF16 h，h^2 后按 64 lane 累加到 sPart[t][64]；
 *     2) rstd = 1/sqrt(sum/k + normEps)，并展开为 32 B block 广播表；
 *     3) wsMix 升序合并（K 块部分和），u/v/g 分别落到 [t][8] / [t][i][8]；
 *     4) rstd 缩放 + postOut / pre / comb 门控；
 *     5) 跨 token 批量 Sinkhorn（WholeReduce 的 repeat 覆盖 4*R 行）；
 *     6) 写出 postOut / combOut；
 *     7) y 归约：重读 BF16 h，按 64 元素粒度跨 token 乘加。
 *
 * UB 预算（字节）：perRdf*R*Df + 1008*R + 512*ceil(R/8) + 256*ceil(R/2) + 1280，
 *   perRdf：快路 18（hIn 4 路 BF16 = 8、h32 4、y32 4、yOut BF16 = 2），
 *           兼容路径 16（hIn FP32 4、h32 4、y32 4、yOut 4），
 * 与 op_host 的 StageCBytes() 逐项一致。
 */

#ifndef __MEGA_MHC_HC_PRE_VECTOR_H__
#define __MEGA_MHC_HC_PRE_VECTOR_H__

#include "mega_mhc_common.h"
#include "mega_mhc_tiling_data.h"

namespace MegaMhc {

template <typename T>
class MegaMhcHcPreVector {
public:
    __aicore__ inline MegaMhcHcPreVector() {}

    __aicore__ inline void Init(GM_ADDR h, GM_ADDR y, GM_ADDR postOut, GM_ADDR combOut, GM_ADDR hcScale,
        GM_ADDR hcBase, const MegaMhcTilingData* tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        hGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(h));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        postOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(postOut));
        combOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(combOut));

        const uint32_t r = tiling->activeRowFactor;
        const uint32_t df = (tiling->dFactor < ROW_ALIGN) ? ROW_ALIGN : tiling->dFactor;
        r_ = r;
        df_ = df;
        k_ = tiling->k;
        // Brcb 以 8 个 32 B block 为一组批量写：sRed/rstd 需容纳 64*ceil(R/8) 个 float，
        // b4r 需容纳 64*ceil(4R/8)，否则奇数 R 会越过 buffer 末尾踩到后续 buffer
        const uint32_t rstdFloats = CeilDivU(r, FLOAT_C0_SIZE) * FLOAT_C0_SIZE * FLOAT_C0_SIZE;
        const uint32_t b4rFloats = CeilDivU(HC_MULT * r, FLOAT_C0_SIZE) * FLOAT_C0_SIZE * FLOAT_C0_SIZE;
        // P2：快路把 YPass 一个 d 分块的 4 路 hc 行一次发齐（4 个异步 DataCopyPad + 一次等齐），
        // hIn 因此按 4 倍行数分配；兼容路径保持单路行缓冲。UB 口径见 op_host StageCBytes。
        // 实测（perf_20261118_110*）：yOut 再双缓冲会把快路抬到 20 B/(R*Df)，把 mid 的 Df 从
        // 512 压到 256（dc 迭代 4->8、单次块长减半），净损约 8.5us，故 yOut 维持单缓冲。
        fastH_ = (sizeof(T) == 2U);
        const uint32_t hInRows = fastH_ ? HC_MULT : 1U;
        pipe->InitBuffer(hInBuf_, hInRows * r * df * static_cast<uint32_t>(sizeof(T)));
        pipe->InitBuffer(h32Buf_, r * df * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(y32Buf_, r * df * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(yOutBuf_, r * df * static_cast<uint32_t>(sizeof(T)));
        pipe->InitBuffer(sPartBuf_, r * 64U * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(sRedBuf_, rstdFloats * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(rstdBuf_, rstdFloats * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(uBuf_, r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(vBuf_, r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(gBuf_, r * HC_MULT * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(uvStgBuf_, r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(vStgBuf_, r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(gStgBuf_, r * HC_MULT * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(preBuf_, r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(poBuf_, r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(bPreBuf_, r * HC_MULT * 2U * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(colBuf_, r * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        // Brcb 每次迭代固定读 8 个 float，src 长度须 >= 8*repeatTime（ceil(4R/8)*8）
        const uint32_t scalFloats = CeilDivU(r * HC_MULT, FLOAT_C0_SIZE) * FLOAT_C0_SIZE;
        pipe->InitBuffer(scalBuf_, scalFloats * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(b4rBuf_, b4rFloats * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(onesBuf_, FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));
        pipe->InitBuffer(hcScaleBuf_, HC_MULT_ALIGN * static_cast<uint32_t>(sizeof(float)));
        // P7：hcBase 的 6 个 4-float 门控（betaU/betaV/betaC×4）合并为一次 6 行 16 B 搬运，
        // 行距按 UB 的 32 B block 自然展开（与 MergeMix 的 u/v 多行搬运同模式），
        // 省去 5 次小 DMA 的固定延迟。布局：[0]=betaU、[1]=betaV、[2..5]=betaC[0..3]。
        pipe->InitBuffer(betaCBuf_, (2U + HC_MULT) * FLOAT_C0_SIZE * static_cast<uint32_t>(sizeof(float)));

        hIn_ = hInBuf_.Get<T>();
        h32_ = h32Buf_.Get<float>();
        y32_ = y32Buf_.Get<float>();
        yOut_ = yOutBuf_.Get<T>();
        sPart_ = sPartBuf_.Get<float>();
        sRed_ = sRedBuf_.Get<float>();
        rstd_ = rstdBuf_.Get<float>();
        u_ = uBuf_.Get<float>();
        v_ = vBuf_.Get<float>();
        g_ = gBuf_.Get<float>();
        uvStg_ = uvStgBuf_.Get<float>();
        vStg_ = vStgBuf_.Get<float>();
        gStg_ = gStgBuf_.Get<float>();
        pre_ = preBuf_.Get<float>();
        po_ = poBuf_.Get<float>();
        bPre_ = bPreBuf_.Get<float>();
        col_ = colBuf_.Get<float>();
        scal_ = scalBuf_.Get<float>();
        b4r_ = b4rBuf_.Get<float>();
        ones_ = onesBuf_.Get<float>();
        hcScale_ = hcScaleBuf_.Get<float>();
        betaC_ = betaCBuf_.Get<float>();
        betaU_ = betaC_;
        betaV_ = betaC_[FLOAT_C0_SIZE];

        GlobalTensor<float> scaleGm;
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hcScale));
        GlobalTensor<float> baseGm;
        baseGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(hcBase));
        DataCopyPad(hcScale_, scaleGm, DataCopyExtParams{1U, 3U * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        // 一次搬入 6 行 × 4 float（hcBase 连续 24 float）：srcStride=0、dstGap=0，
        // UB 目的行距 = RoundUp32(16 B) = 32 B = FLOAT_C0_SIZE 个 float。
        DataCopyPad(betaC_, baseGm,
            DataCopyExtParams{static_cast<uint16_t>(2U + HC_MULT),
                HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        // P7：先发 Duplicate（V 流水）再等小 DMA（MTE2），把两次门控小 DMA 的延迟
        // 藏到清零指令之后，再统一做 MTE2_V / V_S 同步。
        Duplicate(ones_, 1.0F, static_cast<int32_t>(FLOAT_C0_SIZE));
        // MergeMix 的 DataCopyPad 每行只写前 4 个 float（16 B），但 UB 行距为 8 个 float；
        // 后续 Add/Exp 按整行读取，故把行内剩余 lane 与 staging 缓冲全部清零，避免传播
        // 未初始化值（RED-5）。g_/gStg_ 同时兼作全域 Exp 的输入，必须为有限值。
        Duplicate(u_, 0.0F, static_cast<int32_t>(r * FLOAT_C0_SIZE));
        Duplicate(v_, 0.0F, static_cast<int32_t>(r * FLOAT_C0_SIZE));
        Duplicate(g_, 0.0F, static_cast<int32_t>(r * HC_MULT * FLOAT_C0_SIZE));
        Duplicate(uvStg_, 0.0F, static_cast<int32_t>(r * FLOAT_C0_SIZE));
        Duplicate(vStg_, 0.0F, static_cast<int32_t>(r * FLOAT_C0_SIZE));
        Duplicate(gStg_, 0.0F, static_cast<int32_t>(r * HC_MULT * FLOAT_C0_SIZE));
        // RED-5 复核：以下缓冲的尾段/填充 lane 会被更宽范围的读消费（Brcb 固定读 8 元素、
        // Div/Cast 按 8/64 对齐批量读），统一清零，避免奇数 R、dLen 非 8/64 整数倍时读到未初始化值。
        Duplicate(pre_, 0.0F, static_cast<int32_t>(r * FLOAT_C0_SIZE));
        Duplicate(sPart_, 0.0F, static_cast<int32_t>(r * 64U));
        Duplicate(sRed_, 0.0F, static_cast<int32_t>(rstdFloats));
        Duplicate(scal_, 0.0F, static_cast<int32_t>(scalFloats));
        Duplicate(y32_, 0.0F, static_cast<int32_t>(r * df));
        // P7：不在此排空 V 流水——清零与随后 SplitFn/阶段 A 的 V 指令在 V 流水内按序执行，
        // 且各缓冲在阶段 C 首次使用前都有 V_MTE2/V 序保护；让 SplitFn 的 MTE2 搬入与清零重叠。
        // hcScale_ 由 MTE2 写入，只需 MTE2_V 即可安全地做标量读取（V_S 于此无依赖）。
        MegaSyncNow<HardEvent::MTE2_V>(EV_INIT_DMA);
        scaleU_ = hcScale_.GetValue(0);
        scaleV_ = hcScale_.GetValue(1);
        scaleG_ = hcScale_.GetValue(2);
    }

    // wsMix 基址（[kBlk][bs][MIX_HC_ALIGN] FP32），由编排层按 kBlk 分区传入；
    // wsSquareSum 紧随其后（workspace 布局：wsHq | wsMix | wsSq）
    __aicore__ inline void SetWs(GM_ADDR wsMixDev)
    {
        mixGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsMixDev));
        mixStride_ = tiling_->bs * MIX_HC_ALIGN;
        sqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsMixDev) +
            tiling_->wsMix / static_cast<uint64_t>(sizeof(float)));
    }

    __aicore__ inline void Process(uint32_t blk)
    {
        const uint32_t t0 = blk * tiling_->cRowsPerCore;
        const uint32_t rBlk = (blk + 1U == tiling_->cBlockNum) ? tiling_->cRowTail : tiling_->cRowsPerCore;
        ProcessBatches(t0, rBlk);
    }

    // P4-2 流式路径入口：处理任意连续 token 行区间 [t0, t0+rBlk)。
    // 调用方保证 rBlk <= activeRowFactor（或由内部 batch 循环拆分），且该区间的:
    //   1) h 与 wsSquareSum 已由本 AIV 的 phase A 写出；
    //   2) wsMix 已由配对 AIC 写出（8/9 号 CrossCore 信用）。
    // 流式路径取消了全局 SyncAll<false>()，故此处必须补一次本核局部 MTE3->MTE2 同步：
    // 保证本核此前所有 MTE3 写（h、平方和标量）完成后，阶段 C 的 MTE2 读才开始。
    // 该 event 为 Set+Wait 紧邻配对，与本类 WriteOutputs 末尾的同 ID 同步互不残留信用。
    __aicore__ inline void ProcessRows(uint32_t t0, uint32_t rBlk)
    {
        if (rBlk == 0U) {
            return;
        }
        if (!preAicDone_) {
            MegaSyncNow<HardEvent::MTE3_MTE2>(EV_MTE3_MTE2);
        }
        const bool skipPre = preAicDone_;
        preAicDone_ = false;
        ProcessBatches(t0, rBlk, skipPre);
    }

    // P7：流式单 tile（small-like）在等待配对 AIC 的 9 号信用之前，先完成只依赖本核阶段 A
    // 输出的平方和搬运与 rstd 计算；等待 AIC（B 预取 + Cube）的停顿因此被这段计算填充。
    // wsMix 仍必须等 9 号信用后读取。调用方保证 rBlk <= activeRowFactor（单批）。
    __aicore__ inline void ProcessRowsPreAic(uint32_t t0, uint32_t rBlk)
    {
        if ((rBlk == 0U) || (tiling_->stageABf16 == 0U)) {
            return;
        }
        MegaSyncNow<HardEvent::MTE3_MTE2>(EV_MTE3_MTE2);
        const uint32_t rCur = MinU(r_, rBlk);
        LoadSqScalars(t0, rCur);
        RstdPass(rCur);
        preAicDone_ = true;
    }

private:
    __aicore__ inline void ProcessBatches(uint32_t t0, uint32_t rBlk, bool skipPre = false)
    {
        const int64_t iters = tiling_->iterTimes;
        for (uint32_t b = 0U; b * r_ < rBlk; ++b) {
            const uint32_t rCur = MinU(r_, rBlk - b * r_);
            const uint32_t tStart = t0 + b * r_;
            const bool isFirstBatch = (b == 0U);
            const bool isLastBatch = ((b + 1U) * r_ >= rBlk);
            if (skipPre && (b == 0U)) {
                // P7：sq/rstd 已在 AIC 信用等待前完成（ProcessRowsPreAic），此处只搬 mix。
                if ((tiling_->stageABf16 != 0U) && (tiling_->cubeBlockDimK == 1U)) {
                    LoadMixFast(tStart, rCur);
                } else {
                    MergeMix(tStart, rCur);
                }
            } else if ((tiling_->stageABf16 != 0U) && (tiling_->cubeBlockDimK == 1U)) {
                // 快路且单一 K 块：sq 与 mix 的 5 个小 DMA 一次发齐、一次等齐，
                // 用随后的 RstdPass 计算覆盖 DMA 延迟（P7）。
                LoadSqAndMixFast(tStart, rCur, true);
                RstdPass(rCur);
            } else {
                if (tiling_->stageABf16 != 0U) {
                    // 快路：平方和已由阶段 A 写入 wsSquareSum[t]（每 token 1 个 float，紧凑排列），
                    // 本阶段不再二次读 h（P1：阶段 C 单遍化）
                    LoadSqScalars(tStart, rCur);
                } else {
                    SquareSumPass(tStart, rCur);
                }
                RstdPass(rCur);
                MergeMix(tStart, rCur);
            }
            GatePass(rCur);
            // P7：快路下把 YPass 的 h 搬入提前到 Sinkhorn 前发射，用依赖链掩盖 MTE2 延迟。
            if (fastH_) {
                PrefetchYRows(tStart, rCur, isFirstBatch);
            }
            Sinkhorn(rCur, iters);
            WriteOutputs(tStart, rCur, isLastBatch);
            YPass(tStart, rCur, fastH_, isFirstBatch);
        }
    }

    static constexpr int32_t EV_MTE2_V = 0;
    static constexpr int32_t EV_V_MTE3 = 1;
    static constexpr int32_t EV_MTE3_V = 2;
    static constexpr int32_t EV_INIT_DMA = 3;
    static constexpr int32_t EV_V_MTE2 = 5;
    static constexpr int32_t EV_MTE3_MTE2 = 6;

    // ---------------------------------------------------------------
    // h 行拷贝：rCur 个 token 的同一 hc 路、同一 d 分块（源行距 = HC_MULT*d 元素）
    //
    // UB 侧每 block 的地址步进 = RoundUp32(blockLen) + dstStride，故 dstStride = 0 时
    // 行距恰为 RoundUp32(dLen*sizeof(T)) = RoundUp16(dLen)*sizeof(T) = inPitch*sizeof(T)，
    // 与后续 Cast 的 rCur*inPitch 口径一致（dLen 非 16 倍数同样成立）。
    // ---------------------------------------------------------------
    __aicore__ inline void CopyHRows(uint32_t tStart, uint32_t rCur, uint32_t i, uint32_t dLo, uint32_t dLen,
        uint32_t dstOff = 0U)
    {
        const uint32_t d = tiling_->d;
        const uint32_t dLenBytes = dLen * static_cast<uint32_t>(sizeof(T));
        const uint32_t srcGapBytes = (HC_MULT * d - dLen) * static_cast<uint32_t>(sizeof(T));
        const int64_t base = static_cast<int64_t>(tStart) * HC_MULT * d + static_cast<int64_t>(i) * d +
            static_cast<int64_t>(dLo);
        DataCopyPad(hIn_[static_cast<int64_t>(dstOff)], hGm_[base],
            DataCopyExtParams{static_cast<uint16_t>(rCur), dLenBytes, srcGapBytes, 0U, 0U},
            DataCopyPadExtParams<T>{false, 0U, 0U, static_cast<T>(0.0F)});
    }

    // ---------------------------------------------------------------
    // 1. 行平方和
    // ---------------------------------------------------------------
    __aicore__ inline void SquareSumPass(uint32_t tStart, uint32_t rCur)
    {
        const uint32_t d = tiling_->d;
        Duplicate(sPart_, 0.0F, static_cast<int32_t>(r_ * 64U));
        PipeBarrier<PIPE_V>();
        for (uint32_t dc = 0U; dc < tiling_->dChunkLoop; ++dc) {
            const uint32_t dLo = dc * df_;
            const uint32_t dLen = MinU(df_, d - dLo);
            const uint32_t inPitch = RoundUp16(dLen);
            const uint32_t srcRepBlk = inPitch / FLOAT_C0_SIZE;
            for (uint32_t i = 0U; i < HC_MULT; ++i) {
                MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
                CopyHRows(tStart, rCur, i, dLo, dLen);
                MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
                Cast(h32_, hIn_, RoundMode::CAST_NONE, static_cast<int32_t>(rCur * inPitch));
                PipeBarrier<PIPE_V>();
                Mul(h32_, h32_, h32_, static_cast<int32_t>(rCur * inPitch));
                PipeBarrier<PIPE_V>();
                for (uint32_t off = 0U; off < dLen; off += 64U) {
                    const uint32_t cnt = MinU(64U, dLen - off);
                    Add(sPart_, h32_[off], sPart_, static_cast<uint64_t>(cnt), static_cast<uint8_t>(rCur),
                        BinaryRepeatParams{1U, 1U, 1U, 8U, static_cast<uint16_t>(srcRepBlk), 8U});
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // ---------------------------------------------------------------
    // 1'. 快路：直接搬入阶段 A 已算好的每 token 平方和
    //     布局：wsSquareSum 按 token 平铺（token t -> float 下标 t），容量公式见花路 tiling；
    //     一次连续搬运得到与兼容路径 sRed_ 完全一致的紧凑布局（lane 0 = s_t）
    // ---------------------------------------------------------------
    __aicore__ inline void LoadSqScalars(uint32_t tStart, uint32_t rCur, bool needWar = true)
    {
        if (needWar) {
            MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
        }
        DataCopyPad(sRed_, sqGm_[static_cast<int64_t>(tStart)],
            DataCopyExtParams{1U, rCur * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
    }

    // P7 快路（numK == 1）：一次发齐 sq + u/v/g 共 5 个小 DMA，单次 MTE2_V 等齐；
    // 目的布局与 MergeMix 的 kb=0 分支完全相同（u/v 多行 16 B、g 逐行 64 B）。
    // 调用方随后立即执行 RstdPass，使 DMA 延迟与 Rstd 计算部分重叠。
    // P7：只搬 mix（u/v/g）的快路版本，用于 sq/rstd 已提前完成的批次。
    __aicore__ inline void LoadMixFast(uint32_t tStart, uint32_t rCur)
    {
        MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
        GlobalTensor<float> src = mixGm_[static_cast<int64_t>(tStart) * MIX_HC_ALIGN];
        const uint32_t srcGapUv = (MIX_HC_ALIGN - HC_MULT) * static_cast<uint32_t>(sizeof(float));
        DataCopyPad(u_, src, DataCopyExtParams{static_cast<uint16_t>(rCur),
            HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        DataCopyPad(v_, src[static_cast<int64_t>(HC_MULT)], DataCopyExtParams{static_cast<uint16_t>(rCur),
            HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        for (uint32_t rr = 0U; rr < rCur; ++rr) {
            DataCopyPad(g_[rr * HC_MULT * FLOAT_C0_SIZE],
                src[static_cast<int64_t>(rr) * MIX_HC_ALIGN + 2 * HC_MULT],
                DataCopyExtParams{HC_MULT, HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        }
        MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
    }

    __aicore__ inline void LoadSqAndMixFast(uint32_t tStart, uint32_t rCur, bool needWar)
    {
        if (needWar) {
            MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
        }
        DataCopyPad(sRed_, sqGm_[static_cast<int64_t>(tStart)],
            DataCopyExtParams{1U, rCur * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        GlobalTensor<float> src = mixGm_[static_cast<int64_t>(tStart) * MIX_HC_ALIGN];
        const uint32_t srcGapUv = (MIX_HC_ALIGN - HC_MULT) * static_cast<uint32_t>(sizeof(float));
        DataCopyPad(u_, src, DataCopyExtParams{static_cast<uint16_t>(rCur),
            HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        DataCopyPad(v_, src[static_cast<int64_t>(HC_MULT)], DataCopyExtParams{static_cast<uint16_t>(rCur),
            HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
            DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        for (uint32_t rr = 0U; rr < rCur; ++rr) {
            DataCopyPad(g_[rr * HC_MULT * FLOAT_C0_SIZE],
                src[static_cast<int64_t>(rr) * MIX_HC_ALIGN + 2 * HC_MULT],
                DataCopyExtParams{HC_MULT, HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
        }
        MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
    }

    // ---------------------------------------------------------------
    // 2. s -> rstd = 1/sqrt(s/k + normEps) -> 32 B block 广播表
    //    快路的 s 已由 LoadSqScalars 紧凑搬入 sRed_，无需再做 64 路归约
    // ---------------------------------------------------------------
    __aicore__ inline void RstdPass(uint32_t rCur)
    {
        if (tiling_->stageABf16 == 0U) {
            WholeReduceSum(sRed_, sPart_, 64, static_cast<int32_t>(rCur), 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }
        Muls(sRed_, sRed_, 1.0F / static_cast<float>(static_cast<int32_t>(k_)), static_cast<int32_t>(rCur));
        Adds(sRed_, sRed_, tiling_->normEps, static_cast<int32_t>(rCur));
        Sqrt(sRed_, sRed_, static_cast<int32_t>(rCur));
        Div(sRed_, ones_, sRed_, static_cast<uint64_t>(FLOAT_C0_SIZE), static_cast<uint8_t>(CeilDivU(rCur, FLOAT_C0_SIZE)),
            BinaryRepeatParams{1U, 0U, 1U, 1U, 0U, 1U});
        Brcb(rstd_, sRed_, static_cast<uint8_t>(CeilDivU(rCur, FLOAT_C0_SIZE)), BrcbRepeatParams{1U, 8U});
    }

    // ---------------------------------------------------------------
    // 3. wsMix 升序合并
    // ---------------------------------------------------------------
    __aicore__ inline void MergeMix(uint32_t tStart, uint32_t rCur)
    {
        const uint32_t numK = tiling_->cubeBlockDimK;
        for (uint32_t kb = 0U; kb < numK; ++kb) {
            LocalTensor<float> uDst = (kb == 0U) ? u_ : uvStg_;
            LocalTensor<float> vDst = (kb == 0U) ? v_ : vStg_;
            LocalTensor<float> gDst = (kb == 0U) ? g_ : gStg_;
            GlobalTensor<float> src = mixGm_[static_cast<int64_t>(kb) * static_cast<int64_t>(mixStride_) +
                static_cast<int64_t>(tStart) * MIX_HC_ALIGN];
            MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
            const uint32_t srcGapUv = (MIX_HC_ALIGN - HC_MULT) * static_cast<uint32_t>(sizeof(float));
            // 4 元素 = 16 B block 的批量搬运：UB 侧每 block 步进 RoundUp32(16) = 32 B，
            // 恰为 u_/v_ 的 [t][8] 行距（门控原型已实测）
            DataCopyPad(uDst, src, DataCopyExtParams{static_cast<uint16_t>(rCur),
                HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            DataCopyPad(vDst, src[static_cast<int64_t>(HC_MULT)], DataCopyExtParams{static_cast<uint16_t>(rCur),
                HC_MULT * static_cast<uint32_t>(sizeof(float)), srcGapUv, 0U, 0U},
                DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            // 注（P5 实测）：改为一次多行搬运（blockLen 64 B + dstStride 2 block）会让
            // combOut 出现 bad=3157/8192（mid）——本平台 UB 侧带 dstGap 的多行 DataCopyPad
            // 在该布局下不可靠，故保留逐行搬运（rCur 次小搬运由同一 MTE2_V 等待覆盖，
            // 实测不是瓶颈）。
            for (uint32_t rr = 0U; rr < rCur; ++rr) {
                DataCopyPad(gDst[rr * HC_MULT * FLOAT_C0_SIZE],
                    src[static_cast<int64_t>(rr) * MIX_HC_ALIGN + 2 * HC_MULT],
                    DataCopyExtParams{HC_MULT, HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0.0F});
            }
            MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
            if (kb > 0U) {
                Add(u_, u_, uvStg_, static_cast<int32_t>(rCur * FLOAT_C0_SIZE));
                Add(v_, v_, vStg_, static_cast<int32_t>(rCur * FLOAT_C0_SIZE));
                Add(g_, g_, gStg_, static_cast<int32_t>(HC_MULT * rCur * FLOAT_C0_SIZE));
            }
        }
    }

    // ---------------------------------------------------------------
    // 4. rstd 缩放 + postOut / pre / comb 门控
    // ---------------------------------------------------------------
    __aicore__ inline void GatePass(uint32_t rCur)
    {
        const uint8_t rep = static_cast<uint8_t>(rCur);
        Mul(u_, u_, rstd_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 1U});
        Mul(v_, v_, rstd_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 1U});
        for (uint32_t i = 0U; i < HC_MULT; ++i) {
            Mul(g_[i * FLOAT_C0_SIZE], g_[i * FLOAT_C0_SIZE], rstd_, static_cast<uint64_t>(HC_MULT), rep,
                BinaryRepeatParams{1U, 1U, 1U, HC_MULT, HC_MULT, 1U});
        }

        // postOut = 2 * sigmoid(v * hcScale[1] + hcBase[4:8])，不加 hcEps
        Muls(po_, v_, scaleV_, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Add(po_, po_, betaV_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 0U});
        Muls(po_, po_, -1.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Exp(po_, po_, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Adds(po_, po_, 1.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Div(po_, ones_, po_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 0U, 0U, 1U, 0U, 1U});
        Muls(po_, po_, 2.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});

        // pre = sigmoid(u * hcScale[0] + hcBase[0:4]) + hcEps
        Muls(pre_, u_, scaleU_, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Add(pre_, pre_, betaU_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 0U});
        Muls(pre_, pre_, -1.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Exp(pre_, pre_, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Adds(pre_, pre_, 1.0F, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        Div(pre_, ones_, pre_, static_cast<uint64_t>(HC_MULT), rep, BinaryRepeatParams{1U, 0U, 0U, 1U, 0U, 1U});
        Adds(pre_, pre_, tiling_->hcEps, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});

        // C = g * hcScale[2] + betaC
        for (uint32_t i = 0U; i < HC_MULT; ++i) {
            Muls(g_[i * FLOAT_C0_SIZE], g_[i * FLOAT_C0_SIZE], scaleG_, static_cast<uint64_t>(HC_MULT), rep,
                UnaryRepeatParams{1U, 1U, HC_MULT, HC_MULT});
            Add(g_[i * FLOAT_C0_SIZE], g_[i * FLOAT_C0_SIZE], betaC_[(2U + i) * FLOAT_C0_SIZE], static_cast<uint64_t>(HC_MULT),
                rep, BinaryRepeatParams{1U, 1U, 1U, HC_MULT, HC_MULT, 0U});
        }

        // y 的标量广播表：bPre[t*64 + i*8] 为 pre[t][i] 的 8 lane 广播块
        for (uint32_t rr = 0U; rr < rCur; ++rr) {
            Brcb(bPre_[rr * HC_MULT * FLOAT_C0_SIZE * 2U], pre_[rr * FLOAT_C0_SIZE], 1U, BrcbRepeatParams{1U, 8U});
        }
    }

    // ---------------------------------------------------------------
    // 5. 跨 token 批量 Sinkhorn
    // ---------------------------------------------------------------
    __aicore__ inline void Sinkhorn(uint32_t rCur, int64_t iters)
    {
        const uint8_t rep4 = static_cast<uint8_t>(HC_MULT * rCur);
        const uint32_t cnt4 = HC_MULT * rCur;

        // P7：链内均为 PIPE_V 上的直接数据依赖（同流水按序执行），显式 PipeBarrier 冗余；
        // 编译器 --cce-auto-sync 会按数据依赖插入所需 V-V 同步。去掉逐 op 屏障以缩短
        // 20 次迭代的依赖链。
        WholeReduceMax(scal_, g_, static_cast<int32_t>(HC_MULT), static_cast<int32_t>(cnt4), 1, 1, 1,
            ReduceOrder::ORDER_ONLY_VALUE);
        Brcb(b4r_, scal_, static_cast<uint8_t>(CeilDivU(cnt4, FLOAT_C0_SIZE)), BrcbRepeatParams{1U, 8U});
        Sub(g_, g_, b4r_, static_cast<uint64_t>(HC_MULT), rep4, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 1U});
        Exp(g_, g_, static_cast<int32_t>(HC_MULT * rCur * FLOAT_C0_SIZE));
        RowNormalize(rCur, false);
        Adds(g_, g_, tiling_->hcEps, static_cast<uint64_t>(HC_MULT), rep4, UnaryRepeatParams{1U, 1U, 1U, 1U});
        ColNormalize(rCur);
        for (int64_t it = 0; it < iters - 1; ++it) {
            RowNormalize(rCur, true);
            ColNormalize(rCur);
        }
    }

    __aicore__ inline void RowNormalize(uint32_t rCur, bool addEps)
    {
        const uint8_t rep4 = static_cast<uint8_t>(HC_MULT * rCur);
        const uint32_t cnt4 = HC_MULT * rCur;
        WholeReduceSum(scal_, g_, static_cast<int32_t>(HC_MULT), static_cast<int32_t>(cnt4), 1, 1, 1);
        if (addEps) {
            Adds(scal_, scal_, tiling_->hcEps, static_cast<int32_t>(cnt4));
        }
        Brcb(b4r_, scal_, static_cast<uint8_t>(CeilDivU(cnt4, FLOAT_C0_SIZE)), BrcbRepeatParams{1U, 8U});
        Div(g_, g_, b4r_, static_cast<uint64_t>(HC_MULT), rep4, BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 1U});
    }

    __aicore__ inline void ColNormalize(uint32_t rCur)
    {
        const uint8_t rep = static_cast<uint8_t>(rCur);
        // P7：列和改为两两归并（a=g0+g1, b=g2+g3, col=a+b），把关键路径由 4 级降到 2 级；
        // b4r_ 在本阶段空闲（上一轮 Div 已消费、下一轮 RowNormalize 的 Brcb 才重写）故作临时。
        Add(b4r_, g_, g_[FLOAT_C0_SIZE], static_cast<uint64_t>(HC_MULT), rep,
            BinaryRepeatParams{1U, 1U, 1U, 1U, HC_MULT, HC_MULT});
        Add(col_, g_[2 * FLOAT_C0_SIZE], g_[3 * FLOAT_C0_SIZE], static_cast<uint64_t>(HC_MULT), rep,
            BinaryRepeatParams{1U, 1U, 1U, 1U, HC_MULT, HC_MULT});
        Add(col_, col_, b4r_, static_cast<uint64_t>(HC_MULT), rep,
            BinaryRepeatParams{1U, 1U, 1U, 1U, 1U, 1U});
        Adds(col_, col_, tiling_->hcEps, static_cast<uint64_t>(HC_MULT), rep, UnaryRepeatParams{1U, 1U, 1U, 1U});
        for (uint32_t i = 0U; i < HC_MULT; ++i) {
            Div(g_[i * FLOAT_C0_SIZE], g_[i * FLOAT_C0_SIZE], col_, static_cast<uint64_t>(HC_MULT), rep,
                BinaryRepeatParams{1U, 1U, 1U, HC_MULT, HC_MULT, 1U});
        }
    }

    // ---------------------------------------------------------------
    // 6. postOut / combOut 写出
    // ---------------------------------------------------------------
    __aicore__ inline void WriteOutputs(uint32_t tStart, uint32_t rCur, bool isLastBatch)
    {
        MegaSyncNow<HardEvent::V_MTE3>(EV_V_MTE3);
        DataCopyPad(postOutGm_[static_cast<int64_t>(tStart) * HC_MULT], po_,
            DataCopyExtParams{static_cast<uint16_t>(rCur), HC_MULT * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
        DataCopyPad(combOutGm_[static_cast<int64_t>(tStart) * HC_MULT * HC_MULT], g_,
            DataCopyExtParams{static_cast<uint16_t>(HC_MULT * rCur), HC_MULT * static_cast<uint32_t>(sizeof(float)),
                0U, 0U, 0U});
        // MTE3_V 的 Set+Wait 已保证两次出搬完成；下一 batch 的 MTE2 写 u_/v_/g_ 在其后
        // 发射即可，无需再补 MTE3_MTE2（P7 去掉冗余同步）。
        // 本批是最后一批时，之后没有任何 V 计算会覆盖 po_/g_，无需在此等待 MTE3 完成；
        // 内核退出由硬件排空 MTE3（标准写回模式）。
        if (!isLastBatch) {
            MegaSyncNow<HardEvent::MTE3_V>(EV_MTE3_V);
        }
    }

    // ---------------------------------------------------------------
    // 7. y[t,d] = sum_i pre[t,i] * h[t,i,d]
    //
    // UB->GM 的 UB 侧步进 = RoundUp32(blockLen) + srcStride，故 srcStride 必须取
    // df_*sizeof(T) - RoundUp32(dLen*sizeof(T))（dLen = df_ 时为 0）。
    // P2（仅快路）：① 一个 dc 分块的 4 路 hc 行改为 4 次异步搬入 + 一次等齐，
    //   把每 dc 的阻塞式 DMA 同步从 4 组（V_MTE2/MTE2_V 各 4 次）降到 1 组；
    // ② y 出搬改双缓冲（yOut 奇偶两份 + 独立事件号），不再在每次出搬前等待上一次完成。
    // ---------------------------------------------------------------
    // y 的单个 64 列切片累加（i=0 直接写入 y32，i>0 用 MulAddDst 单次舍入累加）
    //
    // P3：i>0 由「Mul(h*pre) → Add(y+=temp)」两条（两次舍入 + 中间 V 屏障）改为一条
    // MulAddDst（一次舍入）。每 4 行切片的向量指令数由 7 条降到 4 条，且不再改写 h32_
    // （原实现把 h32_ 当临时缓冲，迫使每条 Mul/Add 之间插 PipeBarrier 防 WAR）。
    // 数值差异：y 的 FP32 累加少一次舍入（≤1 ulp），CAST_RINT 到 BF16 后绝大多数元素
    // 位级不变；由 3.1 ST 全量与边界 float64 golden 复核。
    __aicore__ inline void AccumYSlice(uint32_t off, uint32_t cnt, uint32_t i, uint32_t rCur,
        uint32_t srcRepY, uint32_t srcRepH)
    {
        if (i == 0U) {
            Mul(y32_[off], h32_[off], bPre_[static_cast<int64_t>(i) * FLOAT_C0_SIZE], static_cast<uint64_t>(cnt),
                static_cast<uint8_t>(rCur),
                BinaryRepeatParams{1U, 1U, 0U, static_cast<uint8_t>(srcRepY),
                    static_cast<uint8_t>(srcRepH), 8U});
        } else {
            MulAddDst(y32_[off], h32_[off], bPre_[static_cast<int64_t>(i) * FLOAT_C0_SIZE],
                static_cast<uint64_t>(cnt), static_cast<uint8_t>(rCur),
                BinaryRepeatParams{1U, 1U, 0U, static_cast<uint8_t>(srcRepY),
                    static_cast<uint8_t>(srcRepH), 8U});
        }
    }

    // y 行写出（UB->GM）
    // ⚠ UB->GM 的批量搬运在 blockLen < 32 B（行内不足一个 block）时不可靠：实测只有首个 row
    //   落到 GM，其余 row 被丢弃（L1_367/L1_417：d=33/65 且 s>=49 时 y 的最后一个 d 元素
    //   从第 2 行起为脏值）。此时退回逐行搬运（迭代一已验证路径）。
    __aicore__ inline void WriteYRows(uint32_t tStart, uint32_t rCur, uint32_t dLo, uint32_t dLen,
        uint32_t dLenBytes, LocalTensor<T> yOutP)
    {
        const uint32_t d = tiling_->d;
        if (dLenBytes >= BLOCK_BYTES) {
            // 注：本平台（CANN 9.1.0 / DAV_2201）UB->GM 的 srcStride 实测按字节解释：
            // d=1536（尾块 dLen=512、gap=1024 B）边界用例的 y 全部列 bad=0；若按 32 B block
            // 解释，rCur>=2 时会从 UB 之外读取。ISSUE-011 #5 记录了与官方文档口径的差异。
            DataCopyPad(yGm_[static_cast<int64_t>(tStart) * d + static_cast<int64_t>(dLo)], yOutP,
                DataCopyExtParams{static_cast<uint16_t>(rCur), dLenBytes,
                    static_cast<uint32_t>(df_ * sizeof(T)) - RoundUp32Of(dLenBytes),
                    (d - dLen) * static_cast<uint32_t>(sizeof(T)), 0U});
        } else {
            for (uint32_t rr = 0U; rr < rCur; ++rr) {
                DataCopyPad(yGm_[static_cast<int64_t>(tStart + rr) * d + static_cast<int64_t>(dLo)],
                    yOutP[rr * df_], DataCopyExtParams{1U, dLenBytes, 0U, 0U, 0U});
            }
        }
    }

    // P7：把 dc=0 的 4 路 h 搬入提前到 Sinkhorn 之前发射（hIn_ 仅 YPass 使用，与 Sinkhorn 的
    // 缓冲无交集），Sinkhorn 的依赖链用于掩盖这组 MTE2 的延迟；YPass 内 dc=0 只做一次等齐。
    __aicore__ inline void PrefetchYRows(uint32_t tStart, uint32_t rCur, bool isFirstBatch)
    {
        const uint32_t d = tiling_->d;
        const uint32_t dLen = MinU(df_, d);
        const uint32_t inPitch = RoundUp16(dLen);
        // 首批时 hIn_ 在本 kernel 内尚无 V 读者，跳过 V_MTE2 的 WAR 同步。
        if (!isFirstBatch) {
            MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
        }
        for (uint32_t i = 0U; i < HC_MULT; ++i) {
            CopyHRows(tStart, rCur, i, 0U, dLen, i * rCur * inPitch);
        }
    }

    __aicore__ inline void YPass(uint32_t tStart, uint32_t rCur, bool yPrefetched, bool isFirstBatch)
    {
        const uint32_t d = tiling_->d;
        const uint32_t srcRepY = df_ / FLOAT_C0_SIZE;
        const uint32_t dcNum = tiling_->dChunkLoop;
        for (uint32_t dc = 0U; dc < dcNum; ++dc) {
            const uint32_t dLo = dc * df_;
            const uint32_t dLen = MinU(df_, d - dLo);
            const uint32_t inPitch = RoundUp16(dLen);
            const uint32_t srcRepH = inPitch / FLOAT_C0_SIZE;
            const uint32_t dLenBytes = dLen * static_cast<uint32_t>(sizeof(T));
            if (fastH_) {
                // P2：本 dc 分块的 4 路 hc 行先各自异步搬入（互不等待，目标为 hIn 内 4 段
                // 紧凑区 [i][t][inPitch]），随后一次等齐；阻塞式 DMA 同步由 4 组降到 1 组。
                // P7：dc=0 且已预取时跳过搬入，只等齐。
                if (!(yPrefetched && (dc == 0U))) {
                    MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
                    for (uint32_t i = 0U; i < HC_MULT; ++i) {
                        CopyHRows(tStart, rCur, i, dLo, dLen, i * rCur * inPitch);
                    }
                }
                MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
                for (uint32_t i = 0U; i < HC_MULT; ++i) {
                    Cast(h32_, hIn_[static_cast<int64_t>(i * rCur * inPitch)], RoundMode::CAST_NONE,
                        static_cast<int32_t>(rCur * inPitch));
                    for (uint32_t off = 0U; off < dLen; off += 64U) {
                        AccumYSlice(off, MinU(64U, dLen - off), i, rCur, srcRepY, srcRepH);
                    }
                }
            } else {
                for (uint32_t i = 0U; i < HC_MULT; ++i) {
                    MegaSyncNow<HardEvent::V_MTE2>(EV_V_MTE2);
                    CopyHRows(tStart, rCur, i, dLo, dLen);
                    MegaSyncNow<HardEvent::MTE2_V>(EV_MTE2_V);
                    Cast(h32_, hIn_, RoundMode::CAST_NONE, static_cast<int32_t>(rCur * inPitch));
                    for (uint32_t off = 0U; off < dLen; off += 64U) {
                        AccumYSlice(off, MinU(64U, dLen - off), i, rCur, srcRepY, srcRepH);
                    }
                }
            }
            // y 出搬：单缓冲逐 dc 阻塞（两条路径一致）。双缓冲需多占 2 B/(R*Df) 的 UB，
            // 实测会把 mid 的 Df 从 512 压到 256，出搬块长减半的损失大于省下的等待，故不采用。
            // 首批 dc=0 时 yOut_ 尚无 MTE3 读者（上一批次的读已在上一批结束前完成），
            // 跳过这次 MTE3_V 的 WAR 同步；其余情况保持。
            if (!(isFirstBatch && (dc == 0U))) {
                MegaSyncNow<HardEvent::MTE3_V>(EV_MTE3_V);
            }
            Cast(yOut_, y32_, RoundMode::CAST_RINT, static_cast<int32_t>(rCur * df_));
            MegaSyncNow<HardEvent::V_MTE3>(EV_V_MTE3);
            WriteYRows(tStart, rCur, dLo, dLen, dLenBytes, yOut_);
        }
    }

    __aicore__ inline uint32_t RoundUp32Of(uint32_t value)
    {
        return CeilAlignU(value, BLOCK_BYTES);
    }

    const MegaMhcTilingData* tiling_ = nullptr;
    uint32_t r_ = 1U;
    uint32_t df_ = ROW_ALIGN;
    uint32_t k_ = 0U;
    bool fastH_ = false; // T 为 16 bit（BF16 快路）：hIn 按 4 路 hc 行合并缓冲
    bool preAicDone_ = false; // P7：本批 sq/rstd 已在 AIC 信用等待前完成
    uint32_t mixStride_ = 0U;
    float scaleU_ = 0.0F;
    float scaleV_ = 0.0F;
    float scaleG_ = 0.0F;

    GlobalTensor<T> hGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> postOutGm_;
    GlobalTensor<float> combOutGm_;
    GlobalTensor<float> mixGm_;
    GlobalTensor<float> sqGm_; // 快路每 token 平方和（wsSquareSum 段，紧凑布局）

    TBuf<TPosition::VECCALC> hInBuf_;
    TBuf<TPosition::VECCALC> h32Buf_;
    TBuf<TPosition::VECCALC> y32Buf_;
    TBuf<TPosition::VECCALC> yOutBuf_;
    TBuf<TPosition::VECCALC> sPartBuf_;
    TBuf<TPosition::VECCALC> sRedBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> uBuf_;
    TBuf<TPosition::VECCALC> vBuf_;
    TBuf<TPosition::VECCALC> gBuf_;
    TBuf<TPosition::VECCALC> uvStgBuf_;
    TBuf<TPosition::VECCALC> vStgBuf_;
    TBuf<TPosition::VECCALC> gStgBuf_;
    TBuf<TPosition::VECCALC> preBuf_;
    TBuf<TPosition::VECCALC> poBuf_;
    TBuf<TPosition::VECCALC> bPreBuf_;
    TBuf<TPosition::VECCALC> colBuf_;
    TBuf<TPosition::VECCALC> scalBuf_;
    TBuf<TPosition::VECCALC> b4rBuf_;
    TBuf<TPosition::VECCALC> onesBuf_;
    TBuf<TPosition::VECCALC> hcScaleBuf_;
    TBuf<TPosition::VECCALC> betaCBuf_;

    LocalTensor<T> hIn_;
    LocalTensor<float> h32_;
    LocalTensor<float> y32_;
    LocalTensor<T> yOut_;
    LocalTensor<float> sPart_;
    LocalTensor<float> sRed_;
    LocalTensor<float> rstd_;
    LocalTensor<float> u_;
    LocalTensor<float> v_;
    LocalTensor<float> g_;
    LocalTensor<float> uvStg_;
    LocalTensor<float> vStg_;
    LocalTensor<float> gStg_;
    LocalTensor<float> pre_;
    LocalTensor<float> po_;
    LocalTensor<float> bPre_;
    LocalTensor<float> col_;
    LocalTensor<float> scal_;
    LocalTensor<float> b4r_;
    LocalTensor<float> ones_;
    LocalTensor<float> hcScale_;
    LocalTensor<float> betaU_;
    LocalTensor<float> betaV_;
    LocalTensor<float> betaC_;
};

} // namespace MegaMhc

#endif // __MEGA_MHC_HC_PRE_VECTOR_H__
