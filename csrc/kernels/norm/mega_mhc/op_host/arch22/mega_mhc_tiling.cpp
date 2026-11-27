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
 * \file mega_mhc_tiling.cpp
 * \brief MegaMhc host tiling（arch22 / DAV_2201）
 *
 * 从 OpsGen mega_mhc（P7）移植；数值逻辑、分支阈值与 workspace 口径未改动。
 * 仅做 FlashInfer op-package 适配：Tiling 入口改名 TilingMegaMhc、TilingData 改用
 * BEGIN_TILING_DATA_DEF 注册、通过 FI_IMPL_TILING 绑定 FI_PACKAGE_OP_TYPE。
 *
 * 执行顺序：平台查询 -> shape/dtype 读取与校验 -> 属性校验 -> 空 tensor 分支 ->
 *           A/B/C 三阶段 tiling 求解 -> TilingKey -> workspace -> 序列化。
 *
 * 两条阶段 A/B 路径（tiling->stageABf16）：
 *   - 快路（k % 32 == 0）：阶段 A 写 BF16 h、Cube 直接读 h；mDim = aicNum、kDimNum = 1，
 *     每 AIC 独占 bs/aicNum 行；阶段 A 的 UB 精确模型 66*dA + 1728（P0：输入/输出双缓冲）。
 *   - 兼容路径：阶段 A 写 FP32 wsHq staging；沿用迭代一的分核与 UB 模型（max(48*dSegMax+4768,
 *     40*Align16(dSegMax)+4960)）。
 * 阶段 C 两条路径共用：UB 精确模型 perRdf*R*Df + 1008*R + 512*ceil(R/8) + 256*ceil(R/2) + 1280
 * （perRdf：快路 18、兼容路径 16），优先保 R = cRowsPerCore（<= 63），再取不超过预算的最大 2 的幂 Df。
 *
 * 资源域约束（实现约束，非 spec 合法域）：
 *   - k = 4d <= 65535（Nd2NzParams.srcDValue 在 2201 为 uint16_t）
 *   - 用户区 workspace <= 224 MB（234,881,024 B），据此自然收敛出 bs 的可用上限
 */

#include <cstdint>

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "mega_mhc_tiling.h"
#include "../../op_kernel/arch22/mega_mhc_tiling_key.h"

namespace optiling {

namespace {

constexpr uint32_t HC_MULT = 4U;
constexpr uint32_t HC_MULT_ALIGN = 8U;
constexpr uint32_t MIX_HC = 24U;
constexpr uint32_t MIX_HC_ALIGN = 128U;
constexpr uint32_t BLOCK_CUBE = 16U;
constexpr uint32_t SQUARE_SUM_SIZE = 16U;
constexpr uint32_t A_L1_SIZE = 128U * 256U; // 单个 L1 buffer 的元素上限（128 KiB / sizeof(dtype)）
constexpr uint32_t A_L1_BYTES = 128U * 1024U;

constexpr uint32_t PARTITION = 0U;
constexpr int64_t TYPE_SIZE_FP32 = 4;
constexpr int64_t TYPE_SIZE_BF16 = 2;
constexpr uint64_t UB_SYS_RESERVED = 8192UL;
constexpr uint64_t WS_ALIGN_BYTES = 512UL;
constexpr uint64_t WS_LIMIT_BYTES = 224UL * 1024UL * 1024UL; // 234,881,024 B（用户区）
constexpr uint64_t WS_HQ_LIMIT_BYTES = 48UL * 1024UL * 1024UL;
constexpr uint32_t K_CHUNK_SIZE_DEFAULT = 1024U;
constexpr uint32_t K_CHUNK_SIZE_MIN = 128U;
constexpr uint32_t K_CHUNK_STEP = 32U;
constexpr uint32_t M_L1_MAX = 256U;
constexpr uint32_t K_L1_MAX = 1024U;
constexpr uint32_t K_MAX_RESOURCE_DOMAIN = 65535U;
// P4-1 快路 M 子 tile 切分：每核 token 数据此门限才启用。P4-1/P4-2 为 32（仅 prod 命中）；
// P5 起放宽到 16（Cube 提速后 mid 的 B 重载被 AIC 余量吸收，mid 命中流式收益 −7%）。
constexpr uint32_t FAST_M_SPLIT_MIN_ROWS = 16U;

// 兼容路径阶段 A（mega_mhc_hc_post.h）的 UB 模型：设计式与实测式取大
constexpr uint32_t STAGE_A_FIXED_BYTES = 4768U;
constexpr uint32_t STAGE_A_PER_ELEM_BYTES = 48U;
constexpr uint32_t STAGE_A_FIXED_BYTES_ACT = 4960U;   // 实现实测固定项
constexpr uint32_t STAGE_A_PER_ELEM_BYTES_ACT = 40U;  // 实现实测线性项
// 快路阶段 A（mega_mhc_hc_post_fast.h）的 UB 精确模型：66*dA + 1728
//   线性项（按 dA 计）：inX0 2 + inX1 2 + inR0 8 + inR1 8 + xCast 4 + resCast 4 + outAcc 16
//                      + tmp 4 + outBf 双 slot 16 + 序言 hi/lo 复用缓冲 2 = 66
//   固定项（实现 1632，模型留 96 B 余量）：postRow 32 + combRow 64 + postBrcb 256
//          + combBrcb 512 + 平方和 64 路累加器 256 + 平方和标量组 512 = 1632 ≤ 1728
constexpr uint32_t STAGE_A_FAST_PER_ELEM_BYTES = 66U;
constexpr uint32_t STAGE_A_FAST_FIXED_BYTES = 1728U;
// P0：快路阶段 A 的 d 分块上限由 512 提升到 1024。
//   阶段 A 是**指令发射/延迟受限**（每个 chunk 固定 ~53 条向量指令，与 rep 数近似无关），
//   分块加倍把每个 chunk 覆盖的元素数翻倍，等价于把逐元素指令开销减半；实测证据：
//   P0 首轮（dA=512，阶段 A 无屏障、57 指令/chunk，prod 344 chunk/核）A/B 相 0.5189 ms，
//   与 P1 的 0.5156 ms 持平，而 Cube（含 wsMix 写出约 40 µs）远小于阶段 A，
//   故多 M tile 握手对 prod 无收益、对 mid/small 有额外开销（已回滚为单 tile）。
//   代价：stageCAvail 由 156,448 降到 118,720 B，prod 阶段 C 参数从 R=32/Df=256
//   回落到更小的 R（Df 仍为 256），由 Df 不降档保证阶段 C 主要成本不变。
constexpr uint32_t FAST_D_SEG_MAX = 1024U;  // 快路阶段 A 的 d 分块上限
constexpr uint32_t FAST_D_ALIGN = 64U;     // 快路 d 分块必须是 64 的整数倍（mask=64 不跨行）
constexpr uint32_t STAGE_A_UB_MARGIN_BYTES = 128U;
// P5 实测：dA 1024→2048（仅 d=2048 类 shape）对 fused 设备时间无收益（阶段 A 是 UB
// 带宽受限而非指令数受限），已回退；保留 FAST_D_SEG_MAX=1024。

// 阶段 C（mega_mhc_hc_pre_vector.h）的 UB 精确模型
//   P2 起每 (R*Df) 元素的线性项按阶段 A/B 路径区分（与 InitBuffer 逐项一致）：
//     快路（BF16，hIn 4 路合并、yOut 单缓冲）：
//        hIn 2×4 = 8 + h32 4 + y32 4 + yOut 2 = 2  -> 18
//     兼容路径（FP32，hIn/yOut 各 1 份）：
//        hIn 4 + h32 4 + y32 4 + yOut 4 = 16
constexpr uint32_t STAGE_C_PER_RDF_BYTES_FAST = 18U;
constexpr uint32_t STAGE_C_PER_RDF_BYTES_COMPAT = 16U;
constexpr uint32_t STAGE_C_PER_R_BYTES = 1008U;
constexpr uint32_t STAGE_C_FIXED_BYTES = 1280U;
constexpr uint32_t FLOAT_C0 = 8U; // FP32 32 B block 的元素数（Brcb 批量读的 lane 数）
constexpr uint32_t STAGE_C_MAX_ROWS = 63U; // 4*R 需放进 uint8 的 repeat 数（4*63 = 252）
constexpr uint32_t STAGE_C_DF_MAX = 1024U;
constexpr uint32_t STAGE_C_DF_MIN = 16U;
// fast 路径的 Df 设计档：优先 1024 / 256（prod 命中 256、mid 命中 1024、small 命中 512），
// 融合后 UB 不足时按门控报告 §7 的降级档退到 r=24/df=512 或 r=32/df=256
// （穿刺实测投影 0.83× / 0.87× 目标；更小的 df 或更小的 R 只作为最后兜底）
constexpr uint32_t STAGE_C_DF_PREF_MIN = 256U;
constexpr uint32_t STAGE_C_FB_COUNT = 2U;
constexpr uint32_t STAGE_C_FB_ROWS[STAGE_C_FB_COUNT] = {24U, 32U};
constexpr uint32_t STAGE_C_FB_DF[STAGE_C_FB_COUNT] = {512U, 256U};
constexpr uint32_t ROW_ALIGN = 16U;

inline uint64_t AlignUpBytes(uint64_t value, uint64_t align)
{
    return (value + align - 1UL) / align * align;
}

inline uint32_t CeilDivU32(uint32_t a, uint32_t b)
{
    return (b == 0U) ? 0U : ((a + b - 1U) / b);
}

inline uint32_t FloorAlignU32(uint32_t a, uint32_t b)
{
    return (b == 0U) ? 0U : ((a / b) * b);
}

inline uint32_t RoundUpU32(uint32_t a, uint32_t b)
{
    return CeilDivU32(a, b) * b;
}

inline uint32_t MinU32(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

inline bool IsPowerOfTwo(uint32_t value)
{
    return (value != 0U) && ((value & (value - 1U)) == 0U);
}

// 阶段 A 的 UB 预算（兼容路径）：设计式 48*dSegMax + 4768 与本实现实测式 40*Align16(dSegMax) + 4960 取大
inline uint64_t StageABytes(uint32_t dSegMax)
{
    const uint64_t designBytes = static_cast<uint64_t>(STAGE_A_PER_ELEM_BYTES) * dSegMax + STAGE_A_FIXED_BYTES;
    const uint32_t dSegMaxAl = (RoundUpU32(dSegMax, ROW_ALIGN) < ROW_ALIGN) ? ROW_ALIGN : RoundUpU32(dSegMax,
        ROW_ALIGN);
    const uint64_t implBytes = static_cast<uint64_t>(STAGE_A_PER_ELEM_BYTES_ACT) * dSegMaxAl +
        STAGE_A_FIXED_BYTES_ACT;
    return (designBytes > implBytes) ? designBytes : implBytes;
}

// 阶段 C 的 UB 精确模型（与 mega_mhc_hc_pre_vector.h 的 InitBuffer 逐项一致）
inline uint64_t StageCBytes(uint32_t r, uint32_t df, bool bf16)
{
    const uint32_t perRdf = bf16 ? STAGE_C_PER_RDF_BYTES_FAST : STAGE_C_PER_RDF_BYTES_COMPAT;
    const uint64_t linear = static_cast<uint64_t>(perRdf) * r * df;
    const uint64_t perR = static_cast<uint64_t>(STAGE_C_PER_R_BYTES) * r;
    const uint64_t sRedRstd = static_cast<uint64_t>(2U) * 256U * CeilDivU32(r, 8U); // sRed + rstd 各 64*ceil(r/8)
    const uint64_t b4r = static_cast<uint64_t>(256U) * CeilDivU32(r, 2U);           // 64*ceil(4r/8) 个 float
    // scal 按 Brcb 的 src 长度约束取 8*ceil(4r/8)：奇数 r 比 4r 多 4 个 float（16 B）
    const uint64_t scalPad = ((r * HC_MULT) % FLOAT_C0 != 0U) ? 16ULL : 0ULL;
    return linear + perR + sRedRstd + b4r + scalPad + STAGE_C_FIXED_BYTES;
}

struct StageBTiling {
    uint32_t cubeBlockDimM = 0U;
    uint32_t cubeBlockDimK = 0U;
    uint32_t kDimNum = 0U;
    uint32_t multCoreSplitMSize = 0U;
    uint32_t splitKSize = 0U;
    uint32_t mL1Size = 0U;
    uint32_t kL1Size = 0U;
    uint32_t kChunkSize = 0U;
    uint32_t kStagingPitch = 0U;
    uint32_t dSegMax = 0U;
    uint32_t aivProdBlocks = 0U;
    bool mSplit = false; // P4-1 快路 M 子 tile 切分是否启用（仅日志/诊断，不进入 TilingData）
};

// 兼容路径：求解阶段 B 的分块（依赖 cubeBlockDimM 的候选值）
inline void SolveStageB(uint32_t bs, uint32_t k, uint32_t aicNum, uint32_t mDim, StageBTiling& out)
{
    out.cubeBlockDimM = mDim;
    out.multCoreSplitMSize = RoundUpU32(CeilDivU32(bs, mDim), ROW_ALIGN);
    out.kDimNum = (aicNum / mDim > 1U) ? (aicNum / mDim) : 1U;
    out.splitKSize = RoundUpU32(CeilDivU32(k, out.kDimNum), 256U);
    out.cubeBlockDimK = CeilDivU32(k, out.splitKSize);
    out.mL1Size = MinU32(out.multCoreSplitMSize, M_L1_MAX);
    const uint32_t kL1Cap = MinU32(A_L1_SIZE / out.mL1Size, K_L1_MAX);
    out.kL1Size = FloorAlignU32(kL1Cap, 128U);
    out.kChunkSize = K_CHUNK_SIZE_DEFAULT;
    // kStagingPitch 进入 wsHq 容量式（DESIGN §3.9.3），必须在 workspace 求解前按默认 kChunkSize 定值；
    // 阶段 A 若下调 kChunkSize 只会减小 pitch，故此处取值是 wsHq 的安全上界
    out.kStagingPitch = RoundUpU32(((k < out.kChunkSize) ? k : out.kChunkSize), 128U);
    out.dSegMax = k;
}

// 快路阶段 A 的 d 分块（tiling->dSegMax）：min(d, FAST_D_SEG_MAX=1024) 上取 64 的整数倍，限制在 [64, 1024]
inline uint32_t FastDSeg(uint32_t d)
{
    uint32_t dSeg = RoundUpU32(MinU32(d, FAST_D_SEG_MAX), FAST_D_ALIGN);
    if (dSeg < FAST_D_ALIGN) {
        dSeg = FAST_D_ALIGN;
    }
    // FAST_D_SEG_MAX 为 64 的整数倍，RoundUp 后不会超过该上限，无需再钳位
    return dSeg;
}

// 快路：mDim = aicNum、kDimNum = 1、A 槽按 BF16 的 128 KiB 容量求解；dA 走 66*dA+1728 精确模型
//
// M 子 tile 切分（P4-1，仅 A/B 侧；穿刺 stagec_stream_20261121 §3.3）：
//   对“每核恰好 1 个 M tile”的 prod-like 快路 shape，把 mL1Size 减半为 ceil(rows/2)，
//   令配对 AIC 更早开始消费本核前半行，减少 AIV 等 9 号信用的尾部；同时按减半后的
//   mL1Size 重算 kL1Size（A 槽容量式不变）。prod（bs=2048, d=4096）实测 A/B 相
//   0.401570 → 0.377760 ms（−5.9%，逐位一致）。
//   生效条件（静态近似穿刺 §5.1 的四条）：
//     - 快路（本函数即快路）；
//     - 生产者 AIV 覆盖全部 AIV（2*cubeBlockDimM*cubeBlockDimK == aivNum，910B2 上 48）；
//     - 32 <= multCoreSplitMSize <= M_L1_MAX（每核 token 数）：下界保证每个 sub-tile
//       至少 16 行（= 穿刺的 32 门限），生产 harness 中仅 prod（86）命中，mid（22）/
//       small（3）走原单 tile 路径；上界表示当前本来就只有一个 M tile，只把它一分为二，
//       多 tile 形状与 workspace 资源域（bs <= 320,398 的 224 MB 口径）保持不变。
//     - “AIC busy < 0.6 * AIV active”无法在 host 侧测得；在上述静态门限下，harness 的
//       三 shape 中只有 prod 命中（等价于穿刺建议的 shape 白名单）。P0 曾因对 mid/small
//       也切分而回滚；本条件保证 mid/small 不上该路径。
//   回滚方式：删除本分支即回到 mL1Size = min(rows, 256) 的单 tile 行为。
inline void SolveStageBFast(uint32_t bs, uint32_t k, uint32_t aicNum, uint32_t aivNum, uint32_t typeBytes,
    StageBTiling& out)
{
    out.cubeBlockDimM = aicNum;
    out.multCoreSplitMSize = CeilDivU32(bs, aicNum); // 快路按 token 流式，无需 16 对齐
    out.kDimNum = 1U;
    out.splitKSize = RoundUpU32(k, 256U);
    out.cubeBlockDimK = CeilDivU32(k, out.splitKSize);
    const uint32_t mRows = MinU32(out.multCoreSplitMSize, M_L1_MAX);
    const uint32_t aivProdBlocks = 2U * out.cubeBlockDimM * out.cubeBlockDimK;
    out.mSplit = (aivProdBlocks == aivNum) && (out.multCoreSplitMSize >= FAST_M_SPLIT_MIN_ROWS) &&
        (out.multCoreSplitMSize <= M_L1_MAX);
    out.mL1Size = out.mSplit ? CeilDivU32(mRows, 2U) : mRows;
    const uint32_t slotElems = A_L1_BYTES / typeBytes;
    const uint32_t mAligned = RoundUpU32(out.mL1Size, ROW_ALIGN);
    const uint32_t kL1Cap = MinU32(slotElems / ((mAligned < ROW_ALIGN) ? ROW_ALIGN : mAligned), K_L1_MAX);
    out.kL1Size = FloorAlignU32(kL1Cap, 128U);
    out.kChunkSize = K_CHUNK_SIZE_DEFAULT;
    out.kStagingPitch = RoundUpU32(((k < out.kChunkSize) ? k : out.kChunkSize), 128U);
    // k = 4d => min(d, 1024) 上取 64 的整数倍（[64, 1024]）
    out.dSegMax = FastDSeg(k / HC_MULT);
}

inline uint64_t WsHqBytes(const StageBTiling& b)
{
    const uint64_t uBlk = static_cast<uint64_t>(b.cubeBlockDimM) * b.cubeBlockDimK;
    return uBlk * 2UL * b.mL1Size * b.kStagingPitch * static_cast<uint64_t>(sizeof(float));
}

inline uint64_t WsMixBytes(const StageBTiling& b, uint32_t bs)
{
    // 行数按 bs（非 16 对齐）：wsMix 只会写到 [0, bs) 行，按 bs 计与 DESIGN §3.9.3 容量式逐值一致
    const uint64_t rows = static_cast<uint64_t>(bs);
    return static_cast<uint64_t>(b.cubeBlockDimK) * rows * MIX_HC_ALIGN * static_cast<uint64_t>(sizeof(float));
}

inline uint64_t WsSqBytes(const StageBTiling& b, uint32_t bs)
{
    const uint64_t rows = static_cast<uint64_t>(RoundUpU32(bs, SQUARE_SUM_SIZE));
    return static_cast<uint64_t>(b.cubeBlockDimK) * rows * SQUARE_SUM_SIZE * static_cast<uint64_t>(sizeof(float));
}

// 给定 R 下不超过预算的最大 2 的幂 Df（16 <= Df <= min(1024, RoundUp16(d))）；
// 返回 0 表示该 R 下无可行 Df
inline uint32_t PickDfForRows(uint32_t d, uint32_t r, uint64_t budget, bool bf16)
{
    uint32_t dfCap = STAGE_C_DF_MIN;
    const uint32_t dfLimit = MinU32(STAGE_C_DF_MAX, RoundUpU32(d, ROW_ALIGN));
    while ((dfCap * 2U) <= dfLimit) {
        dfCap *= 2U;
    }
    for (uint32_t df = dfCap; df >= STAGE_C_DF_MIN; df /= 2U) {
        if (StageCBytes(r, df, bf16) <= budget) {
            return df;
        }
    }
    return 0U;
}

inline ge::graphStatus ReadShapeDims(gert::TilingContext* context, size_t index, size_t expectRank,
    const char* name, int64_t* dims)
{
    auto shapePtr = context->GetInputShape(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapePtr);
    const gert::Shape& shape = shapePtr->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != expectRank,
        OP_LOGE(context, "%s rank must be %zu, got %zu", name, expectRank, shape.GetDimNum()),
        return ge::GRAPH_FAILED);
    for (size_t i = 0U; i < expectRank; ++i) {
        dims[i] = shape.GetDim(i);
        OP_CHECK_IF(dims[i] < 0,
            OP_LOGE(context, "%s dim[%zu] is dynamic (%ld), dynamic shape is not supported", name, i,
                dims[i]),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckDtype(gert::TilingContext* context, size_t index, ge::DataType expect, const char* name)
{
    auto desc = context->GetInputDesc(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    OP_CHECK_IF(desc->GetDataType() != expect,
        OP_LOGE(context, "dtype_not_supported, %s expects %d, got %d", name, static_cast<int>(expect),
            static_cast<int>(desc->GetDataType())),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckOutputDtype(gert::TilingContext* context, size_t index, ge::DataType expect,
    const char* name)
{
    auto desc = context->GetOutputDesc(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    OP_CHECK_IF(desc->GetDataType() != expect,
        OP_LOGE(context, "dtype_not_supported, %s expects %d, got %d", name, static_cast<int>(expect),
            static_cast<int>(desc->GetDataType())),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus SetEmptyTiling(gert::TilingContext* context, MegaMhcTilingData& tiling, uint32_t d, uint32_t k,
    int64_t iters, float hcEps, float normEps)
{
    tiling.set_bs(0U);
    tiling.set_d(d);
    tiling.set_hcMult(HC_MULT);
    tiling.set_hcMultAlign(HC_MULT_ALIGN);
    tiling.set_k(k);
    tiling.set_mixHc(MIX_HC);
    tiling.set_mixHcAlign(MIX_HC_ALIGN);
    tiling.set_isEmpty(1U);
    tiling.set_stageABf16(((k % 32U) == 0U) ? 1U : 0U);
    tiling.set_iterTimes(iters);
    tiling.set_hcEps(hcEps);
    tiling.set_normEps(normEps);
    const ge::graphStatus emptyBlkRet = context->SetBlockDim(1U);
    OP_CHECK_IF(emptyBlkRet != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetBlockDim(1) failed"), return emptyBlkRet);
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0U;
    ASCENDC_TPL_SEL_PARAM(context, PARTITION);
    auto rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

} // namespace

static ge::graphStatus TilingMegaMhc(gert::TilingContext* context)
{
    // ---------------- 1. 平台查询 ----------------
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    const uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0UL;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(aicNum == 0U || aivNum == 0U || ubSize == 0UL,
        OP_LOGE(context, "platform query failed, aicNum=%u, aivNum=%u, ubSize=%lu", aicNum, aivNum, ubSize),
        return ge::GRAPH_FAILED);
    const uint64_t ubAvail = (ubSize > UB_SYS_RESERVED) ? (ubSize - UB_SYS_RESERVED) : 0UL;

    // ---------------- 2. shape 与 dtype ----------------
    int64_t xDims[3] = {0, 0, 0};
    int64_t resDims[4] = {0, 0, 0, 0};
    int64_t postDims[3] = {0, 0, 0};
    int64_t combDims[4] = {0, 0, 0, 0};
    int64_t fnDims[2] = {0, 0};
    int64_t scaleDims[1] = {0};
    int64_t baseDims[1] = {0};
    OP_CHECK_IF(ReadShapeDims(context, 0U, 3U, "xSrc", xDims) != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "xSrc shape"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShapeDims(context, 1U, 4U, "residual", resDims) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context, "residual shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShapeDims(context, 2U, 3U, "post", postDims) != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "post shape"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShapeDims(context, 3U, 4U, "comb", combDims) != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "comb shape"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShapeDims(context, 4U, 2U, "hcFn", fnDims) != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "hcFn shape"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShapeDims(context, 5U, 1U, "hcScale", scaleDims) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context, "hcScale shape"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ReadShapeDims(context, 6U, 1U, "hcBase", baseDims) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context, "hcBase shape"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(CheckDtype(context, 0U, ge::DT_BF16, "xSrc") != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "xSrc dtype"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckDtype(context, 1U, ge::DT_BF16, "residual") != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context, "residual dtype"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckDtype(context, 2U, ge::DT_FLOAT, "post") != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "post dtype"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckDtype(context, 3U, ge::DT_FLOAT, "comb") != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "comb dtype"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckDtype(context, 4U, ge::DT_FLOAT, "hcFn") != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "hcFn dtype"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckDtype(context, 5U, ge::DT_FLOAT, "hcScale") != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context, "hcScale dtype"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckDtype(context, 6U, ge::DT_FLOAT, "hcBase") != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context, "hcBase dtype"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckOutputDtype(context, 0U, ge::DT_BF16, "h") != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "h dtype"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckOutputDtype(context, 1U, ge::DT_BF16, "y") != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "y dtype"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckOutputDtype(context, 2U, ge::DT_FLOAT, "postOut") != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context, "postOut dtype"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckOutputDtype(context, 3U, ge::DT_FLOAT, "combOut") != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context, "combOut dtype"), return ge::GRAPH_FAILED);

    const uint64_t b = static_cast<uint64_t>(xDims[0]);
    const uint64_t s = static_cast<uint64_t>(xDims[1]);
    const uint64_t dU = static_cast<uint64_t>(xDims[2]);
    const uint64_t bsU = b * s;

    OP_CHECK_IF((resDims[0] != xDims[0]) || (resDims[1] != xDims[1]) || (resDims[2] != static_cast<int64_t>(HC_MULT)) ||
            (resDims[3] != xDims[2]),
        OP_LOGE(context, "shape_mismatch, residual must be [b, s, 4, d] = [%ld, %ld, 4, %ld]", xDims[0], xDims[1],
            xDims[2]),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF((postDims[0] != xDims[0]) || (postDims[1] != xDims[1]) || (postDims[2] != static_cast<int64_t>(HC_MULT)),
        OP_LOGE(context, "shape_mismatch, post must be [b, s, 4] = [%ld, %ld, 4]", xDims[0], xDims[1]),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF((combDims[0] != xDims[0]) || (combDims[1] != xDims[1]) ||
            (combDims[2] != static_cast<int64_t>(HC_MULT)) || (combDims[3] != static_cast<int64_t>(HC_MULT)),
        OP_LOGE(context, "shape_mismatch, comb must be [b, s, 4, 4]"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(scaleDims[0] != 3, OP_LOGE(context, "shape_mismatch, hcScale must be [3]"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(baseDims[0] != static_cast<int64_t>(MIX_HC),
        OP_LOGE(context, "shape_mismatch, hcBase must be [24]"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(fnDims[0] != static_cast<int64_t>(MIX_HC),
        OP_LOGE(context, "shape_mismatch, hcFn.shape[0] must be 24, got %ld", fnDims[0]),
        return ge::GRAPH_FAILED);
    // DESIGN §3.4 执行顺序：shape 关系校验先于空 tensor 分支，故此处（而非资源域段）校验 hcFn.shape[1] = 4d
    OP_CHECK_IF(fnDims[1] != static_cast<int64_t>(HC_MULT * dU),
        OP_LOGE(context, "shape_mismatch, hcFn.shape[1] must be 4*d = %lu, got %ld",
            static_cast<uint64_t>(HC_MULT) * dU, fnDims[1]),
        return ge::GRAPH_FAILED);

    // ---------------- 3. 属性 ----------------
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* hcMultPtr = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* itersPtr = attrs->GetAttrPointer<int64_t>(1);
    const float* hcEpsPtr = attrs->GetAttrPointer<float>(2);
    const float* normEpsPtr = attrs->GetAttrPointer<float>(3);
    OP_CHECK_IF(hcMultPtr == nullptr || itersPtr == nullptr || hcEpsPtr == nullptr || normEpsPtr == nullptr,
        OP_LOGE(context, "null_input, attribute pointer is null"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(*hcMultPtr != static_cast<int64_t>(HC_MULT),
        OP_LOGE(context, "attribute_value_out_of_range, hcMult must be 4, got %ld", *hcMultPtr),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(*itersPtr < 1,
        OP_LOGE(context, "attribute_value_out_of_range, hcSinkhornIters must be >= 1, got %ld", *itersPtr),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(!(*hcEpsPtr > 0.0F),
        OP_LOGE(context, "attribute_value_out_of_range, hcEps must be > 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!(*normEpsPtr > 0.0F),
        OP_LOGE(context, "attribute_value_out_of_range, normEps must be > 0"), return ge::GRAPH_FAILED);
    const int64_t iters = *itersPtr;
    const float hcEps = *hcEpsPtr;
    const float normEps = *normEpsPtr;

    MegaMhcTilingData tiling;

    // ---------------- 4. 空 tensor 与资源域 ----------------
    if (bsU == 0UL) {
        return SetEmptyTiling(context, tiling, static_cast<uint32_t>(dU), static_cast<uint32_t>(HC_MULT * dU), iters,
            hcEps, normEps);
    }
    OP_CHECK_IF(dU == 0UL, OP_LOGE(context, "shape_mismatch, d must be > 0"), return ge::GRAPH_FAILED);
    const uint64_t kU = static_cast<uint64_t>(HC_MULT) * dU;
    OP_CHECK_IF(kU > static_cast<uint64_t>(K_MAX_RESOURCE_DOMAIN),
        OP_LOGE(context, "shape_mismatch, k = 4*d = %lu exceeds the resource-domain limit 65535 (d <= 16383)",
            kU),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(bsU > static_cast<uint64_t>(UINT32_MAX),
        OP_LOGE(context, "shape_mismatch, b*s = %lu overflows uint32_t", bsU), return ge::GRAPH_FAILED);

    const uint32_t bs = static_cast<uint32_t>(bsU);
    const uint32_t d = static_cast<uint32_t>(dU);
    const uint32_t k = static_cast<uint32_t>(kU);
    // 快路：k % 32 == 0，Cube 的 K 子块永远是满 32；否则走 FP32 staging 兼容路径
    const bool stageABf16 = ((k % 32U) == 0U);
    const uint32_t typeBytes = static_cast<uint32_t>(stageABf16 ? TYPE_SIZE_BF16 : TYPE_SIZE_FP32);

    // ---------------- 5. 阶段 B 求解 + workspace ----------------
    StageBTiling stageB;
    uint64_t wsHq = 0UL;
    uint64_t wsMix = 0UL;
    uint64_t wsSq = 0UL;
    uint64_t wsFn = 0UL;
    uint64_t wsTotal = 0UL;
    bool wsOk = false;
    if (stageABf16) {
        SolveStageBFast(bs, k, aicNum, aivNum, typeBytes, stageB);
        wsFn = AlignUpBytes(2UL * MIX_HC * k * static_cast<uint64_t>(TYPE_SIZE_BF16), WS_ALIGN_BYTES);
        const uint64_t wsHqStage = AlignUpBytes(WsHqBytes(stageB), WS_ALIGN_BYTES);
        // wsFn 复用 wsHq 区间：wsHq 取两者较大值，保证 L1_019 等既有规格的 workspace 口径不变
        wsHq = (wsHqStage > wsFn) ? wsHqStage : wsFn;
        wsMix = AlignUpBytes(WsMixBytes(stageB, bs), WS_ALIGN_BYTES);
        wsSq = AlignUpBytes(WsSqBytes(stageB, bs), WS_ALIGN_BYTES);
        wsTotal = wsHq + wsMix + wsSq;
        wsOk = (wsHq <= WS_HQ_LIMIT_BYTES) && (wsTotal <= WS_LIMIT_BYTES);
    } else {
        uint32_t mDim = (aicNum < CeilDivU32(bs, M_L1_MAX)) ? aicNum : CeilDivU32(bs, M_L1_MAX);
        if (mDim == 0U) {
            mDim = 1U;
        }
        for (; mDim <= aicNum; ++mDim) {
            SolveStageB(bs, k, aicNum, mDim, stageB);
            wsHq = AlignUpBytes(WsHqBytes(stageB), WS_ALIGN_BYTES);
            wsMix = AlignUpBytes(WsMixBytes(stageB, bs), WS_ALIGN_BYTES);
            wsSq = AlignUpBytes(WsSqBytes(stageB, bs), WS_ALIGN_BYTES);
            wsTotal = wsHq + wsMix + wsSq;
            if ((wsHq <= WS_HQ_LIMIT_BYTES) && (wsTotal <= WS_LIMIT_BYTES)) {
                wsOk = true;
                break;
            }
            if (mDim == aicNum) {
                break;
            }
        }
    }
    OP_CHECK_IF(!wsOk,
        OP_LOGE(context, "shape_mismatch, workspace required (%lu B: hq=%lu, mix=%lu, sq=%lu, fn=%lu) exceeds "
            "the 224 MB user-region limit; reduce b*s", wsTotal, wsHq, wsMix, wsSq, wsFn),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(stageB.kL1Size < 128U ||
            stageB.kL1Size * RoundUpU32(stageB.mL1Size, ROW_ALIGN) > (A_L1_BYTES / typeBytes),
        OP_LOGE(context, "internal tiling error, mL1Size=%u kL1Size=%u typeBytes=%u", stageB.mL1Size,
            stageB.kL1Size, typeBytes),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(2U * stageB.cubeBlockDimM * stageB.cubeBlockDimK > aivNum,
        OP_LOGE(context, "internal tiling error, aivProdBlocks=%u > aivNum=%u",
            2U * stageB.cubeBlockDimM * stageB.cubeBlockDimK, aivNum),
        return ge::GRAPH_FAILED);

    // 阶段 A 的 UB 模型：快路用精确式，兼容路径沿用迭代一模型并按 32 元素步长下调 kChunkSize
    uint32_t kChunkSize = stageB.kChunkSize;
    uint32_t dSegMax = stageB.dSegMax;
    uint32_t kStagingPitch = stageB.kStagingPitch;
    if (!stageABf16) {
        while (StageABytes((d < kChunkSize) ? d : kChunkSize) > ubAvail) {
            OP_CHECK_IF(kChunkSize <= K_CHUNK_SIZE_MIN,
                OP_LOGE(context, "shape_mismatch, stage A UB budget %lu B exceeds ubAvail %lu B even at "
                    "kChunkSize=%u", StageABytes((d < kChunkSize) ? d : kChunkSize), ubAvail, kChunkSize),
                return ge::GRAPH_FAILED);
            kChunkSize -= K_CHUNK_STEP;
            kStagingPitch = RoundUpU32(((k < kChunkSize) ? k : kChunkSize), 128U);
        }
        dSegMax = (d < kChunkSize) ? d : kChunkSize;
    } else {
        dSegMax = FastDSeg(d);
        OP_CHECK_IF(dSegMax < FAST_D_ALIGN || (dSegMax % FAST_D_ALIGN) != 0U || dSegMax > STAGE_C_DF_MAX,
            OP_LOGE(context, "internal tiling error, fast dSegMax=%u is not a 64 multiple in [64, 1024]",
                dSegMax),
            return ge::GRAPH_FAILED);
    }
    stageB.kChunkSize = kChunkSize;
    stageB.dSegMax = dSegMax;
    stageB.kStagingPitch = kStagingPitch;
    const uint64_t stageABytes = stageABf16
        ? (static_cast<uint64_t>(STAGE_A_FAST_PER_ELEM_BYTES) * dSegMax + STAGE_A_FAST_FIXED_BYTES)
        : StageABytes(dSegMax);

    // ---------------- 6. 阶段 C 求解（优先 R = cRowsPerCore，再取最大 2 的幂 Df） ----------------
    const uint32_t cRowsPerCore = CeilDivU32(bs, aivNum);
    const uint32_t cBlockNum = MinU32(CeilDivU32(bs, cRowsPerCore), aivNum);
    const uint32_t cRowTail = bs - (cBlockNum - 1U) * cRowsPerCore;
    OP_CHECK_IF(cRowsPerCore == 0U || cBlockNum == 0U || cRowTail == 0U || cRowTail > cRowsPerCore,
        OP_LOGE(context, "internal tiling error, stage C split invalid"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(ubAvail <= stageABytes + STAGE_A_UB_MARGIN_BYTES,
        OP_LOGE(context, "shape_mismatch, ubAvail %lu B is too small for stage A (%lu B)",
            ubAvail, stageABytes),
        return ge::GRAPH_FAILED);
    const uint64_t stageCAvail = ubAvail - stageABytes - STAGE_A_UB_MARGIN_BYTES;
    // 阶段 C 求解。P4-2：快路 + M 子 tile 切分（选择条件与 P4-1 的 mSplit 完全一致）的形状
    // 改走流式参数——AIV 每个 M 子 tile 只处理自己的半行（<= ceil(mL1Size/2)），故 R 取该值；
    // Df 取满足 UB 预算的最大 2 的幂（穿刺 prod = 128、dChunkLoop = 32），与原型 PickDf 同口径。
    // 4*R 必须放进 uint8 的 repeat 数（STAGE_C_MAX_ROWS = 63）：rows = 255/256 时
    // ceil(mL1Size/2) = 64，需钳位到 63，由 ProcessRows 的 batch 循环把该 sub-tile 拆成多批
    //（rCur <= R）；其余流式 shape 每批恰为该 AIV 的整个 sub-tile。
    // 非流式形状保持 v1.8 的「优先 R = cRowsPerCore，设计档/降级档/兜底」逻辑不变。
    const uint32_t dfLimit = MinU32(STAGE_C_DF_MAX, RoundUpU32(d, ROW_ALIGN));
    bool stageCStream = stageB.mSplit;
    // P7：small-like 快路（每核 1–2 行，bs <= 2*aivNum）也启用流式阶段 C —— 每个 AIV 只消费
    // 自己生产的 M 子 tile 行（h/平方和本地可见，wsMix 由配对 AIC 的 9 号信用保证），
    // 从而取消 A/B 之后的全核 SyncAll<false>；R 取 ceil(mL1Size/2)，Df 在预算内重解。
    if ((!stageCStream) && (stageABf16 != 0U) && (cRowsPerCore <= 2U)) {
        stageCStream = true;
    }
    uint32_t activeRows = MinU32(cRowsPerCore, STAGE_C_MAX_ROWS);
    uint32_t dFactor = 0U;
    if (stageCStream) {
        activeRows = MinU32(CeilDivU32(stageB.mL1Size, 2U), STAGE_C_MAX_ROWS);
        dFactor = PickDfForRows(d, activeRows, stageCAvail, stageABf16);
        if (dFactor == 0U) {
            // 静态门限下不可达（R <= 63、Df = 16 的固定项已在预算内）；保守回退到非流式路径，
            // 保证 TilingData 的 stageCStream 与 kernel 实际编排一致。
            stageCStream = false;
            activeRows = MinU32(cRowsPerCore, STAGE_C_MAX_ROWS);
        }
    }
    // 优先保 R = cRowsPerCore（决定 Sinkhorn 的批内并行度），Df 先在设计档 {1024, 256} 内取；
    // 阶段 A/B 与本阶段共享 UB，融合后 prod 的 r=43/df=256 已放不下
    //（按 v1.5 精确模型 StageCBytes(43,256)=251,472 B > 预算 118,720 B），
    // 按门控报告 §7 的降级档退到 r=24/df=512 或 r=32/df=256（投影仍 ≤0.87× 目标）。
    // 两档仍不足（例如 d 很小时 df 档不适用）时，最后按「最大可行 2 的幂 Df + 逐个减 R」兜底。
    if (!stageCStream) {
        if (dfLimit >= STAGE_C_DF_PREF_MIN) {
            uint32_t dfStart = STAGE_C_DF_MIN;
            while ((dfStart * 2U) <= dfLimit) {
                dfStart *= 2U;
            }
            for (uint32_t df = dfStart; df >= STAGE_C_DF_PREF_MIN; df /= 2U) {
                if (StageCBytes(activeRows, df, stageABf16) <= stageCAvail) {
                    dFactor = df;
                    break;
                }
            }
            for (uint32_t i = 0U; (i < STAGE_C_FB_COUNT) && (dFactor == 0U); ++i) {
                if (dfLimit < STAGE_C_FB_DF[i]) {
                    continue; // 该降级档的 df 超出本 shape 的 d，不适用
                }
                const uint32_t rCand = MinU32(STAGE_C_FB_ROWS[i], activeRows);
                if (StageCBytes(rCand, STAGE_C_FB_DF[i], stageABf16) <= stageCAvail) {
                    activeRows = rCand;
                    dFactor = STAGE_C_FB_DF[i];
                }
            }
        }
        if (dFactor == 0U) {
            for (; activeRows >= 1U; --activeRows) {
                dFactor = PickDfForRows(d, activeRows, stageCAvail, stageABf16);
                if (dFactor != 0U) {
                    break;
                }
            }
        }
    }
    OP_CHECK_IF(dFactor == 0U || activeRows == 0U,
        OP_LOGE(context, "shape_mismatch, stage C UB budget %lu B insufficient for R=1",
            stageCAvail),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsPowerOfTwo(dFactor) || dFactor < STAGE_C_DF_MIN || dFactor > STAGE_C_DF_MAX,
        OP_LOGE(context, "internal tiling error, dFactor=%u must be a power of two in [16, 1024]", dFactor),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(StageCBytes(activeRows, dFactor, stageABf16) > stageCAvail,
        OP_LOGE(context, "internal tiling error, stage C UB %lu B exceeds avail %lu B",
            StageCBytes(activeRows, dFactor, stageABf16), stageCAvail),
        return ge::GRAPH_FAILED);
    const uint32_t dChunkLoop = CeilDivU32(d, dFactor);

    // ---------------- 7. 序列化 ----------------
    tiling.set_bs(bs);
    tiling.set_d(d);
    tiling.set_hcMult(HC_MULT);
    tiling.set_hcMultAlign(HC_MULT_ALIGN);
    tiling.set_k(k);
    tiling.set_mixHc(MIX_HC);
    tiling.set_mixHcAlign(MIX_HC_ALIGN);
    tiling.set_isEmpty(0U);
    tiling.set_stageABf16(stageABf16 ? 1U : 0U);
    tiling.set_iterTimes(iters);
    tiling.set_hcEps(hcEps);
    tiling.set_normEps(normEps);

    tiling.set_cubeBlockDimM(stageB.cubeBlockDimM);
    tiling.set_cubeBlockDimK(stageB.cubeBlockDimK);
    tiling.set_kDimNum(stageB.kDimNum);
    tiling.set_multCoreSplitMSize(stageB.multCoreSplitMSize);
    tiling.set_splitKSize(stageB.splitKSize);
    tiling.set_mL1Size(stageB.mL1Size);
    tiling.set_kL1Size(stageB.kL1Size);
    tiling.set_kChunkSize(stageB.kChunkSize);
    tiling.set_kStagingPitch(stageB.kStagingPitch);
    tiling.set_dSegMax(stageB.dSegMax);
    tiling.set_aivProdBlocks(2U * stageB.cubeBlockDimM * stageB.cubeBlockDimK);
    tiling.set_gramStride(8U); // GatherMask 的 src0RepeatStride（基线 {1, 1, 8, 8}）

    tiling.set_cRowsPerCore(cRowsPerCore);
    tiling.set_cBlockNum(cBlockNum);
    tiling.set_cRowTail(cRowTail);
    tiling.set_activeRowFactor(activeRows);
    tiling.set_dFactor(dFactor);
    tiling.set_dChunkLoop(dChunkLoop);
    tiling.set_stageCStream(stageCStream ? 1U : 0U);

    tiling.set_wsHq(wsHq);
    tiling.set_wsMix(wsMix);
    tiling.set_wsSquareSum(wsSq);
    tiling.set_wsTotalBytes(wsTotal);
    tiling.set_wsFn(wsFn);

    // ---------------- 8. 下发 ----------------
    // Kernel 执行全核同步 SyncAll<false>()：必须使用批调度模式（TOPK-13；CANN 内置同类算子均置 1），
    // 否则多流场景存在卡死风险
    constexpr uint32_t batchModeSchedule = 1U;
    OP_CHECK_IF(context->SetScheduleMode(batchModeSchedule) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "SetScheduleMode(BATCH_MODE_SCHEDULE) failed"), return ge::GRAPH_FAILED);
    const ge::graphStatus blkRet = context->SetBlockDim(aicNum);
    OP_CHECK_IF(blkRet != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetBlockDim(%u) failed", aicNum), return blkRet);
    // 框架系统 workspace 追加（DESIGN §3.4 步骤 6 / §3.9.3）：运行时会把下发到 kernel 的 workspace
    // 指针整体后移一个系统区长度（本平台实测 16 MiB），因此上报值必须是「系统区 + 用户区」，
    // 否则 kernel 落到未映射的 DDR 地址（507015 / MTE 地址越界）
    const uint32_t sysWsSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = static_cast<size_t>(sysWsSize) + static_cast<size_t>(wsTotal);
    // ASCENDC_TPL_SEL_PARAM 内部完成 GET_TPL_TILING_KEY + SetTilingKey（等价 DESIGN §3.4 步骤 5）
    ASCENDC_TPL_SEL_PARAM(context, PARTITION);

    OP_LOGI(context, "tiling: bs=%u d=%u k=%u bf16=%u stream=%u | B: cubeDimM=%u cubeDimK=%u kDimNum=%u "
        "mcSplitM=%u splitK=%u mSplit=%u mL1=%u kL1=%u kChunk=%u kPitch=%u dSegMax=%u | C: rows/core=%u "
        "blocks=%u tail=%u R=%u Df=%u loop=%u | ws: sys=%u hq=%lu mix=%lu sq=%lu fn=%lu total=%lu | stageA=%lu "
        "stageC=%lu ubAvail=%lu",
        bs, d, k, static_cast<uint32_t>(stageABf16), static_cast<uint32_t>(stageCStream), stageB.cubeBlockDimM,
        stageB.cubeBlockDimK, stageB.kDimNum, stageB.multCoreSplitMSize, stageB.splitKSize, stageB.mSplit ? 1U : 0U,
        stageB.mL1Size, stageB.kL1Size, stageB.kChunkSize, stageB.kStagingPitch, stageB.dSegMax, cRowsPerCore,
        cBlockNum, cRowTail, activeRows, dFactor, dChunkLoop, sysWsSize, wsHq, wsMix, wsSq, wsFn, wsTotal,
        stageABytes, StageCBytes(activeRows, dFactor, stageABf16), ubAvail);

    auto rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

struct MegaMhcCompileInfo {}; // 必须定义，入图场景依赖

static ge::graphStatus TilingParseForMegaMhc([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

FI_IMPL_TILING(FI_PACKAGE_OP_TYPE)
    .Tiling(TilingMegaMhc)
    .TilingParse<MegaMhcCompileInfo>(TilingParseForMegaMhc);

} // namespace optiling
