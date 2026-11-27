/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mega_mhc_common.h
 * \brief mega_mhc 常量与工具函数（arch22 / DAV_2201）
 *
 * 常量取值与 DESIGN.md §3.9.2（L1/L0 布局）、§3.5.2（跨核 flag）逐值对应。
 */

#ifndef __MEGA_MHC_COMMON_H__
#define __MEGA_MHC_COMMON_H__

#include "kernel_operator.h"

namespace MegaMhc {
using namespace AscendC;

// ---------------------------------------------------------------
// 形状常量（DESIGN §1.2 / §3.3）
// ---------------------------------------------------------------
constexpr uint32_t HC_MULT = 4U;          // hc 路数（本版本固定 4）
constexpr uint32_t HC_MULT_ALIGN = 8U;    // hcMult 按 8 对齐（FP32 C0 对齐）
constexpr uint32_t MIX_HC = 24U;          // hc_pre 混合宽度 = 4 * 3 + 4 * 4
constexpr uint32_t MIX_HC_ALIGN = 128U;   // wsMix 行 pitch（FP32 block 对齐）

// ---------------------------------------------------------------
// 硬件常量
// ---------------------------------------------------------------
constexpr uint32_t BLOCK_BYTES = 32U;     // UB/GM 搬运 block 字节数
constexpr uint32_t BLOCK_CUBE = 16U;      // Cube fractal 行数
constexpr uint32_t K_L0_SIZE = 32U;       // L0 单次 K 长度
constexpr uint32_t FLOAT_C0_SIZE = 8U;    // FP32 的 C0 元素数
constexpr uint32_t ROW_ALIGN = 16U;       // 行 pitch 对齐口径（BF16 32 B / d 方向分块的 16 对齐）
// 以下 L1/L0 容量是 DAV_2201（arch22 / Ascend910B2）的架构不变量：本算子 kernel 仅在 arch22
// 编译与交付（spec 仅支持 Ascend910B2）。移植到其他代际（如 DAV_3510：L0C=256 KiB、L1=1 MiB）
// 时必须改为 Host 侧 PlatformAscendC::GetCoreMemSize 查询并经 TilingData 下发（KERNEL-5）。
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 2201)
#error "mega_mhc arch22 kernel: L0C/L1 capacity constants are DAV_2201-specific"
#endif
constexpr uint32_t A_L1_SIZE = 128U * 256U;      // L1 单 slot 元素数（32768 元素 = 128 KiB@FP32 / 64 KiB@BF16）
constexpr uint32_t L0AB_BUF_OFFSET = 32U * 256U; // L0A/L0B 单 slot 元素数（8192 = 32 KiB）
constexpr uint32_t L0C_A2_BUF_OFFSET = 256U * 16U; // 投影在 L0C 内的偏移（4096 元素）
constexpr uint32_t L0C_ALLOC_BYTES = 128U * 1024U; // L0C 物理容量（DAV_2201 = 128 KiB，DESIGN §3.9.2）

// Mmad unitFlag（基线常量）
constexpr uint16_t UNIT_FLAG_NON_FINAL = 2U;
constexpr uint16_t UNIT_FLAG_FINAL = 3U;

// ---------------------------------------------------------------
// 跨核同步（DESIGN §3.5.2：8 = AIV->AIC，9 = AIC->AIV，避让 SyncAll 保留区 11..14）
// ---------------------------------------------------------------
constexpr uint16_t FLAG_AIV_TO_AIC = 8U;
constexpr uint16_t FLAG_AIC_TO_AIV = 9U;
constexpr uint8_t SYNC_MODE2_VAL = 2U;   // SYNC_MODE2

// ---------------------------------------------------------------
// 工具函数
// ---------------------------------------------------------------
__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b)
{
    return (b == 0U) ? 0U : ((a + b - 1U) / b);
}

__aicore__ inline uint32_t CeilAlignU(uint32_t a, uint32_t b)
{
    return CeilDivU(a, b) * b;
}

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b)
{
    return (a < b) ? a : b;
}

// 16 元素对齐（BF16 的 32 B / FP32 的 64 B 均为 32 B 整数倍）
__aicore__ inline uint32_t RoundUp16(uint32_t a)
{
    return CeilAlignU(a, 16U);
}

// 阻塞式事件同步（Set + Wait 紧邻，用于同一行内顺序化；正确性优先于流水重叠）
template <HardEvent event>
__aicore__ inline void MegaSyncNow(int32_t eventId)
{
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
}

} // namespace MegaMhc

#endif // __MEGA_MHC_COMMON_H__
