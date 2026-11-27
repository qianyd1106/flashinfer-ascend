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
 * \file mega_mhc_tiling.h
 * \brief mega_mhc TilingData（Host 定义，CANN op-package 构建据此生成设备侧 POD）
 *
 * 字段顺序、类型与源 OpsGen 工程的 POD MegaMhcTilingData 逐项一致，结构体大小保持 176 B：
 *   9 x uint32 + int64(t+4 对齐填充) + 2 x float + uint32 + 12 x uint32 + 7 x uint32 + 5 x uint64。
 * 源工程直接将 POD 指针交给 kernel；FlashInfer 的 op-package 构建要求通过
 * REGISTER_TILING_DATA_CLASS 绑定 OpType，因此这里用 BEGIN_TILING_DATA_DEF 宏定义并由
 * FI_REGISTER_TILING 注册。Kernel 侧只消费生成的 kernel_tiling/kernel_tiling.h。
 */

#ifndef __MEGA_MHC_TILING_H__
#define __MEGA_MHC_TILING_H__

#include "register/tilingdata_base.h"
#include "../fi_host_checks.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(MegaMhcTilingData)
// 基础标量
TILING_DATA_FIELD_DEF(uint32_t, bs);
TILING_DATA_FIELD_DEF(uint32_t, d);
TILING_DATA_FIELD_DEF(uint32_t, hcMult);
TILING_DATA_FIELD_DEF(uint32_t, hcMultAlign);
TILING_DATA_FIELD_DEF(uint32_t, k);
TILING_DATA_FIELD_DEF(uint32_t, mixHc);
TILING_DATA_FIELD_DEF(uint32_t, mixHcAlign);
TILING_DATA_FIELD_DEF(uint32_t, isEmpty);
TILING_DATA_FIELD_DEF(uint32_t, stageABf16);
TILING_DATA_FIELD_DEF(int64_t, iterTimes);
TILING_DATA_FIELD_DEF(float, hcEps);
TILING_DATA_FIELD_DEF(float, normEps);
TILING_DATA_FIELD_DEF(uint32_t, reserved1);
// Cube 分核（阶段 B）
TILING_DATA_FIELD_DEF(uint32_t, cubeBlockDimM);
TILING_DATA_FIELD_DEF(uint32_t, cubeBlockDimK);
TILING_DATA_FIELD_DEF(uint32_t, kDimNum);
TILING_DATA_FIELD_DEF(uint32_t, multCoreSplitMSize);
TILING_DATA_FIELD_DEF(uint32_t, splitKSize);
TILING_DATA_FIELD_DEF(uint32_t, mL1Size);
TILING_DATA_FIELD_DEF(uint32_t, kL1Size);
TILING_DATA_FIELD_DEF(uint32_t, kChunkSize);
TILING_DATA_FIELD_DEF(uint32_t, kStagingPitch);
TILING_DATA_FIELD_DEF(uint32_t, dSegMax);
TILING_DATA_FIELD_DEF(uint32_t, aivProdBlocks);
TILING_DATA_FIELD_DEF(uint32_t, gramStride);
// 阶段 C 分核
TILING_DATA_FIELD_DEF(uint32_t, cRowsPerCore);
TILING_DATA_FIELD_DEF(uint32_t, cBlockNum);
TILING_DATA_FIELD_DEF(uint32_t, cRowTail);
TILING_DATA_FIELD_DEF(uint32_t, activeRowFactor);
TILING_DATA_FIELD_DEF(uint32_t, dFactor);
TILING_DATA_FIELD_DEF(uint32_t, dChunkLoop);
TILING_DATA_FIELD_DEF(uint32_t, stageCStream);
// workspace（用户区字节数，均已 512 B 对齐）
TILING_DATA_FIELD_DEF(uint64_t, wsHq);
TILING_DATA_FIELD_DEF(uint64_t, wsMix);
TILING_DATA_FIELD_DEF(uint64_t, wsSquareSum);
TILING_DATA_FIELD_DEF(uint64_t, wsTotalBytes);
TILING_DATA_FIELD_DEF(uint64_t, wsFn);
END_TILING_DATA_DEF;

FI_REGISTER_TILING(FI_PACKAGE_OP_TYPE, MegaMhcTilingData)

} // namespace optiling

#endif // __MEGA_MHC_TILING_H__
