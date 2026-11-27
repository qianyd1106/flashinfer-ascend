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
 * \file mega_mhc.cpp
 * \brief mega_mhc kernel 入口（arch22 / DAV_2201，Ascend910B only）
 *
 * 模板参数（与 mega_mhc_tiling_key.h 的 ASCENDC_TPL_ARGS_DECL 一一对应）：
 *   - partition：融合分区，本版本唯一取值 0
 * dtype 不参与 TilingKey：唯一合法组合 xSrc/residual/h/y = BF16，其余 FP32。
 * A3（Ascend910C / 910_93）未声明、未验证；本入口按 A2 编译。
 */

// 本文件未直接使用 Matmul 接口，但内核编译框架生成的 wrapper 依赖该头提供的 matmul 符号，
// 删除会在 GE/TBE 编译阶段报 "use of undeclared identifier 'matmul'"
#include "lib/matmul_intf.h"
#include "arch22/mega_mhc.h"

template <uint32_t partition>
__global__ __aicore__ void fi_mega_mhc(GM_ADDR xSrc, GM_ADDR residual, GM_ADDR post, GM_ADDR comb, GM_ADDR hcFn,
    GM_ADDR hcScale, GM_ADDR hcBase, GM_ADDR h, GM_ADDR y, GM_ADDR postOut, GM_ADDR combOut, GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(MegaMhcTilingData);
    GET_TILING_DATA_WITH_STRUCT(MegaMhcTilingData, tilingData, tiling);

    AscendC::TPipe pipe;
    MegaMhc::MegaMhcKernel<bfloat16_t, partition> op;
    op.Init(xSrc, residual, post, comb, hcFn, hcScale, hcBase, h, y, postOut, combOut, workspace, &tilingData, &pipe);
    op.Process();
}
