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
 * \file mega_mhc_tiling_key.h
 * \brief mega_mhc TilingKey 模板参数声明
 *
 * 本算子单 TilingKey：partition = 0（单值）。
 * 禁止使用 TILING_KEY_IS 宏；入口按模板参数 if constexpr 编译期分发。
 * OpType 使用 FlashInfer 包内的 FiMegaMhc（与 OpDef / BuildConfig.op_type 一致）。
 */

#ifndef __MEGA_MHC_TILING_KEY_H__
#define __MEGA_MHC_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(FiMegaMhc,
    ASCENDC_TPL_UINT_DECL(partition, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, 0)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_UINT_SEL(partition, ASCENDC_TPL_UI_LIST, 0)
    ),
);

#endif // __MEGA_MHC_TILING_KEY_H__
