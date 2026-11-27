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
 * \file mega_mhc_tiling_data.h
 * \brief mega_mhc TilingData 设备侧可见声明
 *
 * FlashInfer 的 op-package 构建由 Host 侧
 *   FI_REGISTER_TILING(FI_PACKAGE_OP_TYPE, MegaMhcTilingData)
 * 注册结构体，CANN 内核构建据此在 kernel_tiling/kernel_tiling.h 生成同名字段、
 * 同顺序、同类型的设备侧 POD。本文件只负责把该生成结果带入源 kernel 的
 * 相对 include 结构，不再重复定义结构体（避免与生成定义冲突）。
 */

#ifndef _MEGA_MHC_TILING_DATA_H_
#define _MEGA_MHC_TILING_DATA_H_

#include "kernel_tiling/kernel_tiling.h"

#endif // _MEGA_MHC_TILING_DATA_H_
