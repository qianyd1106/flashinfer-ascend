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
 * \file mega_mhc_infershape.cpp
 * \brief MegaMhc 形状/数据类型推导（与 OpsGen 源算子逐项一致）
 *
 * 输出形状与输入逐一相同：h = residual、y = xSrc、postOut = post、combOut = comb。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "fi_host_checks.h"

using namespace ge;

namespace ops {

namespace {
constexpr size_t IDX_X_SRC = 0;
constexpr size_t IDX_RESIDUAL = 1;
constexpr size_t IDX_POST = 2;
constexpr size_t IDX_COMB = 3;
constexpr size_t IDX_HC_FN = 4;
constexpr size_t IDX_HC_SCALE = 5;
constexpr size_t IDX_HC_BASE = 6;

constexpr size_t OUT_H = 0;
constexpr size_t OUT_Y = 1;
constexpr size_t OUT_POST = 2;
constexpr size_t OUT_COMB = 3;

constexpr size_t RANK_X_SRC = 3;
constexpr size_t RANK_RESIDUAL = 4;
constexpr size_t RANK_POST = 3;
constexpr size_t RANK_COMB = 4;
constexpr size_t RANK_HC_FN = 2;

constexpr int64_t HC_MULT = 4;
constexpr int64_t MIX_HC = 24;
} // namespace

static ge::graphStatus InferShape4MegaMhc(gert::InferShapeContext* context)
{
    const gert::Shape* xSrcShape = context->GetInputShape(IDX_X_SRC);
    OP_CHECK_NULL_WITH_CONTEXT(context, xSrcShape);
    const gert::Shape* residualShape = context->GetInputShape(IDX_RESIDUAL);
    OP_CHECK_NULL_WITH_CONTEXT(context, residualShape);
    const gert::Shape* postShape = context->GetInputShape(IDX_POST);
    OP_CHECK_NULL_WITH_CONTEXT(context, postShape);
    const gert::Shape* combShape = context->GetInputShape(IDX_COMB);
    OP_CHECK_NULL_WITH_CONTEXT(context, combShape);
    const gert::Shape* hcFnShape = context->GetInputShape(IDX_HC_FN);
    OP_CHECK_NULL_WITH_CONTEXT(context, hcFnShape);
    const gert::Shape* hcScaleShape = context->GetInputShape(IDX_HC_SCALE);
    OP_CHECK_NULL_WITH_CONTEXT(context, hcScaleShape);
    const gert::Shape* hcBaseShape = context->GetInputShape(IDX_HC_BASE);
    OP_CHECK_NULL_WITH_CONTEXT(context, hcBaseShape);

    gert::Shape* hShape = context->GetOutputShape(OUT_H);
    OP_CHECK_NULL_WITH_CONTEXT(context, hShape);
    gert::Shape* yShape = context->GetOutputShape(OUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    gert::Shape* postOutShape = context->GetOutputShape(OUT_POST);
    OP_CHECK_NULL_WITH_CONTEXT(context, postOutShape);
    gert::Shape* combOutShape = context->GetOutputShape(OUT_COMB);
    OP_CHECK_NULL_WITH_CONTEXT(context, combOutShape);

    // rank 交叉校验（未知 rank 时跳过，交由 tiling 阶段完整校验）
    if (xSrcShape->GetDimNum() != 0U) {
        OP_CHECK_IF(xSrcShape->GetDimNum() != RANK_X_SRC,
            OP_LOGE(context, "xSrc rank must be %zu, got %zu", RANK_X_SRC, xSrcShape->GetDimNum()),
            return ge::GRAPH_FAILED);
    }
    if (residualShape->GetDimNum() != 0U) {
        OP_CHECK_IF(residualShape->GetDimNum() != RANK_RESIDUAL,
            OP_LOGE(context, "residual rank must be %zu, got %zu", RANK_RESIDUAL, residualShape->GetDimNum()),
            return ge::GRAPH_FAILED);
    }
    if (postShape->GetDimNum() != 0U) {
        OP_CHECK_IF(postShape->GetDimNum() != RANK_POST,
            OP_LOGE(context, "post rank must be %zu, got %zu", RANK_POST, postShape->GetDimNum()),
            return ge::GRAPH_FAILED);
    }
    if (combShape->GetDimNum() != 0U) {
        OP_CHECK_IF(combShape->GetDimNum() != RANK_COMB,
            OP_LOGE(context, "comb rank must be %zu, got %zu", RANK_COMB, combShape->GetDimNum()),
            return ge::GRAPH_FAILED);
    }
    if (hcFnShape->GetDimNum() != 0U) {
        OP_CHECK_IF(hcFnShape->GetDimNum() != RANK_HC_FN,
            OP_LOGE(context, "hcFn rank must be %zu, got %zu", RANK_HC_FN, hcFnShape->GetDimNum()),
            return ge::GRAPH_FAILED);
    }
    if (hcScaleShape->GetDimNum() != 0U) {
        OP_CHECK_IF(hcScaleShape->GetDimNum() != 1U,
            OP_LOGE(context, "hcScale rank must be 1, got %zu", hcScaleShape->GetDimNum()),
            return ge::GRAPH_FAILED);
    }
    if (hcBaseShape->GetDimNum() != 0U) {
        OP_CHECK_IF(hcBaseShape->GetDimNum() != 1U,
            OP_LOGE(context, "hcBase rank must be 1, got %zu", hcBaseShape->GetDimNum()),
            return ge::GRAPH_FAILED);
    }

    *hShape = *residualShape;
    *yShape = *xSrcShape;
    *postOutShape = *postShape;
    *combOutShape = *combShape;

    // 已知维度上的交叉校验（静态 shape 场景）
    if ((xSrcShape->GetDimNum() == RANK_X_SRC) && (residualShape->GetDimNum() == RANK_RESIDUAL)) {
        const int64_t b = xSrcShape->GetDim(0);
        const int64_t s = xSrcShape->GetDim(1);
        const int64_t d = xSrcShape->GetDim(2);
        OP_CHECK_IF((residualShape->GetDim(0) != b) || (residualShape->GetDim(1) != s) ||
                (residualShape->GetDim(2) != HC_MULT) || (residualShape->GetDim(3) != d),
            OP_LOGE(context, "residual shape must be [b, s, %ld, d]", HC_MULT), return ge::GRAPH_FAILED);
        if (postShape->GetDimNum() == RANK_POST) {
            OP_CHECK_IF((postShape->GetDim(0) != b) || (postShape->GetDim(1) != s) ||
                    (postShape->GetDim(2) != HC_MULT),
                OP_LOGE(context, "post shape must be [b, s, %ld]", HC_MULT), return ge::GRAPH_FAILED);
        }
        if (combShape->GetDimNum() == RANK_COMB) {
            OP_CHECK_IF((combShape->GetDim(0) != b) || (combShape->GetDim(1) != s) ||
                    (combShape->GetDim(2) != HC_MULT) || (combShape->GetDim(3) != HC_MULT),
                OP_LOGE(context, "comb shape must be [b, s, %ld, %ld]", HC_MULT, HC_MULT),
                return ge::GRAPH_FAILED);
        }
        if (hcFnShape->GetDimNum() == RANK_HC_FN) {
            OP_CHECK_IF((hcFnShape->GetDim(0) != MIX_HC) || (hcFnShape->GetDim(1) != HC_MULT * d),
                OP_LOGE(context, "hcFn shape must be [%ld, %ld]", MIX_HC, HC_MULT * d),
                return ge::GRAPH_FAILED);
        }
    }
    if ((hcBaseShape->GetDimNum() == 1U) && (hcBaseShape->GetDim(0) >= 0)) {
        OP_CHECK_IF(hcBaseShape->GetDim(0) != MIX_HC,
            OP_LOGE(context, "hcBase shape must be [%ld]", MIX_HC), return ge::GRAPH_FAILED);
    }
    if ((hcScaleShape->GetDimNum() == 1U) && (hcScaleShape->GetDim(0) >= 0)) {
        OP_CHECK_IF(hcScaleShape->GetDim(0) != 3,
            OP_LOGE(context, "hcScale shape must be [3]"), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MegaMhc(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUT_H, ge::DT_BF16);
    context->SetOutputDataType(OUT_Y, ge::DT_BF16);
    context->SetOutputDataType(OUT_POST, ge::DT_FLOAT);
    context->SetOutputDataType(OUT_COMB, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

FI_IMPL_SHAPE(FI_PACKAGE_OP_TYPE)
    .InferShape(InferShape4MegaMhc)
    .InferDataType(InferDataType4MegaMhc);

} // namespace ops
