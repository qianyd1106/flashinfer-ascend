"""Public mHC intra-layer fusion semantics, without a backend/native contract.

MegaMhc fuses BF16-quantized hc_post with hc_pre:

  h[t,i,d] = post[t,i] * xSrc[t,d] + sum_j comb[t,j,i] * residual[t,j,d]
  h is rounded to BF16 (RNE) before hc_pre consumes it.
  rstd  = 1 / sqrt(mean(h^2) + normEps)
  mix   = (h_flat @ hcFn^T) * rstd
  pre   = sigmoid(u * hcScale[0] + hcBase[:4]) + hcEps
  postOut = 2 * sigmoid(v * hcScale[1] + hcBase[4:8])
  comb  = softmax(g * hcScale[2] + hcBase[8:24], axis=-1) + hcEps
  combOut = Sinkhorn(comb): initial column normalization followed by
            (row -> column) * (hcSinkhornIters - 1), every denominator + hcEps
  y     = sum_i pre_i * h_i, then rounded to BF16 (RNE)

Public names use the repository's required lower_snake_case schema grammar.
The native OpDef / NativeBinding keep the source operator's exact names
(xSrc, hcFn, hcScale, hcBase, ...); infer maps between the two.
"""

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec

OP = "norm.mega_mhc"
PUBLIC_INPUT_NAMES = ("x_src", "residual", "post", "comb", "hc_fn", "hc_scale", "hc_base")
PUBLIC_ATTRIBUTE_NAMES = ("hc_mult", "hc_sinkhorn_iters", "hc_eps", "norm_eps")
NATIVE_ATTRIBUTE_NAMES = ("hcMult", "hcSinkhornIters", "hcEps", "normEps")
HC_MULT = 4
MIX_HC = 24
MAX_K = 65535
MAX_BS = 320398


def infer(arguments, layouts):
    x, residual, post, comb, hc_fn, hc_scale, hc_base = (
        arguments[name] for name in PUBLIC_INPUT_NAMES
    )
    if len(x.shape) != 3:
        raise ValueError("x_src must have rank 3 [b,s,d]")
    if len(residual.shape) != 4:
        raise ValueError("residual must have rank 4 [b,s,4,d]")
    if len(post.shape) != 3:
        raise ValueError("post must have rank 3 [b,s,4]")
    if len(comb.shape) != 4:
        raise ValueError("comb must have rank 4 [b,s,4,4]")
    if len(hc_fn.shape) != 2:
        raise ValueError("hc_fn must have rank 2 [24,4*d]")
    if len(hc_scale.shape) != 1 or tuple(hc_scale.shape) != (3,):
        raise ValueError("hc_scale must have shape [3]")
    if len(hc_base.shape) != 1 or tuple(hc_base.shape) != (MIX_HC,):
        raise ValueError("hc_base must have shape [24]")

    b, s, d = (int(v) for v in x.shape)
    if d < 1:
        raise ValueError("d must be >= 1")
    if HC_MULT * d > MAX_K:
        raise ValueError("k = 4*d must be <= 65535 (d <= 16383)")
    if b * s > MAX_BS:
        raise ValueError("b*s must be <= 320398 (224 MiB user workspace limit)")
    if tuple(residual.shape) != (b, s, HC_MULT, d):
        raise ValueError("residual must have shape [b,s,4,d] matching x_src")
    if tuple(post.shape) != (b, s, HC_MULT):
        raise ValueError("post must have shape [b,s,4]")
    if tuple(comb.shape) != (b, s, HC_MULT, HC_MULT):
        raise ValueError("comb must have shape [b,s,4,4]")
    if tuple(hc_fn.shape) != (MIX_HC, HC_MULT * d):
        raise ValueError("hc_fn must have shape [24,4*d]")

    def dtype_name(tensor):
        return str(tensor.dtype).removeprefix("torch.")

    if dtype_name(x) != "bfloat16" or dtype_name(residual) != "bfloat16":
        raise ValueError("x_src and residual must be bfloat16")
    if any(dtype_name(t) != "float32" for t in (post, comb, hc_fn, hc_scale, hc_base)):
        raise ValueError("post/comb/hc_fn/hc_scale/hc_base must be float32")
    if layouts is not None and any(value != "ND" for value in layouts.values()):
        raise ValueError("MegaMhc requires contiguous ND tensors")

    attributes = {
        native: arguments[name]
        for name, native in zip(PUBLIC_ATTRIBUTE_NAMES, NATIVE_ATTRIBUTE_NAMES)
    }
    return Invocation(
        tuple(arguments[name] for name in PUBLIC_INPUT_NAMES),
        (
            OutputSpec((b, s, HC_MULT, d), "bfloat16", x.device),
            OutputSpec((b, s, d), "bfloat16", x.device),
            OutputSpec((b, s, HC_MULT), "float32", x.device),
            OutputSpec((b, s, HC_MULT, HC_MULT), "float32", x.device),
        ),
        attributes,
        InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32"),
    )


def validate_values(arguments):
    hc_mult = arguments["hc_mult"]
    if type(hc_mult) is not int or hc_mult != HC_MULT:
        raise ValueError("hc_mult must be 4 in this version")
    iters = arguments["hc_sinkhorn_iters"]
    if type(iters) is not int or iters < 1:
        raise ValueError("hc_sinkhorn_iters must be an integer >= 1 (no upper bound)")
    for name in ("hc_eps", "norm_eps"):
        value = arguments[name]
        if type(value) not in (int, float) or not value > 0:
            raise ValueError(name + " must be > 0")


OPERATOR = OperatorDefinition(
    name="mega_mhc",
    domain="norm",
    op=OP,
    schema=(
        "(Tensor x_src, Tensor residual, Tensor post, Tensor comb, Tensor hc_fn, "
        "Tensor hc_scale, Tensor hc_base, *, int hc_mult=4, int hc_sinkhorn_iters=20, "
        "float hc_eps=1e-6, float norm_eps=1e-6) -> (Tensor, Tensor, Tensor, Tensor)"
    ),
    output_names=("h", "y", "postOut", "combOut"),
    infer=infer,
    validate_values=validate_values,
    description=(
        "Fused mHC intra-layer op: BF16-quantized hc_post followed by hc_pre "
        "(RMSNorm, hc_fn projection, pre/post/comb gates and Sinkhorn). "
        "Inputs x_src/residual are BF16, the remaining inputs/outputs are FP32; "
        "outputs are h, y, postOut and combOut."
    ),
)
