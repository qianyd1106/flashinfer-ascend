"""Ascend C implementation of norm.mega_mhc (Ascend910B / arch22 only)."""

from flashinfer.ascendc.definition import (
    AscendCImplementation,
    BuildConfig,
    NativeBinding,
)
from flashinfer.jit.aclnn_contract import AttributeParameter
from flashinfer.jit.recipe import ShapeConstraint, TensorParameter
from flashinfer.operators.author_api import Support
from flashinfer.operators.norm.mega_mhc.operator import OPERATOR
from flashinfer.runtime import CapabilityCase
from .runner import make_runner

# Source limits: 224 MiB user workspace + ~16 MiB system workspace, plus 512 B
# alignment slack observed at the bs=320398 frontier. 241 MiB is a safe upper
# bound; tiling still reports the exact sys+user bytes at run time.
MAX_WORKSPACE_BYTES = 241 * 1024 * 1024

# k = 4*d <= 65535 (Nd2NzParams.srcDValue is uint16_t on DAV_2201).
MAX_D = 16383
# 224 MiB user-workspace limit derived in the source design.
MAX_BS = 320398


IMPLEMENTATIONS = AscendCImplementation.for_targets(
    operator=OPERATOR,
    default_target="Ascend910B",
    support=Support(
        soc_models=("Ascend910B",),
        dtype=("bfloat16", "float32"),
        cases=(
            CapabilityCase(
                name="a2_mega_mhc",
                compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",),
            ),
        ),
    ),
    build=BuildConfig(
        device="op_kernel/mega_mhc.cpp",
        host=("op_host/fi_mega_mhc.cpp",),
        op_type="FiMegaMhc",
        tiling="TilingMegaMhc",
        cmake="CMakeLists.txt",
        device_entry="fi_mega_mhc",
        host_entry="aclnnFiMegaMhc",
        package_vendor="flashinfer_mega_mhc",
        recipe_id="mega_mhc",
    ),
    binding=NativeBinding(
        tensors=(
            TensorParameter(name="xSrc", role="input", dtype="bfloat16", shape=("B", "S", "D")),
            TensorParameter(
                name="residual", role="input", dtype="bfloat16", shape=("B", "S", 4, "D")
            ),
            TensorParameter(name="post", role="input", dtype="float32", shape=("B", "S", 4)),
            TensorParameter(
                name="comb", role="input", dtype="float32", shape=("B", "S", 4, 4)
            ),
            TensorParameter(name="hcFn", role="input", dtype="float32", shape=(24, "K")),
            TensorParameter(name="hcScale", role="input", dtype="float32", shape=(3,)),
            TensorParameter(name="hcBase", role="input", dtype="float32", shape=(24,)),
            TensorParameter(
                name="h", role="output", dtype="bfloat16", shape=("B", "S", 4, "D")
            ),
            TensorParameter(name="y", role="output", dtype="bfloat16", shape=("B", "S", "D")),
            TensorParameter(name="postOut", role="output", dtype="float32", shape=("B", "S", 4)),
            TensorParameter(
                name="combOut", role="output", dtype="float32", shape=("B", "S", 4, 4)
            ),
        ),
        dimensions=(
            # b*s <= 320398 is enforced by operator.infer; each axis alone uses
            # the same resource-domain ceiling.
            ShapeConstraint(name="B", minimum=1, maximum=MAX_BS),
            ShapeConstraint(name="S", minimum=1, maximum=MAX_BS),
            ShapeConstraint(name="D", minimum=1, maximum=MAX_D),
            ShapeConstraint(name="K", minimum=4, maximum=65535, multiple_of=4),
        ),
        dtype_signatures=(
            (
                "bfloat16",
                "bfloat16",
                "float32",
                "float32",
                "float32",
                "float32",
                "float32",
                "bfloat16",
                "bfloat16",
                "float32",
                "float32",
            ),
        ),
        attributes=(
            AttributeParameter(name="hcMult", dtype="int64", default=4, minimum=4, maximum=4),
            # Legal domain is [1, +inf); no semantic upper bound.
            AttributeParameter(
                name="hcSinkhornIters",
                dtype="int64",
                default=20,
                minimum=1,
                maximum=2**63 - 1,
            ),
            AttributeParameter(
                name="hcEps",
                dtype="float64",
                default=1e-6,
                minimum=0.0,
                maximum=3.4028234663852886e38,
            ),
            AttributeParameter(
                name="normEps",
                dtype="float64",
                default=1e-6,
                minimum=0.0,
                maximum=3.4028234663852886e38,
            ),
        ),
    ),
    runner_factory=make_runner,
    workspace_bound=MAX_WORKSPACE_BYTES,
)

IMPLEMENTATION = IMPLEMENTATIONS[0]
NATIVE = IMPLEMENTATION.native
descriptor = IMPLEMENTATION.bind


def capability():
    return NATIVE.capability
