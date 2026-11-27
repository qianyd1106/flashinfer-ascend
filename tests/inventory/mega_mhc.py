"""Reviewed A2 (Ascend910B) mHC fusion capability and wheel target."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec
from tests.inventory import ReviewedKernel


KERNELS = (
    ReviewedKernel(
        "ascendc/norm/mega_mhc/native/Ascend910B",
        CapabilitySpec(
            op="norm.mega_mhc",
            soc_models=("Ascend910B",),
            dtypes=("bfloat16", "float32"),
            cases=(
                CapabilityCase(
                    name="a2_mega_mhc",
                    compute_dtypes=("bfloat16",),
                    accumulator_dtypes=("float32",),
                ),
            ),
        ),
        backend="ascendc",
        native_recipe=("mega_mhc", "native"),
    ),
)
