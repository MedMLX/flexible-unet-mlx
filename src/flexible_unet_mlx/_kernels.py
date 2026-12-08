"""FP32 Metal depthwise fusion for the pinned FlexibleUNet encoder.

Depthwise convolution consumes Torch-layout weights and applies inference batch
normalization before SiLU without changing the model's precision.
"""

from __future__ import annotations

from functools import cache
from math import prod
from typing import TYPE_CHECKING

from medmlx_core.typing import MetalKernel, MlxRuntime

if TYPE_CHECKING:
    from mlx.core import array as Array

_DEPTHWISE = """
uint i = thread_position_in_grid.x;
if (i >= N * OH * OW * C) return;
uint c = i % C;
uint ox = (i / C) % OW;
uint oy = (i / (C * OW)) % OH;
uint n = i / (C * OW * OH);
float acc = 0.0f;
for (int ky = 0; ky < K; ++ky) {
    int iy = int(oy) * S + ky - PT;
    for (int kx = 0; kx < K; ++kx) {
        int ix = int(ox) * S + kx - PL;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W)
            acc = metal::fma(inp[((n * H + iy) * W + ix) * C + c],
                             weight[(c * K + ky) * K + kx], acc);
    }
}
float v = (acc - mean[c]) * scale[c] + beta[c];
out[i] = v / (1.0f + metal::exp(-v));
"""


@cache
def _kernel(mx: MlxRuntime) -> MetalKernel:
    """Build (once per runtime) the depthwise+BN+SiLU kernel.

    ``math_mode="safe"`` avoids fast-math approximations so ``exp`` and the fused
    multiply-adds stay at full FP32 accuracy.
    """
    return mx.fast.metal_kernel(
        name="flexible_unet_depthwise_bn_silu",
        input_names=["inp", "weight", "mean", "scale", "beta"],
        output_names=["out"],
        source=_DEPTHWISE,
        compile_options={"math_mode": "safe"},
    )


def _count(shape: tuple[int, ...]) -> int:
    """Element count of ``shape``; the kernel indexes with 32-bit ``uint``/``int``."""
    count = prod(shape)
    if min(shape) < 1 or count > 2**31 - 1:
        raise ValueError("FlexibleUNet fusion requires positive dimensions within Metal limits")
    return count


def depthwise_bn_silu(
    x: Array,
    weight: Array,
    mean: Array,
    scale: Array,
    beta: Array,
    *,
    padding: tuple[int, int, int, int],
    stride: int,
    mx: MlxRuntime,
) -> Array:
    """Fuse NHWC depthwise convolution, inference BN and SiLU with asymmetric padding.

    ``weight`` is FP32 ``(C, 1, K, K)`` for K=3 or 5. The channel vectors use
    ``scale = gamma / sqrt(running_var + epsilon)``. Padding is left/right/top/bottom;
    zero padding is handled during reads, without allocating a padded tensor.
    Unsupported shapes, strides, padding or dtypes raise before kernel dispatch.
    """
    if x.ndim != 4 or weight.ndim != 4:
        raise ValueError("Depthwise fusion requires NHWC input and rank-four weights")
    if any(value.dtype != mx.float32 for value in (x, weight, mean, scale, beta)):
        raise TypeError("Depthwise fusion requires float32 tensors")
    n, h, w, c = x.shape
    k = weight.shape[2]
    if weight.shape != (c, 1, k, k) or k not in (3, 5):
        raise ValueError("Depthwise fusion requires (C, 1, K, K) weights with K=3 or 5")
    if any(value.shape != (c,) for value in (mean, scale, beta)):
        raise ValueError("Depthwise batch-normalization vectors must match the input channels")
    if stride not in (1, 2) or min(padding) < 0:
        raise ValueError("Depthwise fusion requires stride 1 or 2 and nonnegative padding")
    left, right, top, bottom = padding
    shape = (n, (h + top + bottom - k) // stride + 1, (w + left + right - k) // stride + 1, c)
    count = _count(shape)
    _count(tuple(x.shape))
    _count(tuple(weight.shape))
    return _kernel(mx)(
        inputs=[x, weight, mean, scale, beta],
        template=list(dict(N=n, H=h, W=w, C=c, OH=shape[1], OW=shape[2],
                           K=k, S=stride, PT=top, PL=left).items()),
        grid=(count, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]
