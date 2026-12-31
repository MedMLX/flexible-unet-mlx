"""Ports of the MONAI 1.4.0 transforms in the pinned endoscopic tool bundle.

The bundle's ``configs/inference.json`` (revision f0416a2, pinned in
``specification.json``) reads an RGB frame with MONAI's PIL reader, moves channels
first, resizes to 736 x 480 bilinearly, rescales intensities to [0, 1], and after the
network resizes the logits back, takes the argmax and saves the tool channel as an
8-bit PNG scaled by 255. These functions reproduce those steps without Torch or
MONAI. Bilinear resizing reproduces ``torch.nn.functional.interpolate``
(``align_corners=False``, no antialiasing) in float32 using a single-pass Metal
kernel with ``metal::fma`` (``math_mode="safe"``); on the pinned darwin-arm64 build
the tests observe zero error against recorded fixtures.

Axis convention: the bundle's PIL reader and channel-first transform produce
``(channel, width, height)`` arrays, so the "spatial" axes of every array here are
``(width, height)``, not the usual ``(height, width)``. ``SPATIAL_SIZE`` and the
network input follow that order.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
from medmlx_core.typing import MetalKernel, MlxRuntime

from flexible_unet_mlx._typing import BoolArray, HostArray

type Float32Array = npt.NDArray[np.float32]

# The bundle's Resized(spatial_size=[736, 480]) on the reader's (width, height) axes:
# the image is resized to 736 wide by 480 high regardless of its aspect ratio.
SPATIAL_SIZE = (736, 480)


def read_rgb(path: Path) -> Float32Array:
    """``LoadImage`` with MONAI's PIL reader, then ``EnsureChannelFirst(channel_dim=-1)``.

    PIL's (height, width, channel) array has its first two axes swapped, as MONAI's
    ``reverse_indexing`` does, and channels are moved first: (3, width, height).

    Returns:
        Float32 array of shape ``(3, width, height)`` holding the raw 0-255 pixel
        values (not scaled).

    Raises:
        InvalidInputError: The file cannot be read as an image, or its PIL mode is not
            ``RGB`` (grayscale, palette and alpha images are rejected, not converted), or
            it stores more than 8 bits per channel.
    """
    from medmlx_core.errors import InvalidInputError
    from medmlx_core.images import exceeds_8_bits
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as image:
            if image.mode != "RGB":
                raise InvalidInputError(
                    f"The endoscopic tool bundle reads RGB frames; {path.name} is {image.mode}"
                )
            if exceeds_8_bits(image):
                raise InvalidInputError(
                    f"{path.name} stores more than 8 bits per channel; save it as 8-bit RGB"
                )
            data = np.moveaxis(np.asarray(image), 0, 1)
    except (OSError, UnidentifiedImageError) as error:
        raise InvalidInputError(f"Unreadable image: {path}") from error
    return np.ascontiguousarray(np.moveaxis(data, -1, 0), dtype=np.float32)


_BILINEAR_2D = r"""
#pragma clang fp contract(off)
const uint C = dims[0], IH = dims[1], IW = dims[2], OH = dims[3], OW = dims[4];
const uint i = thread_position_in_grid.x;
if (i >= (MASK ? 1u : C) * OH * OW) return;
const uint ox = i % OW;
const uint oy = (i / OW) % OH;

uint r0, r1;
float rl, rh;
if (IH == 1u) {
    r0 = r1 = 0u;
    rl = 1.0f;
    rh = 0.0f;
} else if (IH == OH) {
    r0 = r1 = oy;
    rl = 1.0f;
    rh = 0.0f;
} else {
    const float src_y = metal::max(
        metal::fma(float(IH) / float(OH), float(oy) + 0.5f, -0.5f), 0.0f
    );
    r0 = min(uint(metal::floor(src_y)), IH - 1u);
    r1 = r0 + (r0 < IH - 1u ? 1u : 0u);
    rh = clamp(src_y - float(r0), 0.0f, 1.0f);
    rl = 1.0f - rh;
}

uint c0, c1;
float cl, ch;
if (IW == 1u) {
    c0 = c1 = 0u;
    cl = 1.0f;
    ch = 0.0f;
} else if (IW == OW) {
    c0 = c1 = ox;
    cl = 1.0f;
    ch = 0.0f;
} else {
    const float src_x = metal::max(
        metal::fma(float(IW) / float(OW), float(ox) + 0.5f, -0.5f), 0.0f
    );
    c0 = min(uint(metal::floor(src_x)), IW - 1u);
    c1 = c0 + (c0 < IW - 1u ? 1u : 0u);
    ch = clamp(src_x - float(c0), 0.0f, 1.0f);
    cl = 1.0f - ch;
}

auto interpolate = [&](uint c) -> float {
    const uint base = c * IH * IW;
    const uint row_off0 = base + r0 * IW;
    const uint row_off1 = base + r1 * IW;
    const float top = metal::fma(inp[row_off0 + c0], cl, inp[row_off0 + c1] * ch);
    const float bot = metal::fma(inp[row_off1 + c0], cl, inp[row_off1 + c1] * ch);
    return metal::fma(top, rl, bot * rh);
};
if constexpr (MASK) {
    const float background = interpolate(0);
    const float tool = interpolate(1);
    // Match the first maximum, including NumPy's first-NaN rule.
    out[i] = tool > background || (metal::isnan(tool) && !metal::isnan(background));
} else {
    out[i] = interpolate(i / (OH * OW));
}
"""


@cache
def _bilinear_kernel(mx: MlxRuntime) -> MetalKernel:
    """Build (once per runtime) the FP32 Metal bilinear resize kernel."""
    return mx.fast.metal_kernel(
        name="flexible_unet_bilinear_2d",
        input_names=["inp", "dims"],
        output_names=["out"],
        source=_BILINEAR_2D,
        compile_options={"math_mode": "safe"},
    )


def resize_bilinear(data: Float32Array, size: tuple[int, int]) -> Float32Array:
    """``Resize(size, mode="bilinear")``: Torch's ``interpolate`` on float32 channels.

    Args:
        data: Float32 array of shape ``(C, n0, n1)``. In this pipeline the spatial axes
            are ``(width, height)`` (see the module docstring).
        size: Output ``(n0, n1)``. Interpolation is per axis with ``align_corners=False``
            and no antialiasing.

    Returns:
        A new float32 array of shape ``(C, size[0], size[1])``; a copy when the size
        is unchanged.

    Raises:
        ValueError: ``data`` is not rank-3, ``size`` is not length 2, any dimension
            is non-positive, or the tensor size exceeds 32-bit Metal indexing.
    """
    return cast(Float32Array, _resize(data, size, mask=False))


def resize_tool_mask(logits: Float32Array, size: tuple[int, int]) -> BoolArray:
    """Interpolate both classes per pixel without storing a full-resolution logits pair."""
    if logits.ndim != 3 or logits.shape[0] != 2:
        raise ValueError("tool_mask expects (2, n0, n1) logits")
    return cast(BoolArray, _resize(logits, size, mask=True))


def _resize(data: Float32Array, size: tuple[int, int], *, mask: bool) -> HostArray:
    """Run the same bilinear arithmetic for input frames and restored class scores."""
    if data.ndim != 3:
        raise ValueError("resize_bilinear expects (C, n0, n1) input")
    if len(size) != 2:
        raise ValueError("resize_bilinear expects (n0, n1) output size")
    channels, in_h, in_w = (int(dim) for dim in data.shape)
    out_h, out_w = int(size[0]), int(size[1])
    if min(channels, in_h, in_w, out_h, out_w) < 1:
        raise ValueError("resize_bilinear requires positive dimensions")
    if (in_h, in_w) == (out_h, out_w):
        if mask:
            return tool_mask(data.astype(np.float32, copy=False))
        return data.astype(np.float32, copy=True)
    total = channels * out_h * out_w
    if channels * in_h * in_w > 2**31 - 1 or total > 2**31 - 1:
        raise ValueError("resize_bilinear dimensions exceed 32-bit Metal indexing")

    from medmlx_core.runtime import import_mlx

    mx = import_mlx()
    inp = mx.array(np.ascontiguousarray(data, dtype=np.float32))
    dims = mx.array([channels, in_h, in_w, out_h, out_w], dtype=mx.uint32)
    shape = (out_h, out_w) if mask else (channels, out_h, out_w)
    out = _bilinear_kernel(mx)(
        inputs=[inp, dims],
        template=[("MASK", mask)],
        grid=(out_h * out_w if mask else total, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.bool_ if mask else mx.float32],
        stream=mx.gpu,
    )[0]
    mx.eval(out)
    return cast(HostArray, np.asarray(out))


def scale_intensity(data: Float32Array) -> Float32Array:
    """``ScaleIntensity()``: rescale the whole array to [0, 1] in float32.

    The minimum and maximum are taken over all channels together, not per channel.
    A finite constant array maps to all zeros. The caller supplies finite input;
    this helper does not validate it.
    """
    low, high = data.min(), data.max()
    if low == high:
        return data * np.float32(0.0)
    normalized = data - low
    normalized /= high - low
    # The final addition in MONAI's default [0, 1] range also normalizes signed zero.
    normalized += np.float32(0.0)
    return normalized


def tool_mask(logits: Float32Array) -> npt.NDArray[np.bool_]:
    """``AsDiscrete(argmax=True, to_onehot=2)`` then ``x[1:]``: where class 1 wins.

    Args:
        logits: Array of shape ``(2, n0, n1)``; channel 0 is background, 1 is tool.

    Returns:
        Boolean array of shape ``(n0, n1)``. Ties, including signed zeros, go to
        class 0 (first maximum). NaN follows ``np.argmax``: a NaN background logit
        selects class 0 and a NaN tool logit against a non-NaN background selects
        class 1.

    Raises:
        ValueError: ``logits`` does not have exactly two channels.
    """
    if logits.ndim != 3 or logits.shape[0] != 2:
        raise ValueError("tool_mask expects (2, n0, n1) logits")
    background, tool = logits[0], logits[1]
    # For two classes, argmax == 1 is "tool > background" with ties to class 0.
    # This avoids the 8-byte/pixel intp argmax image; NaN is matched separately.
    mask = np.greater(tool, background)
    unordered = np.isnan(tool)
    if unordered.any():
        np.logical_and(unordered, ~np.isnan(background), out=unordered)
        np.logical_or(mask, unordered, out=mask)
    return mask


def write_png(path: Path, mask: npt.NDArray[np.bool_]) -> None:
    """MONAI's ``PILWriter`` with ``scale=255``: 0/255 8-bit grayscale PNG.

    ``mask`` has the reader's ``(width, height)`` axes and is transposed so the saved
    image is ``height`` rows by ``width`` columns, like the input frame.
    """
    from PIL import Image

    # One transposed uint8 copy scaled in place; 0/1 * 255 is exact in uint8.
    pixels = np.ascontiguousarray(mask.T, dtype=np.uint8)
    pixels *= np.uint8(255)
    Image.fromarray(pixels, mode="L").save(path, format="PNG")
