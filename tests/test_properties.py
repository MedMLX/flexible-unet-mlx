"""Property-based tests for preflight checks, IEEE-754 tool masks, and bilinear resize bounds."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import cast

import medmlx_core.weights as core_weights
import numpy as np
import numpy.typing as npt
import pytest
import torch
import torch.nn.functional as F
from _contracts import TorchApi
from hypothesis import given, settings
from hypothesis import strategies as st
from medmlx_core.errors import InvalidInputError
from medmlx_core.typing import MlxRuntime
from PIL import Image

from flexible_unet_mlx import medmlx, transforms
from flexible_unet_mlx._typing import FloatArray

_SPECIAL_F32 = (
    np.float32(-np.inf),
    np.float32(-1e38),
    np.float32(-1.0),
    np.float32(-1e-40),
    np.float32(-0.0),
    np.float32(0.0),
    np.float32(1e-40),
    np.float32(1.0),
    np.float32(1e38),
    np.float32(np.inf),
    np.float32(np.nan),
)


@st.composite
def _logit_grids(draw: st.DrawFn) -> FloatArray:
    """Draw (2, H, W) float32 logits mixing IEEE-754 edge values, normal floats, and forced ties."""
    height = draw(st.integers(min_value=1, max_value=12))
    width = draw(st.integers(min_value=1, max_value=12))
    total = height * width
    scalar = st.one_of(
        st.sampled_from(_SPECIAL_F32),
        st.floats(width=32, allow_nan=True, allow_infinity=True, allow_subnormal=True),
    )
    bg_vals = draw(st.lists(scalar, min_size=total, max_size=total))
    tl_vals = draw(st.lists(scalar, min_size=total, max_size=total))
    bg = np.asarray(bg_vals, dtype=np.float32).reshape(height, width)
    tl = np.asarray(tl_vals, dtype=np.float32).reshape(height, width)

    # Force a random subset of pixels to exact/signed-zero/NaN ties so ties are hit densely.
    tie_flags = draw(st.lists(st.booleans(), min_size=total, max_size=total))
    tie_mask = np.asarray(tie_flags, dtype=np.bool_).reshape(height, width)
    tl = np.where(tie_mask, bg, tl)
    if draw(st.booleans()) and total > 0:
        bg[0, 0] = np.float32(-0.0)
        tl[0, 0] = np.float32(0.0)
    return np.stack([bg, tl], axis=0)


@st.composite
def _resize_inputs(
    draw: st.DrawFn,
) -> tuple[FloatArray, tuple[int, int]]:
    """Draw finite (C, H, W) float32 arrays and positive target (OH, OW) spatial sizes."""
    channels = draw(st.integers(min_value=1, max_value=4))
    in_h = draw(st.integers(min_value=1, max_value=40))
    in_w = draw(st.integers(min_value=1, max_value=40))
    out_h = draw(st.integers(min_value=1, max_value=40))
    out_w = draw(st.integers(min_value=1, max_value=40))
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))
    low = draw(st.floats(min_value=-500.0, max_value=0.0, width=32, allow_subnormal=False))
    high = draw(st.floats(min_value=low, max_value=500.0, width=32, allow_subnormal=False))
    rng = np.random.default_rng(seed)
    if low == high:
        arr = np.full((channels, in_h, in_w), np.float32(low), dtype=np.float32)
    else:
        arr = rng.uniform(low, high, size=(channels, in_h, in_w)).astype(np.float32)
    return arr, (out_h, out_w)


@given(logits=_logit_grids())
@settings(max_examples=150, deadline=None)
def test_tool_mask_matches_argmax_ieee754(logits: FloatArray) -> None:
    """``tool_mask`` matches ``np.argmax(logits, axis=0) == 1`` across all IEEE-754 edge cases."""
    actual = transforms.tool_mask(logits)
    expected = np.argmax(logits, axis=0) == 1
    assert actual.dtype == np.bool_
    assert actual.shape == logits.shape[1:]
    np.testing.assert_array_equal(actual, expected)


def test_tool_mask_signed_zero_inf_nan_grid() -> None:
    """Exhaustively verify all pairs of {-0.0, +0.0, -inf, +inf, NaN, subnormals, finite}."""
    values = np.asarray(_SPECIAL_F32, dtype=np.float32)
    bg, tl = np.meshgrid(values, values, indexing="ij")
    logits = np.stack([bg, tl], axis=0)
    actual = transforms.tool_mask(logits)
    expected = np.argmax(logits, axis=0) == 1
    np.testing.assert_array_equal(actual, expected)
    # Explicit tie checks on diagonal: class 0 wins every tie, including -0/+0, +-inf, NaN/NaN.
    assert not np.any(np.diag(actual))
    zero_pair = np.array([[[np.float32(-0.0)], [np.float32(0.0)]]], dtype=np.float32).transpose(
        1, 0, 2
    )
    assert not transforms.tool_mask(zero_pair)[0, 0]


@given(
    channels=st.integers(min_value=1, max_value=6).filter(lambda c: c != 2),
    height=st.integers(min_value=1, max_value=8),
    width=st.integers(min_value=1, max_value=8),
)
@settings(max_examples=20, deadline=None)
def test_tool_mask_rejects_non_two_channel_logits(
    channels: int, height: int, width: int
) -> None:
    """``tool_mask`` rejects arrays whose leading axis is not length 2."""
    with pytest.raises(ValueError):
        transforms.tool_mask(np.zeros((channels, height, width), dtype=np.float32))


@given(
    height=st.integers(min_value=1, max_value=16),
    width=st.integers(min_value=1, max_value=16),
    seed=st.integers(min_value=0, max_value=2**31 - 1),
)
@settings(max_examples=40, deadline=None)
def test_write_png_encodes_transposed_0_255_mask(height: int, width: int, seed: int) -> None:
    """``write_png`` writes an 8-bit ``(height, width)`` grayscale image with 0/255 values."""
    mask: npt.NDArray[np.bool_] = np.random.default_rng(seed).integers(
        0, 2, size=(width, height), dtype=np.bool_
    )
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "mask.png"
        transforms.write_png(out_path, mask)
        with Image.open(out_path) as image:
            assert image.mode == "L"
            assert image.size == (width, height)
            pixels = np.asarray(image)
            assert pixels.dtype == np.uint8
            np.testing.assert_array_equal(pixels, mask.T.astype(np.uint8) * np.uint8(255))


@given(data=_logit_grids(), height=st.integers(1, 32), width=st.integers(1, 32))
@settings(max_examples=80, deadline=None)
def test_restored_tool_mask_matches_resized_logits(
    mx: MlxRuntime, data: FloatArray, height: int, width: int
) -> None:
    """Check fused interpolation at nonfinite values, ties, and degenerate axes."""
    size = (height, width)
    expected = transforms.resize_bilinear(data, size).argmax(axis=0) == 1
    np.testing.assert_array_equal(medmlx.postprocess(data, size), expected, strict=True)


@given(case=_resize_inputs())
@settings(max_examples=60, deadline=None)
def test_resize_bilinear_bounds_and_torch_parity(
    mx: MlxRuntime, case: tuple[FloatArray, tuple[int, int]]
) -> None:
    """Bilinear resize preserves range bounds, identity copies, and Torch parity."""
    data, size = case
    out = transforms.resize_bilinear(data, size)
    assert out.dtype == np.float32
    assert out.shape == (data.shape[0], size[0], size[1])
    assert np.isfinite(out).all()

    # Range / convex-hull bound per channel within single-precision FMA rounding slack.
    eps = float(np.finfo(np.float32).eps)
    for c in range(data.shape[0]):
        lo = float(data[c].min())
        hi = float(data[c].max())
        slack = 4.0 * eps * max(abs(lo), abs(hi), 1.0)
        assert float(out[c].min()) >= lo - slack
        assert float(out[c].max()) <= hi + slack

    # Torch align_corners=False parity.
    from_numpy = cast(TorchApi, torch).from_numpy
    torch_ref = (
        F.interpolate(from_numpy(data)[None], size=size, mode="bilinear", align_corners=False)[0]
        .numpy()
    )
    mag = float(np.max(np.abs(data))) if data.size else 0.0
    np.testing.assert_allclose(out, torch_ref, atol=4.0 * eps * max(mag, 1.0), rtol=0.0)

    # Identity size returns an independent float32 copy.
    same = transforms.resize_bilinear(data, (data.shape[1], data.shape[2]))
    np.testing.assert_array_equal(same, data)
    assert not np.shares_memory(same, data)


@given(
    bad_dim=st.integers(min_value=-4, max_value=0),
    which=st.sampled_from(["out_h", "out_w"]),
)
@settings(max_examples=20, deadline=None)
def test_resize_bilinear_rejects_nonpositive_size(bad_dim: int, which: str) -> None:
    """``resize_bilinear`` rejects non-positive target spatial dimensions before GPU dispatch."""
    data = np.zeros((3, 8, 8), dtype=np.float32)
    size = (bad_dim, 8) if which == "out_h" else (8, bad_dim)
    with pytest.raises(ValueError):
        transforms.resize_bilinear(data, size)


@given(case=_resize_inputs())
@settings(max_examples=40, deadline=None)
def test_scale_intensity_maps_finite_inputs_to_unit_interval(
    case: tuple[FloatArray, tuple[int, int]],
) -> None:
    """``scale_intensity`` maps finite arrays to [0, 1] and constant arrays to all zeros."""
    data, _ = case
    scaled = transforms.scale_intensity(data)
    assert scaled.dtype == np.float32
    assert scaled.shape == data.shape
    assert np.isfinite(scaled).all()
    assert float(scaled.min()) >= 0.0
    assert float(scaled.max()) <= 1.0
    if float(data.min()) == float(data.max()):
        assert np.all(scaled == np.float32(0.0))


@given(
    stem=st.text(
        alphabet=st.characters(min_codepoint=97, max_codepoint=122), min_size=1, max_size=12
    ),
    use_path=st.booleans(),
    supply_weights=st.booleans(),
)
@settings(max_examples=30, deadline=None)
def test_run_checks_missing_image_before_weights_resolution(
    stem: str, use_path: bool, supply_weights: bool
) -> None:
    """Commit 3f800e9: ``run`` rejects a missing frame before resolving or downloading weights."""

    def forbid_weights(*args: object, **kwargs: object) -> Path:
        raise AssertionError("weights resolution reached before image check")

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(core_weights, "weights_dir", forbid_weights)
        mp.setattr(medmlx, "weights_file", forbid_weights)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_image = root / f"{stem}.jpg"
            output_dir = root / "out"
            weights_arg: str | Path | None = (root / "missing-weights") if supply_weights else None
            image_arg: str | Path = missing_image if use_path else str(missing_image)
            out_arg: str | Path = output_dir if use_path else str(output_dir)
            with pytest.raises(InvalidInputError):
                medmlx.run(
                    image_path=image_arg,
                    weights_path=weights_arg,
                    output_dir=out_arg,
                )
    finally:
        mp.undo()


@given(
    bad_overwrite=st.one_of(st.integers(min_value=0, max_value=2), st.text(max_size=6)),
    use_path=st.booleans(),
)
@settings(max_examples=20, deadline=None)
def test_run_rejects_nonbool_overwrite_and_existing_output_before_weights(
    bad_overwrite: int | str, use_path: bool
) -> None:
    """Commit 3f800e9: ``run`` rejects invalid ``overwrite`` and existing output before weights."""

    def forbid_weights(*args: object, **kwargs: object) -> Path:
        raise AssertionError("weights resolution reached before destination preflight")

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(core_weights, "weights_dir", forbid_weights)
        mp.setattr(medmlx, "weights_file", forbid_weights)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_file = root / "frame.png"
            image_file.write_bytes(b"placeholder")
            output_dir = root / "out"
            output_dir.mkdir()
            (output_dir / medmlx.OUTPUT_NAME).write_bytes(b"existing")
            image_arg: str | Path = image_file if use_path else str(image_file)
            out_arg: str | Path = output_dir if use_path else str(output_dir)
            with pytest.raises(InvalidInputError):
                medmlx.run(
                    image_path=image_arg,
                    output_dir=out_arg,
                    overwrite=cast(bool, bad_overwrite),
                )
            with pytest.raises(InvalidInputError):
                medmlx.run(
                    image_path=image_arg,
                    output_dir=out_arg,
                    overwrite=False,
                )
    finally:
        mp.undo()
