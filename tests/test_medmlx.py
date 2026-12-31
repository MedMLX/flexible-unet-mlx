"""Bundle transform parity with MONAI, an end-to-end run and argument rejection.

The parity fixtures were recorded outside this repository by running the pinned
bundle's upstream MONAI 1.4.0 transforms on chest X-ray frames.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import cast

import medmlx_core.weights as core_weights
import numpy as np
import pytest
import safetensors.numpy as safetensors
from _contracts import FrameMetadata, SafetensorsApi
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.testing import MaskFixture, assert_provider_outputs
from medmlx_core.timing import collect_stages
from medmlx_core.typing import MlxRuntime
from PIL import Image, PngImagePlugin
from reference_data import real_reference, recorded_values, recording, seeded_weights

from flexible_unet_mlx import medmlx, transforms
from flexible_unet_mlx._typing import FloatArray
from flexible_unet_mlx.medmlx import load_model, run

save_file = cast(SafetensorsApi, safetensors).save_file


def _logits(shape: tuple[int, ...], salt: int) -> FloatArray:
    """The fixture script's deterministic logits (integer hashing, exact float32 division)."""
    index = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    hashed = (index * 2654435761 + salt * 40503) % 2003
    return ((hashed - 1001).astype(np.float32) / np.float32(257.0)).astype(np.float32)


def _frame(tmp_path: Path, case: str) -> Path:
    """Write a recorded JPEG frame into the test directory."""
    path = tmp_path / f"{case}.jpg"
    path.write_bytes(real_reference(f"{case}.jpg").read_bytes())
    return path


@pytest.mark.parametrize("case", ["small", "tall", "wide"])
def test_transforms_match_the_bundle(tmp_path: Path, case: str) -> None:
    """Compare preprocessing and restored masks with recorded MONAI transforms."""
    arrays, metadata = recording(case)
    record = cast(FrameMetadata, metadata)
    frame = transforms.read_rgb(_frame(tmp_path, case))
    image = medmlx.preprocess(frame)[0]
    assert image.dtype == np.float32
    # Observed maximum error is zero against the recording (Torch 2.13.0, Apple
    # Silicon). One float32 epsilon permits rounding in the normalized [0, 1] range
    # across NumPy/Torch arithmetic.
    np.testing.assert_allclose(
        image,
        recorded_values(record["image"]),
        atol=cast(float, np.finfo(np.float32).eps),
        rtol=0,
        equal_nan=False,
        strict=True,
    )
    logits = _logits((2, *image.shape[1:]), record["salt"])
    restored = transforms.resize_bilinear(logits, frame.shape[1:])
    # Observed maximum error is zero against the recording; one epsilon times the
    # synthetic logits' maximum magnitude (1001/257) allows float32 rounding,
    # including cancellation.
    np.testing.assert_allclose(
        restored,
        recorded_values(record["restored"]),
        atol=cast(float, np.finfo(np.float32).eps * (1001 / 257)),
        rtol=0,
        equal_nan=False,
        strict=True,
    )
    mask = medmlx.postprocess(logits, frame.shape[1:])
    path = tmp_path / f"{case}.png"
    transforms.write_png(path, mask)
    reference = io.BytesIO(arrays["png"].tobytes())
    with Image.open(path) as written, Image.open(reference) as saved:
        assert written.mode == saved.mode == record["png_mode"]
        assert list(written.size) == list(saved.size) == record["png_size"]
        assert np.array_equal(np.asarray(written), np.asarray(saved))


def test_run_matches_upstream(tmp_path: Path, mx: MlxRuntime) -> None:
    """The runner's mask from a seeded weights folder matches the upstream runner mask."""
    frame = _frame(tmp_path, "small")
    arrays, metadata = recording("runner")
    folder = tmp_path / "model"
    folder.mkdir()
    # Match a Hugging Face snapshot link to an extensionless cache blob.
    blob = tmp_path / "cached-blob"
    save_file(seeded_weights(metadata["weights_seed"]), blob)
    (folder / "flexibleunet.safetensors").symlink_to(blob)
    with collect_stages() as cold:
        result = run(
            image_path=str(frame), weights_path=str(folder), output_dir=str(tmp_path / "out")
        )
    assert set(cold) == {"loading", "preprocessing", "inference", "writing"}
    assert all(elapsed > 0 for elapsed in cold.values())
    with (
        Image.open(result["outputs"]["mask"]) as written,
        Image.open(io.BytesIO(arrays["png"].tobytes())) as reference,
    ):
        assert written.mode == reference.mode == "L"
        np.testing.assert_array_equal(np.asarray(written), np.asarray(reference))
    _, artifacts = assert_provider_outputs(result, roles={"mask"}, masks={
        "mask": MaskFixture(frame, {0: "background", 255: "tools"}, "image_path"),
    })
    assert artifacts["mask"]["kind"] == "binary_mask"
    assert artifacts["mask"]["coordinate_space"] == "pixel"


def test_loaded_model_matches_independent_runs(tmp_path: Path, mx: MlxRuntime) -> None:
    """A loaded model reproduces one-shot masks across frame sizes, then rejects reuse."""
    _, metadata = recording("runner")
    weights = tmp_path / "flexibleunet.safetensors"
    save_file(seeded_weights(metadata["weights_seed"]), weights)
    frames = [_frame(tmp_path, case) for case in ("small", "wide", "small")]
    with load_model(weights_path=str(tmp_path)) as model, collect_stages() as warm:
        masks = [
            model.run(image_path=str(frame), output_dir=str(tmp_path / f"session{index}"))
            for index, frame in enumerate(frames)
        ]
    assert set(warm) == {"preprocessing", "inference", "writing"}
    with pytest.raises(RuntimeError):
        model.run(image_path=str(frames[0]), output_dir=str(tmp_path / "closed"))
    for index, (frame, result) in enumerate(zip(frames, masks, strict=True)):
        single = run(
            image_path=str(frame),
            weights_path=str(tmp_path),
            output_dir=str(tmp_path / f"single{index}"),
        )
        with (
            Image.open(result["outputs"]["mask"]) as reused,
            Image.open(single["outputs"]["mask"]) as independent,
        ):
            np.testing.assert_array_equal(np.asarray(reused), np.asarray(independent))


@pytest.mark.parametrize(
    ("problem", "error"),
    [
        ("torch_weights", AssetNotReadyError),
        ("overwrite_not_bool", InvalidInputError),
        ("existing_output", InvalidInputError),
        ("absent_image", InvalidInputError),
    ],
)
def test_run_rejects_invalid_arguments_before_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    problem: str,
    error: type[Exception],
) -> None:
    """Reject each invalid argument category before any weights are downloaded."""

    def no_download(model_id: str) -> Path:
        """Fail the test if the runner reaches the weights download."""
        raise AssertionError(f"downloaded {model_id}")

    monkeypatch.setattr(core_weights, "weights_dir", no_download)
    image, output = _frame(tmp_path, "small"), tmp_path / "out"
    weights, overwrite = None, False
    if problem == "torch_weights":
        (tmp_path / "model.pt").write_bytes(b"unconverted")
        weights = str(tmp_path / "model.pt")
    elif problem == "overwrite_not_bool":
        overwrite = cast(bool, "true")
    elif problem == "absent_image":
        image = tmp_path / "absent.png"
    else:
        output.mkdir()
        (output / medmlx.OUTPUT_NAME).write_bytes(b"existing output")
    with pytest.raises(error):
        run(
            image_path=str(image),
            weights_path=weights,
            output_dir=str(output),
            overwrite=overwrite,
        )


@pytest.mark.parametrize("limit", ["pixels", "text"])
def test_run_rejects_oversized_png_before_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: str,
) -> None:
    def no_download(model_id: str) -> Path:
        raise AssertionError(f"downloaded {model_id}")

    monkeypatch.setattr(core_weights, "weights_dir", no_download)
    path = tmp_path / "frame.png"
    info = PngImagePlugin.PngInfo()
    info.add_text("description", "compressed text", zip=True)
    Image.new("RGB", (2, 2)).save(path, pnginfo=info)
    if limit == "pixels":
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)
    else:
        monkeypatch.setattr(PngImagePlugin, "MAX_TEXT_CHUNK", 4)
    with pytest.raises(InvalidInputError) as refused:
        run(image_path=path, output_dir=tmp_path / "out")
    expected = Image.DecompressionBombError if limit == "pixels" else ValueError
    assert isinstance(refused.value.__cause__, expected)


def test_read_rgb_refuses_16_bit_color(tmp_path: Path) -> None:
    """Pillow opens 16-bit color as RGB and keeps only the high byte."""
    path = tmp_path / "color16.png"
    path.write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000011002000000c0e78f9d"
        "0000000f49444154789c63103209ab98b507000627026b0eded57a0000000049454e44ae426082"
    ))
    with pytest.raises(InvalidInputError, match="more than 8 bits"):
        transforms.read_rgb(path)
