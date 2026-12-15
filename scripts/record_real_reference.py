"""Record pinned MONAI bundle outputs on a chest X-ray outside Git."""

from __future__ import annotations

import argparse
import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from PIL import Image

from flexible_unet_mlx._typing import FloatArray, HostArray, Specification

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_REVISION = "f0416a27d59516d9c1b6bec5181c9c33002c84fa"


class _ArchiveWriter(Protocol):
    def __call__(self, file: Path, **arrays: object) -> None: ...


class _TorchBridge(Protocol):
    def from_numpy(self, ndarray: HostArray) -> torch.Tensor: ...


class _MetaTensorModule(Protocol):
    def __call__(self, tensor: torch.Tensor) -> object: ...


class _MonaiTensor(Protocol):
    def as_tensor(self) -> torch.Tensor: ...


class _MonaiModule(Protocol):
    __version__: str
    def eval(self) -> _MonaiModule: ...
    def float(self) -> _MonaiModule: ...
    def cpu(self) -> _MonaiModule: ...
    def state_dict(self) -> dict[str, torch.Tensor]: ...
    def load_state_dict(
        self, state_dict: dict[str, torch.Tensor], *, strict: bool = True
    ) -> object: ...
    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...


class _ConfigParser(Protocol):
    def read_config(self, path: str) -> None: ...
    def __setitem__(self, key: str, value: str) -> None: ...
    def get_parsed_content(self, key: str) -> object: ...


def logits(shape: tuple[int, ...], salt: int) -> FloatArray:
    """Recreate the deterministic two-channel postprocessing probe."""
    index = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    return (
        ((index * 2654435761 + salt * 40503) % 2003 - 1001).astype(np.float32) / np.float32(257)
    ).astype(np.float32)


def main() -> None:
    """Run upstream preprocessing, postprocessing, and seeded network on the X-ray."""
    monai = importlib.import_module("monai")
    config_parser_cls = cast(
        type[_ConfigParser], importlib.import_module("monai.bundle").ConfigParser
    )
    meta_tensor = cast(_MetaTensorModule, importlib.import_module("monai.data").MetaTensor)
    from_numpy = cast(_TorchBridge, torch).from_numpy
    savez = cast(_ArchiveWriter, np.savez_compressed)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument(
        "--xray", type=Path, default=Path.home() / ".cache/medmlx/test-data/chest_xray.jpg"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "work/real-reference")
    args = parser.parse_args()
    if getattr(monai, "__version__", None) != "1.4.0" or not torch.__version__.startswith("2.13."):
        raise ValueError("MONAI 1.4.0 and Torch 2.13 are required")
    if args.bundle.name != BUNDLE_REVISION:
        raise ValueError("Supply the pinned bundle snapshot")
    args.output.mkdir(parents=True, exist_ok=True)
    config = config_parser_cls()
    config.read_config(str(args.bundle / "configs/inference.json"))
    config["device"] = "$torch.device('cpu')"
    config["output_dir"] = str(args.output / "masks")
    preprocess = cast(
        Callable[[dict[str, object]], dict[str, object]],
        config.get_parsed_content("preprocessing"),
    )
    postprocess = cast(
        Callable[[dict[str, object]], object],
        config.get_parsed_content("postprocessing"),
    )
    network = cast(_MonaiModule, config.get_parsed_content("network_def")).cpu().float().eval()
    specification = cast(
        Specification, json.loads((ROOT / "src/flexible_unet_mlx/specification.json").read_text())
    )
    rng = np.random.default_rng(3)
    state = network.state_dict()
    for name, value in specification["parameters"].items():
        if name.endswith("num_batches_tracked"):
            continue
        shape = tuple(value["shape"])
        data = (
            rng.uniform(0.5, 1.5, shape)
            if name.endswith("running_var")
            else rng.normal(0.0, 0.05, shape)
        )
        state[name] = from_numpy(data.astype(np.float32))
    network.load_state_dict(state, strict=True)
    torch.set_num_threads(4)
    with Image.open(args.xray) as source:
        rgb = source.convert("RGB")
        for case, size, salt in (
            ("small", (120, 90), 0),
            ("tall", (150, 500), 1),
            ("wide", (760, 120), 2),
        ):
            rgb.resize(size, Image.Resampling.LANCZOS).save(args.output / f"{case}.jpg", quality=95)
            data = preprocess({"image": str(args.output / f"{case}.jpg")})
            image = cast(HostArray, cast(_MonaiTensor, data["image"]).as_tensor().numpy())
            probe = logits((2, *image.shape[1:]), salt)
            data["pred"] = meta_tensor(from_numpy(probe))
            postprocess(data)
            mask_path = next((args.output / "masks" / case).glob("*.png"))
            with Image.open(mask_path) as png:
                mask_bytes = np.frombuffer(mask_path.read_bytes(), dtype=np.uint8)
                mode, png_size = png.mode, list(png.size)
            # Invertd's bilinear interpolation is the restored continuous reference.
            restored = cast(
                npt.NDArray[np.float32],
                F.interpolate(
                    from_numpy(probe)[None], size=size, mode="bilinear", align_corners=False
                )[0].numpy(),
            )
            metadata: dict[str, object] = {
                "schema_version": 2,
                "upstream": specification["upstream"],
                "bundle": specification["bundle"],
                "reference_platform": "darwin-arm64",
                "weights_seed": 3,
                "salt": salt,
                "image": {"files": [f"{case}_image_0.npz"], "shape": list(image.shape)},
                "restored": {"files": [f"{case}_restored_0.npz"], "shape": list(restored.shape)},
                "png_mode": mode,
                "png_size": png_size,
            }
            encoded_metadata = json.dumps(metadata, allow_nan=False)
            savez(args.output / f"{case}.npz", png=mask_bytes, metadata=encoded_metadata)
            savez(
                args.output / f"{case}_image_0.npz",
                values=image.ravel(),
                metadata=encoded_metadata,
            )
            savez(
                args.output / f"{case}_restored_0.npz",
                values=restored.ravel(),
                metadata=encoded_metadata,
            )
            if case == "small":
                with torch.inference_mode():
                    prediction = network(from_numpy(image)[None])[0]
                runner_data = preprocess({"image": str(args.output / f"{case}.jpg")})
                runner_data["pred"] = meta_tensor(prediction)
                postprocess(runner_data)
                runner_png = np.frombuffer(mask_path.read_bytes(), dtype=np.uint8)
                savez(
                    args.output / "network.npz",
                    logits=prediction.numpy()[None],
                    metadata=encoded_metadata,
                )
                savez(args.output / "runner.npz", png=runner_png, metadata=encoded_metadata)


if __name__ == "__main__":
    main()
