"""medmlx runner following the pinned MONAI endoscopic tool bundle."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from medmlx_core.declarations import ModelDeclaration
from medmlx_core.errors import InvalidInputError, ModelExecutionError
from medmlx_core.files import input_file, output_targets, publish
from medmlx_core.outputs import artifact
from medmlx_core.timing import measure_stage
from medmlx_core.weights import weights_file, weights_revision

from flexible_unet_mlx import transforms
from flexible_unet_mlx._typing import BoolArray, FloatArray, RunResult

if TYPE_CHECKING:
    from flexible_unet_mlx.network import FlexibleUNet

BUNDLE = "endoscopic_tool_segmentation"
LABELS = {0: "background", 255: "tools"}

MODEL: ModelDeclaration = {
    "id": "flexible-unet",
    "label": "FlexibleUNet endoscopic tools",
    "task": "segmentation",
    "run": "flexible_unet_mlx.medmlx:run",
    "validate_arguments": "flexible_unet_mlx.medmlx:validate_arguments",
    "input_requirements": [{"images": {"image_path": {"modality": "endoscopy"}}}],
    "cohort": "flexible_unet_mlx.medmlx:load_model",
    # Measured MLX peak for a 768x576 endoscopy frame; larger inputs need more.
    "peak_memory_gb": 0.67,
    "summary": "MONAI endoscopic_tool_segmentation: surgical tools in RGB endoscopy frames.",
    "labels": {str(value): name for value, name in LABELS.items()},
    "example_arguments": {
        "image_path": "frame.png",
        "output_dir": "flexible_unet_out",
    },
}


#: The mask's file name inside ``output_dir``.
OUTPUT_NAME = "mask.png"


def _check_path_arg(name: str, value: object) -> Path:
    """Validate that a path option is a non-empty string or Path without disk I/O."""
    if not isinstance(value, str | Path) or (isinstance(value, str) and not value.strip()):
        raise InvalidInputError(f"{name} must be a non-empty path")
    return Path(value)


def validate_arguments(
    *,
    image_path: object,
    output_dir: object,
    weights_path: object = None,
    overwrite: object = False,
    **_: object,
) -> None:
    """Validate pure FlexibleUNet options and output aliasing without touching disk."""
    image = _check_path_arg("image_path", image_path)
    output = _check_path_arg("output_dir", output_dir)
    if weights_path is not None:
        weights = _check_path_arg("weights_path", weights_path)
        if weights == image:
            raise InvalidInputError("weights_path must be a folder, not image_path")
    if type(overwrite) is not bool:
        raise InvalidInputError("overwrite must be a boolean")
    if image == output or image == output / OUTPUT_NAME:
        raise InvalidInputError(f"output {OUTPUT_NAME!r} in output_dir must not alias image_path")


def run(
    *,
    image_path: str | Path,
    weights_path: str | Path | None = None,
    output_dir: str | Path,
    overwrite: bool = False,
) -> RunResult:
    """Segment surgical tools in one RGB endoscopy frame and write the mask PNG.

    The frame is resized to the network's fixed input size, run through one FP32
    forward pass, and the logits are resized back to the frame size, so the mask has
    the frame's own width and height. This is research software: the details always
    carry ``requires_human_review: True``. To segment several frames with one loaded
    network, use :func:`load_model`.

    Args:
        image_path: RGB image PIL can read (the bundle used JPEG frames). Grayscale
            and alpha images are rejected.
        weights_path: Optional model folder containing ``flexibleunet.safetensors``.
            Omit to download and reuse ``MedMLX/flexible-unet-effnetb2-mlx`` automatically.
        output_dir: Directory for ``mask.png``, created when the mask is written.
        overwrite: Replace an existing mask. Must be exactly ``True`` or ``False``.

    Returns:
        ``{"outputs": {"mask": <absolute POSIX path>}, "artifacts": {"mask": ...},
        "details": {...}}`` with JSON-serializable values (see ``RunDetails``). The
        ``mask`` artifact is a ``binary_mask`` in ``pixel`` space on the
        ``image_path`` frame's pixel grid, with labels 0 background and 255 tools.
        The mask is ``<output_dir>/mask.png``: 8-bit grayscale, 255 for tools and 0
        elsewhere, as the bundle's ``SaveImaged`` writes it. Written atomically; the
        overwrite check is preflight and is not race-proof.

    Raises:
        InvalidInputError: ``overwrite`` is not a bool, ``output_dir`` is a file, the
            mask exists and ``overwrite`` is false, or the image is missing, unreadable
            or not RGB.
        AssetNotReadyError: ``weights_path`` is not a folder, or its
            ``flexibleunet.safetensors`` is missing or does not match the pinned graph.
        MissingDependencyError: Apple Silicon or the Metal GPU is unavailable.
        ModelExecutionError: The forward pass fails.
    """
    image_file, mask_path = _destination(image_path, output_dir, overwrite)
    started = time.perf_counter()
    network, revision = _load_network(weights_path)
    with measure_stage("preprocessing"):
        frame = transforms.read_rgb(image_file)
    return _segment(network, revision, frame, mask_path, started)


class FlexibleUNetModel:
    """One loaded FlexibleUNet reused for serial frames until :meth:`close`.

    Loading, checkpoint admission and graph compilation happen once; each
    :meth:`run` call then has the one-shot :func:`run` contract for a
    single frame. The model owns only the network: frames, logits and masks belong
    to each call. ``weights_revision`` is read at loading, and later edits to the
    checkpoint file do not affect the loaded network. Per-frame
    ``load_inputs_and_weights`` covers reading the frame only. Frames run one at
    a time; MedMLX cohorts bound the sequence length.
    """

    def __init__(self, *, weights_path: str | Path | None = None) -> None:
        """Admit and load the checkpoint, raising like :func:`run`."""
        self._network: FlexibleUNet | None
        self._network, self._revision = _load_network(weights_path)

    def run(
        self, *, image_path: str | Path, output_dir: str | Path, overwrite: bool = False
    ) -> RunResult:
        """Segment one frame with the loaded network; see :func:`run`.

        Raises:
            RuntimeError: The model is closed.
        """
        network = self._network
        if network is None:
            raise RuntimeError("FlexibleUNet model is closed")
        image_file, mask_path = _destination(image_path, output_dir, overwrite)
        started = time.perf_counter()
        with measure_stage("preprocessing"):
            frame = transforms.read_rgb(image_file)
        return _segment(network, self._revision, frame, mask_path, started)

    def close(self) -> None:
        """Release the network; later :meth:`run` calls raise ``RuntimeError``."""
        self._network = None

    def __enter__(self) -> FlexibleUNetModel:
        """Return this model for a ``with`` block that closes it on exit."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the model."""
        self.close()


def load_model(*, weights_path: str | Path | None = None) -> FlexibleUNetModel:
    """Load FlexibleUNet once to segment several frames, or for a MedMLX cohort.

    ``weights_path`` has the meaning it has in :func:`run`. Close the returned
    model, or use it as a context manager, to release it.
    """
    return FlexibleUNetModel(weights_path=weights_path)


@measure_stage("loading")
def _load_network(weights_path: str | Path | None) -> tuple[FlexibleUNet, str | None]:
    """Admit weights, record their revision and load the MLX network."""
    from flexible_unet_mlx.weights import load_network

    weights = weights_file("flexible-unet", weights_path, "flexibleunet.safetensors")
    revision = weights_revision(weights.parent)
    return load_network(weights), revision


def _destination(
    image_path: str | Path, output_dir: str | Path, overwrite: bool
) -> tuple[Path, Path]:
    """Return the image and mask paths after the preflight input and output checks."""
    image_file = input_file("image_path", image_path)
    targets = output_targets(
        output_dir, {"mask": OUTPUT_NAME}, overwrite=overwrite, inputs=[image_file]
    )
    return image_file, targets["mask"]


def _segment(
    network: FlexibleUNet, revision: str | None, frame: FloatArray, mask_path: Path,
    started: float,
) -> RunResult:
    """Predict, restore and publish one read frame; ``started`` precedes the frame read."""
    loaded = time.perf_counter()
    with measure_stage("preprocessing"):
        image = preprocess(frame)
    prepared = time.perf_counter()
    with measure_stage("inference"):
        logits, device = _predict(network, image)
    predicted = time.perf_counter()
    mask = postprocess(logits[0], frame.shape[1:])
    with measure_stage("writing"):
        publish({mask_path: lambda partial: transforms.write_png(partial, mask)})
    finished = time.perf_counter()
    width, height = frame.shape[1:]
    return {
        "outputs": {"mask": mask_path.as_posix()},
        "artifacts": {
            "mask": artifact(
                kind="binary_mask",
                coordinate_space="pixel",
                grid_of="image_path",
                labels=[{"value": value, "name": name} for value, name in LABELS.items()],
            )
        },
        "details": {
            "weights_revision": revision,
            "bundle": BUNDLE,
            "labels": {str(value): name for value, name in LABELS.items()},
            "image_size": {"width": int(width), "height": int(height)},
            "network_input_shape": list(image.shape[2:]),
            "tool_pixels": int(mask.sum()),
            "tool_fraction": round(float(mask.mean()), 6),
            "mlx_device": device,
            "seconds": {
                "load_inputs_and_weights": round(loaded - started, 4),
                "preprocess": round(prepared - loaded, 4),
                "inference": round(predicted - prepared, 4),
                "postprocess_and_write": round(finished - predicted, 4),
            },
            "requires_human_review": True,
        },
    }


def preprocess(frame: FloatArray) -> FloatArray:
    """``Resized([736, 480], "bilinear")`` then ``ScaleIntensityd``.

    Args:
        frame: Float32 ``(3, width, height)`` array of 0-255 values from
            ``transforms.read_rgb``.

    Returns:
        Float32 ``(1, 3, 736, 480)`` in [0, 1]: width resized to 736 and height to 480,
        then one min/max rescale over the whole resized array.
    """
    resized = transforms.resize_bilinear(frame, transforms.SPATIAL_SIZE)
    return transforms.scale_intensity(resized)[None]


def postprocess(logits: FloatArray, size: tuple[int, ...]) -> BoolArray:
    """``Invertd`` (bilinear resize of the logits back), argmax, the tool channel.

    Args:
        logits: Float32 ``(2, 736, 480)`` network logits for one frame (batch axis
            removed); channel 1 is tool.
        size: ``(width, height)`` of the original frame, i.e. ``frame.shape[1:]``.
            Only the first two entries are used.

    Returns:
        Boolean ``(width, height)`` mask, true where the tool channel wins the argmax.
    """
    return transforms.resize_tool_mask(logits, (int(size[0]), int(size[1])))


def _predict(network: FlexibleUNet, image: FloatArray) -> tuple[FloatArray, str]:
    """The bundle's ``SimpleInferer``: one synchronized FP32 forward pass.

    Returns the ``(1, 2, 736, 480)`` logits and the string form of MLX's default device.
    """
    from flexible_unet_mlx.inference import forward_patch

    try:
        logits = forward_patch(network, np.ascontiguousarray(image, dtype=np.float32))
    except (RuntimeError, ValueError) as error:
        raise ModelExecutionError(f"FlexibleUNet MLX inference failed: {error}") from error
    return logits, str(network.mx.default_device())


__all__ = ["MODEL", "OUTPUT_NAME", "FlexibleUNetModel", "load_model", "run"]
