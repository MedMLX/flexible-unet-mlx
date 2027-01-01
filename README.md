<div align="center">

# FlexibleUNet

Segment surgical instruments in endoscopy images.

[![PyPI](https://img.shields.io/pypi/v/flexible-unet-mlx)](https://pypi.org/project/flexible-unet-mlx/)
[![Python](https://img.shields.io/pypi/pyversions/flexible-unet-mlx)](https://pypi.org/project/flexible-unet-mlx/)
[![Downloads](https://raw.githubusercontent.com/MedMLX/.github/badges/flexible-unet-mlx.svg)](https://github.com/MedMLX/.github/blob/badges/README.md)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](https://github.com/MedMLX/flexible-unet-mlx/blob/v0.4.4/LICENSE)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-MLX-black?logo=apple)](https://github.com/ml-explore/mlx)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-weights-yellow)](https://huggingface.co/MedMLX/flexible-unet-effnetb2-mlx)
[![MedMLX](https://img.shields.io/badge/MedMLX-A51C30)](https://github.com/MedMLX/medmlx)

<a href="https://medmlx.org/models/flexible-unet-mlx/"><img src="https://raw.githubusercontent.com/MedMLX/flexible-unet-mlx/main/docs/example.jpg" alt="Endoscopy frame and the predicted surgical instrument mask with the reference outline" width="100%"></a>

<sub>Frame and reference outline from [Kvasir-Instrument](https://datasets.simula.no/kvasir-instrument/), for research and education.</sub>

[Model guide](https://medmlx.org/models/flexible-unet-mlx/) · [Get started with MedMLX](https://medmlx.org/get-started/) · [Weights](https://huggingface.co/MedMLX/flexible-unet-effnetb2-mlx) · [Original model](https://github.com/Project-MONAI/model-zoo)

</div>

| Input | Output |
| :--- | :--- |
| RGB image | Tool mask at the original size |

| Model | Weights download | Peak MLX memory | Measured on |
| :--- | ---: | ---: | :--- |
| `flexible-unet` | 46 MB | 0.67 GB | 768×576 endoscopy frame |

## Install

Use Python 3.13 or 3.14 on an Apple Silicon Mac with Metal. In a fresh project folder,
create a virtual environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install "flexible-unet-mlx>=0.4.4"
```

## Run

```python
from flexible_unet_mlx import run

result = run(image_path="frame.jpg", output_dir="out")
print(result["outputs"]["mask"])
```

Weights download from `MedMLX/flexible-unet-effnetb2-mlx` on first use; `medmlx setup flexible-unet`,
from the [MedMLX](https://github.com/MedMLX/flexible-unet-mlx#use-with-medmlx)
install, downloads them ahead of time. For local weights, pass the folder containing
`flexibleunet.safetensors` as `weights_path`.

To segment a sequence of frames with one loaded network, use `load_model`. Each
`model.run` call takes the same image, output and overwrite arguments as `run`:

```python
from flexible_unet_mlx import load_model

with load_model() as model:
    for frame in ["frame1", "frame2"]:
        model.run(image_path=f"{frame}.jpg", output_dir=f"out/{frame}")
```

### Inputs and outputs

| Argument | Meaning |
| --- | --- |
| `image_path` | One RGB frame Pillow can read. Convert grayscale and RGBA images to RGB first. |
| `output_dir` | Directory for `mask.png`, created if missing |
| `weights_path` | Optional folder containing `flexibleunet.safetensors` |
| `overwrite` | `False` by default; an existing mask is replaced only when `True` |

This 2D model reads images, not NIfTI volumes.

- **Mask:** `out/mask.png`, an 8-bit grayscale mask at the original frame size: 255
  for tools and 0 for background.
- **Return value:** `{"outputs": {"mask": path}, "artifacts": {"mask": ...}, "details": {...}}`:
  the `mask` artifact names the labels and the frame grid it is on, and `details` holds run
  metadata.

| Error | Raised when |
| :--- | :--- |
| `InvalidInputError` | A frame is invalid |
| `AssetNotReadyError` | Weights are missing or mismatched |
| `ModelExecutionError` | Inference fails |
| `MissingDependencyError` | The native runtime is missing |

### Python API

```python
from pathlib import Path

import numpy as np
from flexible_unet_mlx import forward_patch, load_network

network = load_network(Path("flexibleunet.safetensors"))
logits = forward_patch(network, np.zeros((1, 3, 736, 480), dtype=np.float32))
```

- `forward_patch` takes finite float32 `(B, 3, 736, 480)` frames, whose spatial axes are
  width and height as the bundle's reader returns them, and returns raw
  `(B, 2, 736, 480)` logits; channel 1 is the tool class.
- To match `run`, resize the RGB frame to 736 pixels wide by 480 high with bilinear
  interpolation. Scale the whole resized frame to `[0, 1]` using one minimum and
  maximum across all channels. Resize both logits back to the original frame
  before taking the channel argmax.
- `FlexibleUNet(weights, mx=mx)` runs on MLX arrays directly.
- `load_network` checks names, shapes, dtypes and finite values.

## Use with MedMLX

Follow the [MedMLX MCP setup guide](https://github.com/MedMLX/medmlx/blob/main/docs/mcp.md) to run `flexible-unet` from an MCP client. Weights download on first use.

For the CLI and MCP server, install the `segment` group in an isolated tool
environment. Skip the install if you already have `medmlx[all,mcp]`.

```sh
uv tool install --python 3.13 "medmlx[segment,mcp]>=0.18.0"
medmlx doctor flexible-unet
medmlx describe flexible-unet
```

Inspect `outputs/cli-tools/mask.png` over the original RGB frame. White pixels mark instruments.

```sh
medmlx run flexible-unet image_path=frame.jpg output_dir=outputs/cli-tools
```

## License

[Apache-2.0](https://github.com/MedMLX/flexible-unet-mlx/blob/v0.4.4/LICENSE). See [third-party notices](https://github.com/MedMLX/flexible-unet-mlx/blob/v0.4.4/THIRD_PARTY_NOTICES.md). Model weights retain their publisher terms.
