"""Probe Metal in a child process so host checks can collect safely."""

from __future__ import annotations

import platform
import subprocess
import sys
from typing import cast

import pytest
from medmlx_core.runtime import import_mlx, require_mlx_device
from medmlx_core.typing import MlxRuntime


@pytest.fixture(scope="session")
def mx() -> MlxRuntime:
    """Admit the Apple Silicon Metal runtime or skip native tests when unavailable."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        require_mlx_device("mlx")
    code = "import mlx.core as mx; raise SystemExit(0 if mx.metal.is_available() else 1)"
    probe = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if probe.returncode:
        pytest.skip(
            f"Native MLX runtime unavailable (probe exit {probe.returncode}); requires Metal"
        )
    require_mlx_device("mlx")
    return cast(MlxRuntime, import_mlx())
