"""Immutable released-source graph specification."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import cast

from flexible_unet_mlx._typing import Specification


@cache
def specification() -> Specification:
    """Return the cached pinned graph specification parsed from ``specification.json``.

    The parsed mapping is cached across calls; callers must treat it as read-only.
    """
    return cast(Specification, json.loads(Path(__file__).with_suffix(".json").read_text()))
