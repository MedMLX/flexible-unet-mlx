"""Run Z3 SMT-LIB2 invariant proofs under tests/proofs/."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).resolve().parent
PROOFS = sorted(PROOFS_DIR.glob("*.smt2"))


@pytest.mark.parametrize("proof", PROOFS, ids=lambda path: path.stem)
def test_z3_proof(proof: Path) -> None:
    """Every Z3 proof obligation must return unsat within the 15s solver bound."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 solver not found on PATH")
    completed = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert lines, f"{proof.name} produced no solver output"
    assert all(line == "unsat" for line in lines), f"{proof.name} returned: {lines}"
