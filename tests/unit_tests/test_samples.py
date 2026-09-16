"""Ensure the sample Studio input files stay valid against the schemas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent
from agent.schemas import Submission

SAMPLES_DIR = Path(agent.__file__).resolve().parent / "data" / "samples"


@pytest.mark.parametrize(
    "name",
    ["desk_check_input.json", "desk_check_input_out_of_scope.json"],
)
def test_sample_inputs_validate(name: str) -> None:
    """Each sample file must wrap a valid ``Submission`` under ``submission``."""
    data = json.loads((SAMPLES_DIR / name).read_text(encoding="utf-8"))
    submission = Submission.model_validate(data["submission"])
    assert submission.submission_id
