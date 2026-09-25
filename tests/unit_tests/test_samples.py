"""Ensure the sample Studio input files stay valid against the schemas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent
from agent.desk_check.rules import run_deterministic_checks
from agent.desk_check.schemas import CheckStatus, Submission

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


def test_compliant_sample_passes_automated_rules() -> None:
    """The primary Studio sample should demonstrate a compliant submission."""
    data = json.loads(
        (SAMPLES_DIR / "desk_check_input.json").read_text(encoding="utf-8")
    )
    result = run_deterministic_checks(Submission.model_validate(data["submission"]))

    automated = [
        finding
        for finding in result.findings
        if finding.status != CheckStatus.NEEDS_REVIEW
    ]
    assert automated
    assert all(finding.status == CheckStatus.PASS for finding in automated)
