"""Contract cases for package A; not executed by the coding agent."""

import pytest
from pydantic import ValidationError

from agent.reviewer_matching.evidence_schemas import (
    EvidenceAction,
    EvidenceAssessment,
    EvidenceCitation,
    EvidenceLimits,
)


@pytest.mark.parametrize("payload", [
    {"action": "shell", "reason": "SYNTHETIC"},
    {"action": "search_publications", "reason": "SYNTHETIC", "query": ""},
    {"action": "read_publication", "reason": "SYNTHETIC", "canonical_work_id": "../W1"},
    {"action": "read_publication", "reason": "SYNTHETIC", "canonical_work_id": "W1", "query": "vision"},
    {"action": "read_publication", "reason": "SYNTHETIC", "canonical_work_id": "W1", "reviewer_number": 99},
    {"action": "finish_evidence", "reason": "SYNTHETIC"},
])
def test_only_typed_allowlisted_actions_are_accepted(payload):
    with pytest.raises(ValidationError):
        EvidenceAction.model_validate(payload)


@pytest.mark.parametrize("change", [
    {"start": True}, {"start": -1}, {"end": 0}, {"quote": " "},
    {"source_fingerprint": "unverified"}, {"observation_id": "search-1"},
])
def test_citations_require_real_ranges_and_source_identifiers(change):
    fields = dict(
        canonical_work_id="W1", field="title", quote="vision", start=0, end=6,
        observation_id="obs-1", source_fingerprint="a" * 64,
    )
    with pytest.raises(ValidationError):
        EvidenceCitation.model_validate(fields | change)


def test_supported_assessment_cannot_have_no_supporting_citation():
    with pytest.raises(ValidationError):
        EvidenceAssessment.model_validate({
            "status": "supported", "summary": "SYNTHETIC claim",
            "findings": [{
                "requirement": "vision", "status": "supported",
                "explanation": "SYNTHETIC explanation", "citations": [],
            }],
        })


@pytest.mark.parametrize("field,value", [
    ("max_tool_calls_per_run", 0), ("max_model_calls_per_candidate", True),
    ("max_run_seconds", float("inf")), ("model_timeout_seconds", -1.0),
    ("query_max_chars", "300"), ("max_invalid_retries", -1),
])
def test_limits_are_strict_finite_and_positive(field, value):
    with pytest.raises(ValidationError):
        EvidenceLimits.model_validate({field: value})


@pytest.mark.parametrize("prefix", ["agent", "langgraph.templates.agent"])
def test_evidence_imports_do_not_initialize_configuration_or_network(prefix):
    from tests.unit_tests.test_reviewer_cli_isolation import guarded_child

    code = f"""
import importlib
for suffix in ('evidence_schemas', 'evidence_tools', 'evidence_prompts', 'evidence_agent', 'graph'):
    importlib.import_module({prefix!r} + '.reviewer_matching.' + suffix)
assert 'agent.config' not in sys.modules
assert 'agent.llm' not in sys.modules
"""
    result = guarded_child(code)
    assert result.returncode == 0, result.stderr
