"""Read and search only frozen eligible publication evidence, without I/O."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .baseline import tokenize
from .evidence_schemas import (
    EvidenceAssessment,
    EvidenceLimits,
    EvidenceSnapshot,
    PublicationSource,
)


def fingerprint(value: object) -> str:
    """Hash canonical JSON to detect changed inputs, not to certify source truth."""
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def selectable_numbers(report: dict[str, Any]) -> list[int]:
    """Preserve the existing returned-positive-candidate selection gate."""
    return [c["reviewer_number"] for c in report["candidates"]
            if c["status"] == "matched" and c["score"] > 0]


def _source_payload(row: dict[str, Any]) -> dict[str, Any]:
    """Retain only publication text and its recorded ownership provenance."""
    return {
        "reviewer_number": row["reviewer_number"],
        "canonical_work_id": row["canonical_work_id"],
        "title": row["title"], "abstract": row["abstract"] or "",
        "abstract_status": row["abstract_status"], "year": row.get("year"),
        "doi": row.get("doi"), "url": row["url"],
        "ownership": {
            "status": row["status"], "stale": bool(row["stale"]),
            "examiner": row.get("examiner"), "reason": row.get("human_reason"),
            "decided_at": row.get("decided_at"), "evidence_urls": row.get("evidence_urls", []),
        },
    }


def build_evidence_snapshot(
    ranking_snapshot: dict[str, Any], report: dict[str, Any], *, run_id: str,
) -> dict[str, Any]:
    """Freeze permitted sources from the same rows used by the baseline."""
    selected = set(report["selected_reviewers"])
    permitted = selectable_numbers(report)
    eligible = sorted(
        (_source_payload(row) for row in ranking_snapshot["rows"]
         if row["reviewer_number"] in selected and row["status"] == "confirmed" and not row["stale"]),
        key=lambda row: (row["reviewer_number"], row["canonical_work_id"]),
    )
    publications = [row | {"source_fingerprint": fingerprint(row)} for row in eligible
                    if row["reviewer_number"] in permitted]
    return EvidenceSnapshot.model_validate({
        "schema_version": "1.0", "run_id": run_id,
        "submission_fingerprint": fingerprint(report["submission"]),
        "baseline_fingerprint": fingerprint(report),
        "corpus_fingerprint": fingerprint(eligible),
        "candidate_numbers": permitted, "publications": publications,
    }).model_dump(mode="json")


class EvidenceTools:
    """Bind every operation to the allowed candidate and an immutable text copy."""

    def __init__(self, snapshot: dict[str, Any], limits: EvidenceLimits | None = None) -> None:
        """Validate source fingerprints before exposing any publication operation."""
        self.snapshot = EvidenceSnapshot.model_validate(snapshot)
        self.limits = limits or EvidenceLimits()
        self._sources: dict[tuple[int, str], PublicationSource] = {}
        for source in self.snapshot.publications:
            if fingerprint(source.model_dump(exclude={"source_fingerprint"})) != source.source_fingerprint:
                raise ValueError("Publication source fingerprint changed")
            self._sources[(source.reviewer_number, source.canonical_work_id)] = source

    def require_report(self, report: dict[str, Any]) -> None:
        """Reject a report or candidate list from another input, version or run."""
        if (fingerprint(report) != self.snapshot.baseline_fingerprint
                or fingerprint(report["submission"]) != self.snapshot.submission_fingerprint
                or selectable_numbers(report) != self.snapshot.candidate_numbers):
            raise ValueError("Evidence snapshot does not match the baseline report")

    def _candidate(self, number: int) -> None:
        if type(number) is not int or number not in self.snapshot.candidate_numbers:
            raise ValueError("Reviewer is outside the selectable candidate set")

    def _source(self, number: int, work: str) -> PublicationSource:
        self._candidate(number)
        if type(work) is not str or (number, work) not in self._sources:
            raise ValueError("Publication is outside this candidate's eligible snapshot")
        return self._sources[(number, work)]

    @staticmethod
    def _observation_id(identifier: str) -> None:
        if type(identifier) is not str or re.fullmatch(r"obs-[1-9][0-9]*", identifier) is None:
            raise ValueError("Observation identifier is invalid")

    def search_publications(self, number: int, query: str, observation_id: str) -> dict[str, Any]:
        """Search the active candidate's texts using deterministic lexical overlap."""
        self._candidate(number)
        self._observation_id(observation_id)
        if type(query) is not str or not query.strip() or len(query) > self.limits.query_max_chars:
            raise ValueError("Search query is blank or exceeds its character limit")
        terms = set(tokenize(query))
        matches: list[tuple[int, PublicationSource, list[str]]] = []
        for (reviewer, _), source in self._sources.items():
            if reviewer != number:
                continue
            overlap = sorted(terms & set(tokenize(source.title + " " + source.abstract)))
            if overlap:
                matches.append((len(overlap), source, overlap))
        matches.sort(key=lambda item: (-item[0], item[1].canonical_work_id))
        return {
            "action": "search_publications", "observation_id": observation_id,
            "reviewer_number": number, "query": query,
            "results": [{
                "canonical_work_id": source.canonical_work_id, "title": source.title[:240],
                "snippet": (source.abstract or source.title)[:240],
                "abstract_status": "available" if source.abstract else "title_only",
                "matched_terms": overlap, "source_fingerprint": source.source_fingerprint,
            } for _, source, overlap in matches[:self.limits.search_limit]],
            "truncated_results": len(matches) > self.limits.search_limit,
            "limitation": "Search order is lexical navigation, not a new reviewer ranking; read a work before citing it.",
        }

    def read_publication(self, number: int, work: str, observation_id: str) -> dict[str, Any]:
        """Return bounded title/abstract spans without inventing missing text."""
        self._observation_id(observation_id)
        source = self._source(number, work)
        title_end = min(len(source.title), self.limits.read_max_chars)
        remaining = self.limits.read_max_chars - title_end

        def span(text: str, maximum: int) -> dict[str, Any]:
            end = min(len(text), maximum)
            return {"text": text[:end], "start": 0, "end": end, "truncated": end < len(text)}

        return {
            "action": "read_publication", "observation_id": observation_id,
            "reviewer_number": number, "canonical_work_id": source.canonical_work_id,
            "source_fingerprint": source.source_fingerprint,
            "title": span(source.title, title_end),
            "abstract": span(source.abstract, remaining) if source.abstract else None,
            "abstract_status": "available" if source.abstract else "title_only",
            "year": source.year, "doi": source.doi, "url": source.url,
        }

    def validate_assessment(
        self, number: int, assessment: EvidenceAssessment, observations: list[dict[str, Any]],
    ) -> None:
        """Verify each quote against its owned source and actual read observation."""
        self._candidate(number)
        observed = {o["observation_id"]: o for o in observations if o.get("action") == "read_publication"}
        for finding in assessment.findings:
            for citation in finding.citations:
                source = self._source(number, citation.canonical_work_id)
                observation = observed.get(citation.observation_id)
                if (observation is None or observation.get("reviewer_number") != number
                        or observation.get("canonical_work_id") != citation.canonical_work_id
                        or observation.get("source_fingerprint") != source.source_fingerprint
                        or citation.source_fingerprint != source.source_fingerprint):
                    raise ValueError("Citation has no matching eligible read observation")
                text = getattr(source, citation.field)
                span = observation.get(citation.field)
                if (not isinstance(span, dict) or citation.start < span["start"]
                        or citation.end > span["end"] or citation.end > len(text)
                        or text[citation.start:citation.end] != citation.quote
                        or span["text"][citation.start - span["start"]:citation.end - span["start"]] != citation.quote):
                    raise ValueError("Citation is outside the observed text or differs from the source")

    def citation_sources(self, number: int, assessment: EvidenceAssessment) -> list[dict[str, Any]]:
        """Attach provenance from stored records, never URLs generated by the model."""
        works = sorted({c.canonical_work_id for f in assessment.findings for c in f.citations})
        return [self._source(number, work).model_dump(mode="json", exclude={"abstract"}) for work in works]


def validate_evidence_report(
    baseline: dict[str, Any], snapshot: dict[str, Any], evidence: dict[str, Any],
) -> None:
    """Recheck bindings and citations before presenting or finalizing HITL output."""
    tools = EvidenceTools(snapshot)
    tools.require_report(baseline)
    if (evidence.get("schema_version") != "1.0" or evidence.get("coi_status") != "not_checked"
            or evidence.get("non_binding") is not True or evidence.get("assignment_executed") is not False):
        raise ValueError("Evidence cannot claim COI clearance or editorial authority")
    for key in ("run_id", "submission_fingerprint", "baseline_fingerprint", "corpus_fingerprint"):
        if evidence.get(key) != getattr(tools.snapshot, key):
            raise ValueError("Evidence belongs to another input, snapshot or execution")
    candidates = evidence.get("candidates")
    if (not isinstance(candidates, list)
            or [c.get("reviewer_number") for c in candidates] != tools.snapshot.candidate_numbers):
        raise ValueError("Evidence cannot add, remove or reorder candidates")
    for candidate in candidates:
        number = candidate["reviewer_number"]
        assessment = EvidenceAssessment.model_validate(candidate["assessment"])
        observations = [entry["observation"] for entry in candidate["trace"]
                        if entry.get("status") == "ok" and "observation" in entry]
        tools.validate_assessment(number, assessment, observations)
        if candidate.get("sources") != tools.citation_sources(number, assessment):
            raise ValueError("Evidence provenance differs from the frozen source")
