"""Run a bounded async evidence loop with an explicitly injected decision client."""

from __future__ import annotations

import asyncio
import inspect
import ipaddress
import json
import time
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlsplit

from .evidence_prompts import build_decision_messages
from .evidence_schemas import EvidenceAction, EvidenceAssessment, EvidenceLimits
from .evidence_tools import EvidenceTools, validate_evidence_report


class DecisionRunnable(Protocol):
    """Require a cooperative asynchronous structured-output implementation."""

    async def ainvoke(self, messages: list[dict[str, str]]) -> object:
        """Return one action without blocking the event loop."""
        ...


@dataclass(frozen=True)
class DecisionClient:
    """Label trusted injected clients and reject automatic remote-provider use.

    The caller supplies the runnable and its truthful configuration. This is a
    configuration guard, not a sandbox for arbitrary Python supplied by a caller.
    No factory, dotenv, model process or network is initialized here.
    """

    runnable: DecisionRunnable
    provider: str
    base_url: str | None = None

    def __post_init__(self) -> None:
        """Validate the async client and declared provider before any invocation."""
        if not inspect.iscoroutinefunction(getattr(self.runnable, "ainvoke", None)):
            raise ValueError("Decision runnable must implement cooperative async ainvoke")
        if self.provider == "simulation" and self.base_url is None:
            return
        if self.provider != "ollama" or not isinstance(self.base_url, str):
            raise ValueError("Only explicit simulation or local Ollama is supported")
        try:
            url = urlsplit(self.base_url)
            host = url.hostname or ""
            local = host == "localhost" or ipaddress.ip_address(host).is_loopback
            port = url.port
        except ValueError:
            raise ValueError("Ollama endpoint must be a valid loopback URL") from None
        if (not local or url.scheme not in ("http", "https") or url.username is not None
                or url.password is not None or url.query or url.fragment
                or any(c.isspace() or ord(c) < 32 for c in self.base_url)
                or (port is not None and port <= 0)):
            raise ValueError("Ollama endpoint must be an explicit credential-free loopback URL")

    @classmethod
    def simulated(cls, runnable: DecisionRunnable) -> DecisionClient:
        """Mark an explicitly supplied offline simulation, never a default model."""
        return cls(runnable=runnable, provider="simulation")


def _fallback(reason: str) -> EvidenceAssessment:
    """Represent an unfinished assessment without manufacturing evidence."""
    return EvidenceAssessment.model_validate({
        "status": "needs_review", "summary": "Bukti belum dapat disimpulkan; perlu pemeriksaan editor.",
        "findings": [{
            "requirement": "Kebutuhan keahlian dari metadata naskah",
            "status": "needs_review", "explanation": "Penelusuran belum menghasilkan assessment yang terverifikasi.",
            "citations": [], "limitations": [reason],
        }], "limitations": [reason],
    })


def _parse_action(raw: object) -> EvidenceAction:
    """Validate a structured object or JSON string without executing its content."""
    if isinstance(raw, EvidenceAction):
        return EvidenceAction.model_validate(raw.model_dump())
    if isinstance(raw, str):
        if len(raw) > 64000:
            raise ValueError("Model action exceeds its serialized size limit")
        return EvidenceAction.model_validate_json(raw)
    if not isinstance(raw, dict):
        raise ValueError("Model action must be a JSON object")
    return EvidenceAction.model_validate(raw)


async def run_evidence_agent(
    report: dict[str, Any], snapshot: dict[str, Any],
    decision_runnable: DecisionClient | None,
    limits: EvidenceLimits | None = None,
) -> dict[str, Any]:
    """Inspect selectable candidates without changing their baseline scores/order.

    Reads are side-effect free. A process restart before this node checkpoints can
    repeat reads/model requests; completed HITL resumes do not rerun this loop.
    Async clients must honor cancellation; transport timeouts also belong on any
    real provider adapter configured in the separately approved activation stage.
    """
    policy = limits or EvidenceLimits()
    tools = EvidenceTools(snapshot, policy)
    tools.require_report(report)
    started = time.monotonic()
    total_model = 0
    total_tools = 0
    run_timed_out = False
    results: list[dict[str, Any]] = []
    allowed = set(tools.snapshot.candidate_numbers)

    for candidate in (c for c in report["candidates"] if c["reviewer_number"] in allowed):
        number = candidate["reviewer_number"]
        model_calls = 0
        tool_calls = 0
        invalid = 0
        trace: list[dict[str, Any]] = []
        observations: list[dict[str, Any]] = []
        seen: set[str] = set()
        feedback: str | None = None
        assessment: EvidenceAssessment | None = None
        stop = "model_not_configured"

        while decision_runnable is not None:
            remaining_seconds = policy.max_run_seconds - (time.monotonic() - started)
            if run_timed_out or remaining_seconds <= 0:
                stop = "run_timeout"
                break
            if total_model >= policy.max_model_calls_per_run:
                stop = "run_model_budget"
                break
            if model_calls >= policy.max_model_calls_per_candidate:
                stop = "candidate_model_budget"
                break
            remaining = {
                "model_calls": min(policy.max_model_calls_per_candidate - model_calls,
                                   policy.max_model_calls_per_run - total_model),
                "tool_calls": max(0, min(policy.max_tool_calls_per_candidate - tool_calls,
                                         policy.max_tool_calls_per_run - total_tools)),
                "seconds": round(remaining_seconds, 3),
            }
            messages = build_decision_messages(
                report["submission"], candidate, observations, remaining, policy, feedback,
            )
            remaining_seconds = policy.max_run_seconds - (time.monotonic() - started)
            if remaining_seconds <= 0:
                stop = "run_timeout"
                break
            run_limited = remaining_seconds <= policy.model_timeout_seconds
            total_model += 1
            model_calls += 1
            try:
                raw = await asyncio.wait_for(
                    decision_runnable.runnable.ainvoke(messages),
                    timeout=min(policy.model_timeout_seconds, remaining_seconds),
                )
            except TimeoutError:
                # Timers may fire before monotonic advances by one clock tick.
                # A run-limited timeout must remain final for later candidates.
                run_timed_out = run_limited
                stop = "run_timeout" if run_limited else "model_timeout"
                trace.append({"action": "model_error", "status": "error", "error": stop})
                break
            except Exception:
                stop = "model_error"
                trace.append({"action": "model_error", "status": "error", "error": stop})
                break
            if time.monotonic() - started >= policy.max_run_seconds:
                stop = "run_timeout"
                break
            try:
                action = _parse_action(raw)
                if action.action == "finish_evidence":
                    if action.assessment is None:
                        raise ValueError("Finish requires an assessment")
                    tools.validate_assessment(number, action.assessment, observations)
                    assessment = action.assessment
                    trace.append({"action": action.action, "status": "ok", "reason": action.reason})
                    stop = "finished"
                    break

                argument = action.query if action.action == "search_publications" else action.canonical_work_id
                signature = json.dumps([action.action, " ".join(str(argument).casefold().split())])
                if signature in seen:
                    stop = "no_progress"
                    break
                if total_tools >= policy.max_tool_calls_per_run:
                    stop = "run_tool_budget"
                    break
                if tool_calls >= policy.max_tool_calls_per_candidate:
                    stop = "candidate_tool_budget"
                    break
                seen.add(signature)
                total_tools += 1
                tool_calls += 1
                identifier = f"obs-{total_tools}"
                if action.action == "search_publications":
                    if action.query is None:
                        raise ValueError("Search requires query")
                    observation = tools.search_publications(number, action.query, identifier)
                    arguments = {"query": action.query}
                else:
                    if action.canonical_work_id is None:
                        raise ValueError("Read requires work ID")
                    observation = tools.read_publication(number, action.canonical_work_id, identifier)
                    arguments = {"canonical_work_id": action.canonical_work_id}
                observations.append(observation)
                trace.append({
                    "action": action.action, "status": "ok", "reason": action.reason,
                    "arguments": arguments, "observation": observation,
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                })
                feedback = None
            except (ValueError, TypeError, KeyError):
                invalid += 1
                feedback = "Invalid action, arguments or citation. Follow the JSON schema and cite only exact observed read spans."
                trace.append({"action": "invalid_action", "status": "error", "error": "invalid_action_or_citation"})
                if invalid > policy.max_invalid_retries:
                    stop = "invalid_action_limit"
                    break

        completed = assessment or _fallback(stop)
        results.append({
            "reviewer_number": number, "reviewer_name": candidate["reviewer_name"],
            "assessment": completed.model_dump(mode="json"),
            "sources": tools.citation_sources(number, completed),
            "stop_reason": stop, "model_calls": model_calls, "tool_calls": tool_calls,
            "trace": trace,
        })

    result = {
        "schema_version": "1.0", "run_id": tools.snapshot.run_id,
        "submission_fingerprint": tools.snapshot.submission_fingerprint,
        "baseline_fingerprint": tools.snapshot.baseline_fingerprint,
        "corpus_fingerprint": tools.snapshot.corpus_fingerprint,
        "execution_kind": "not_configured" if decision_runnable is None else (
            "simulation" if decision_runnable.provider == "simulation" else "ollama_local"
        ),
        "execution_status": "no_selectable_candidates" if not results else (
            "completed" if all(c["stop_reason"] == "finished" for c in results) else "needs_review"
        ),
        "candidates": results, "limits": policy.model_dump(mode="json"),
        "usage": {"model_calls": total_model, "tool_calls": total_tools,
                  "elapsed_seconds": round(time.monotonic() - started, 3)},
        "coi_status": "not_checked", "non_binding": True, "assignment_executed": False,
        "warnings": [
            "Evidence does not change baseline scores, ordering or selectable reviewers.",
            "Exact quotations do not establish correctness of the expertise interpretation; editor assessment is required.",
            "Sources describe the run snapshot; changed publication/ownership data requires a new run.",
        ] + (["Simulation verifies code paths, not real-model quality."]
             if decision_runnable is not None and decision_runnable.provider == "simulation" else []),
    }
    validate_evidence_report(report, snapshot, result)
    return result
