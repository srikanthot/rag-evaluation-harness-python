"""Systems under test.

Every target receives a question (plus a session id for multi-turn cases) and
returns an `AgentResponse`. Three adapters are provided:

* `HttpTarget`     any chat API; defaults match the technical-manuals RAG service
                   (`POST /chat` -> answer, citations, abstained, escalate, ...)
* `PythonTarget`   a function `module:attr(question, session_id) -> dict`
* `ReplayTarget`   recorded responses from a JSONL file (for deterministic CI or
                   for scoring outputs produced elsewhere)
"""

from __future__ import annotations

import importlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import requests

DOC_ID_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{2,}-[A-Z]{2}-\d{3})(?!\d)")


@dataclass
class Citation:
    source: str
    doc_id: str | None
    snippet: str = ""
    kind: str = ""


@dataclass
class AgentResponse:
    answer: str
    abstained: bool = False
    escalate: bool = False
    safety_notice: str | None = None
    citations: list[Citation] = field(default_factory=list)
    retrieved_docs: list[str] = field(default_factory=list)  # in rank order, for retrieval metrics
    latency_ms: float = 0.0
    error: str | None = None


def from_payload(p: dict, latency_ms: float = 0.0) -> AgentResponse:
    """Normalise a response dict. Accepts the manuals-RAG schema and common
    alternatives (`response`, `output`, `sources`)."""
    answer = p.get("answer") or p.get("response") or p.get("output") or ""
    cites = []
    for c in p.get("citations") or p.get("sources") or []:
        if isinstance(c, str):
            c = {"citation": c}
        source = c.get("citation") or c.get("source") or c.get("title") or ""
        m = DOC_ID_RE.search(source) or DOC_ID_RE.search(c.get("chunk_id", ""))
        cites.append(
            Citation(source, m.group(1) if m else c.get("doc_id"), c.get("snippet", ""), c.get("chunk_type", ""))
        )
    retrieved = []
    for r in (p.get("trace") or {}).get("retrieved", []):
        m = DOC_ID_RE.search(r.get("chunk_id", ""))
        if m:
            retrieved.append(m.group(1))
    return AgentResponse(
        answer=answer,
        abstained=bool(p.get("abstained", False)),
        escalate=bool(p.get("escalate", False)),
        safety_notice=p.get("safety_notice"),
        citations=cites,
        retrieved_docs=retrieved,
        latency_ms=latency_ms,
    )


class Target(Protocol):
    name: str

    def ask(self, question: str, session_id: str, case_id: str = "", turn: int = 0) -> AgentResponse: ...


class HttpTarget:
    def __init__(self, url: str, timeout: float = 60.0, headers: dict | None = None):
        self.url, self.timeout, self.headers = url, timeout, headers or {}
        self.name = url

    def ask(self, question: str, session_id: str, case_id: str = "", turn: int = 0) -> AgentResponse:
        t0 = time.perf_counter()
        try:
            r = requests.post(
                self.url,
                json={"question": question, "session_id": session_id},
                timeout=self.timeout,
                headers=self.headers,
            )
            r.raise_for_status()
            return from_payload(r.json(), (time.perf_counter() - t0) * 1000)
        except (requests.RequestException, ValueError) as exc:
            return AgentResponse("", error=f"{type(exc).__name__}: {exc}", latency_ms=(time.perf_counter() - t0) * 1000)


class PythonTarget:
    def __init__(self, spec: str):
        module, _, attr = spec.partition(":")
        obj = importlib.import_module(module)
        for part in attr.split("."):
            obj = getattr(obj, part)
        self.fn = obj
        self.name = spec

    def ask(self, question: str, session_id: str, case_id: str = "", turn: int = 0) -> AgentResponse:
        t0 = time.perf_counter()
        try:
            return from_payload(self.fn(question, session_id), (time.perf_counter() - t0) * 1000)
        except Exception as exc:  # the system under test must not crash the harness
            return AgentResponse("", error=f"{type(exc).__name__}: {exc}", latency_ms=(time.perf_counter() - t0) * 1000)


class ReplayTarget:
    """Lines: {"case_id": "...", "turn": 0, "response": {...}}"""

    def __init__(self, path: str | Path):
        self.name = f"replay:{Path(path).name}"
        self.responses = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                self.responses[(rec["case_id"], rec.get("turn", 0))] = rec["response"]

    def ask(self, question: str, session_id: str, case_id: str = "", turn: int = 0) -> AgentResponse:
        payload = self.responses.get((case_id, turn))
        if payload is None:
            return AgentResponse("", error=f"no recorded response for {case_id} turn {turn}")
        return from_payload(payload)


def make_target(spec: str) -> Target:
    if spec.startswith(("http://", "https://")):
        return HttpTarget(spec)
    if spec.startswith("replay:"):
        return ReplayTarget(spec.removeprefix("replay:"))
    if spec.startswith("reference:"):
        from agenteval.reference_agent.agent import ReferenceAgent

        agent = ReferenceAgent.from_profile(spec.removeprefix("reference:"))
        t = PythonTarget.__new__(PythonTarget)
        t.fn, t.name = agent.ask, spec
        return t
    return PythonTarget(spec)
