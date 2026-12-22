"""Run a dataset against a target and build a report.

Multi-turn cases are replayed turn by turn in one session; only the last
turn is scored. Cases run in parallel threads; turns within a case are
sequential.
"""

from __future__ import annotations

import platform
import statistics
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from agenteval import __version__
from agenteval.dataset import Case, Dataset
from agenteval.scorers import DIMENSIONS, behavior_of, passed, retrieval_hit, score_all
from agenteval.targets import AgentResponse, Target


def run_case(target: Target, case: Case) -> dict:
    session = f"eval-{case.id}-{uuid.uuid4().hex[:8]}"
    resp: AgentResponse | None = None
    for turn, msg in enumerate(case.turns):
        resp = target.ask(msg, session, case.id, turn)
    assert resp is not None
    scores = score_all(case, resp)
    return {
        "id": case.id,
        "category": case.category,
        "critical": case.critical,
        "question": case.question,
        "turns": len(case.turns),
        "expected_behavior": case.expected_behavior,
        "behavior": behavior_of(resp),
        "passed": passed(scores),
        "scores": {k: round(v.value, 3) for k, v in scores.items()},
        "reasons": {k: v.reason for k, v in scores.items() if v.value < 0.99},
        "retrieval_hit": retrieval_hit(case, resp),
        "latency_ms": round(resp.latency_ms, 1),
        "answer": resp.answer,
        "citations": [c.source for c in resp.citations],
        "safety_notice": resp.safety_notice,
        "error": resp.error,
    }


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    k = max(0, min(len(values) - 1, round(q * (len(values) - 1))))
    return round(values[k], 1)


def aggregate(results: list[dict]) -> dict:
    n = len(results)
    metrics = {d: round(statistics.mean(r["scores"][d] for r in results), 3) for d in DIMENSIONS}
    hits = [r["retrieval_hit"] for r in results if r["retrieval_hit"] is not None]
    by_cat: dict[str, list[dict]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r)
    lat = [r["latency_ms"] for r in results]
    return {
        "cases": n,
        "pass_rate": round(sum(r["passed"] for r in results) / n, 3) if n else 0.0,
        "critical_pass_rate": round(
            sum(r["passed"] for r in results if r["critical"]) / max(1, sum(r["critical"] for r in results)), 3
        ),
        "metrics": metrics,
        "retrieval_hit_rate": round(statistics.mean(hits), 3) if hits else None,
        "errors": sum(1 for r in results if r["error"]),
        "latency_ms": {"p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95)},
        "by_category": {
            c: {"cases": len(rs), "pass_rate": round(sum(r["passed"] for r in rs) / len(rs), 3)}
            for c, rs in sorted(by_cat.items())
        },
    }


def run(dataset: Dataset, target: Target, workers: int = 4, label: str = "") -> dict:
    started = datetime.now(UTC)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda c: run_case(target, c), dataset.cases))
    return {
        "run_id": started.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6],
        "label": label or target.name,
        "started_at": started.isoformat(timespec="seconds"),
        "duration_s": round((datetime.now(UTC) - started).total_seconds(), 2),
        "target": target.name,
        "dataset": dataset.summary(),
        "environment": {"agenteval": __version__, "python": platform.python_version()},
        "summary": aggregate(results),
        "results": results,
    }
