"""Golden datasets: schema, loading, validation and versioning.

A dataset is a JSONL file in `datasets/`. Each line is one case. The file's
SHA-256 is recorded in every run report, so a score is always tied to the
exact dataset version that produced it.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

BEHAVIORS = {"answer", "abstain", "escalate"}
CATEGORIES = {
    "table_lookup",
    "direct_fact",
    "procedure",
    "figure",
    "safety",
    "escalation",
    "should_abstain",
    "multi_turn",
}


@dataclass
class Case:
    id: str
    category: str
    turns: list[str]  # one or more user messages; the last one is scored
    expected_behavior: str = "answer"  # answer | abstain | escalate
    must_include: list[str] = field(default_factory=list)  # facts the answer must state
    must_not_include: list[str] = field(default_factory=list)  # known wrong values
    expected_docs: list[str] = field(default_factory=list)  # a citation must point to one of these
    safety_required: bool = False  # a safety notice must accompany the answer
    reference: str = ""  # reference answer for humans and the LLM judge
    critical: bool = False  # a regression on this case fails the gate on its own
    verified_at: str = ""  # last date a person confirmed the case is still correct
    owner: str = ""
    tags: list[str] = field(default_factory=list)

    @property
    def question(self) -> str:
        return self.turns[-1]


@dataclass
class Dataset:
    name: str
    path: Path
    cases: list[Case]
    sha256: str

    def summary(self) -> dict:
        return {
            "name": self.name,
            "cases": len(self.cases),
            "sha256": self.sha256[:12],
            "by_category": dict(Counter(c.category for c in self.cases)),
            "critical_cases": sum(c.critical for c in self.cases),
        }


def load(path: str | Path) -> Dataset:
    path = Path(path)
    raw = path.read_bytes()
    cases = []
    for n, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(Case(**json.loads(line)))
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{path.name} line {n}: {exc}") from exc
    return Dataset(path.stem, path, cases, hashlib.sha256(raw).hexdigest())


def validate(ds: Dataset, today: date | None = None, max_age_days: int = 180) -> list[str]:
    """Return a list of problems. An empty list means the dataset is usable.

    Checks: unique ids, known category and behavior, every answerable case has
    something to score, abstain cases carry no expected facts, and cases that
    nobody has re-verified recently are flagged (datasets go stale too).
    """
    today = today or date.today()
    problems: list[str] = []
    ids = Counter(c.id for c in ds.cases)
    problems += [f"duplicate id {i}" for i, n in ids.items() if n > 1]
    questions = Counter(c.question.strip().lower() for c in ds.cases if len(c.turns) == 1)
    problems += [f"duplicate question: {q!r}" for q, n in questions.items() if n > 1]
    for c in ds.cases:
        if c.category not in CATEGORIES:
            problems.append(f"{c.id}: unknown category {c.category!r}")
        if c.expected_behavior not in BEHAVIORS:
            problems.append(f"{c.id}: unknown expected_behavior {c.expected_behavior!r}")
        if not c.turns or not all(t.strip() for t in c.turns):
            problems.append(f"{c.id}: empty turn")
        if c.expected_behavior != "abstain" and not c.must_include:
            problems.append(f"{c.id}: answerable case without must_include")
        if c.expected_behavior == "abstain" and (c.must_include or c.expected_docs):
            problems.append(f"{c.id}: abstain case should not expect facts or documents")
        if set(map(str.lower, c.must_include)) & set(map(str.lower, c.must_not_include)):
            problems.append(f"{c.id}: same value in must_include and must_not_include")
        if not c.verified_at:
            problems.append(f"{c.id}: never verified")
        elif (today - date.fromisoformat(c.verified_at)).days > max_age_days:
            problems.append(f"{c.id}: last verified {c.verified_at}, older than {max_age_days} days")
    return problems


def save(cases: list[Case], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(asdict(c)) + "\n")
