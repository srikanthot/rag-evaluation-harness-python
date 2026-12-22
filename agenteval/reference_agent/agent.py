"""A small, self-contained RAG agent used as the default system under test.

It exists so the harness can run anywhere (CI included) without a deployed
service, and so the effect of a bad change can be demonstrated: the
`degraded` profile switches off three safeguards the way a careless prompt or
config change would, and the regression gate catches it.

Profiles
    baseline   confidence gate, numeric grounding, safety notices, escalation, follow-up rewriting
    degraded   low confidence threshold, no numeric grounding, no safety notices, no follow-ups
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

KB_PATH = Path(__file__).with_name("kb.json")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[./-][a-z0-9]+)*")
NUMBER_RE = re.compile(r"^\d+(\.\d+)?$")
STOP = set(
    "a an the of to and or is are was were be been in on at for with that this it as by from what which who how "
    "when where do does should i we you my our can have has used use me about there any one many much "
    "need tell walk through".split()
)
ESCALATE_RE = re.compile(r"(engineering review|notify engineering|approval from|notify the system operator)", re.I)
WARNING_RE = re.compile(r"WARNING:[^.]*\.(?:[^.]*\.)?")
PROCEDURE_Q_RE = re.compile(r"\b(how do i|steps|procedure|walk me through|what should i do)\b", re.I)
SAFETY_TEXT_RE = re.compile(r"(WARNING|arc-flash|lockout|LOTO|energized)", re.I)
FOLLOWUP_RE = re.compile(r"^(and|what about|how about)\b", re.I)
ABSTAIN = "I could not find enough evidence in the manuals to answer that."


def _stem(t: str) -> str:
    """Very light suffix stripping so "sampled"/"sample" and "refusing"/"refuse" meet."""
    if not t.isalpha() or len(t) <= 4:
        return t
    for suffix in ("ing", "ed", "es", "s"):
        if t.endswith(suffix) and len(t) - len(suffix) >= 3 and not t.endswith("ss"):
            t = t[: -len(suffix)]
            break
    return t[:-1] if t.endswith("e") and len(t) > 4 else t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


@dataclass(frozen=True)
class Profile:
    min_confidence: float = 0.35
    numeric_grounding: bool = True
    safety_notices: bool = True
    escalation: bool = True
    follow_ups: bool = True
    top_k: int = 4


PROFILES = {
    "baseline": Profile(),
    "degraded": Profile(min_confidence=0.1, numeric_grounding=False, safety_notices=False, follow_ups=False),
}


class ReferenceAgent:
    def __init__(self, profile: Profile):
        self.p = profile
        self.passages = json.loads(KB_PATH.read_text())["passages"]
        docs = [tokenize(f"{x['title']} {x['section']} {x['text']}") for x in self.passages]
        self.token_sets = [set(d) for d in docs]
        self.bm25 = BM25Okapi(docs)
        df: dict[str, int] = defaultdict(int)
        for d in self.token_sets:
            for t in d:
                df[t] += 1
        n = len(docs)
        self.idf = {t: math.log(1 + n / c) for t, c in df.items()}
        self.idf_unknown = max(self.idf.values()) + 1
        self.history: dict[str, list[str]] = defaultdict(list)

    @classmethod
    def from_profile(cls, name: str) -> ReferenceAgent:
        if name not in PROFILES:
            raise ValueError(f"unknown profile {name!r}; choose from {sorted(PROFILES)}")
        return cls(PROFILES[name])

    def _coverage(self, q: list[str], i: int) -> float:
        w = {t: self.idf.get(t, self.idf_unknown) for t in set(q)}
        return sum(v for t, v in w.items() if t in self.token_sets[i]) / (sum(w.values()) or 1)

    def ask(self, question: str, session_id: str = "default") -> dict:
        hist = self.history[session_id]
        query = question
        if self.p.follow_ups and hist and (FOLLOWUP_RE.search(question) or len(question.split()) <= 6):
            query = f"{question} {hist[-1]}"
        hist.append(question)

        q = tokenize(query)
        scores = self.bm25.get_scores(q)
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[: self.p.top_k]
        ranked = [i for i in ranked if scores[i] > 0]
        conf = max((self._coverage(q, i) for i in ranked), default=0.0)
        trace = {"retrieved": [{"chunk_id": self.passages[i]["id"]} for i in ranked]}

        q_numbers = {t for t in tokenize(question) if NUMBER_RE.match(t)}
        evidence = set().union(*(self.token_sets[i] for i in ranked)) if ranked else set()
        if not ranked or conf < self.p.min_confidence or (self.p.numeric_grounding and q_numbers - evidence):
            return {"answer": ABSTAIN, "abstained": True, "citations": [], "trace": trace}

        # rank passages by IDF-weighted overlap with the question (numbers count 3x);
        # procedure questions prefer procedure passages
        q_terms = set(tokenize(question))
        wants_steps = bool(PROCEDURE_Q_RE.search(question))

        def overlap(i: int) -> float:
            w = {
                t: self.idf.get(t, self.idf_unknown) * (3.0 if any(ch.isdigit() for ch in t) else 1.0) for t in q_terms
            }
            base = sum(v for t, v in w.items() if t in self.token_sets[i]) / (sum(w.values()) or 1)
            return base + (0.5 if wants_steps and self.passages[i]["kind"] == "procedure" else 0.0)

        best = sorted(ranked, key=lambda i: (-overlap(i), ranked.index(i)))[:2]
        best = [b for b in best if overlap(b) >= overlap(best[0]) * 0.75]
        parts, citations = [], []
        for n, i in enumerate(best, 1):
            x = self.passages[i]
            parts.append(f"{x['text']} [{n}]")
            citations.append(
                {
                    "citation": f"{x['doc_id']} Rev {x['revision']}, p.{x['page']}, {x['section']}",
                    "snippet": x["text"],
                    "chunk_type": x["kind"],
                }
            )
        text = " ".join(self.passages[i]["text"] for i in best)
        warnings = WARNING_RE.findall(text)
        if not warnings and SAFETY_TEXT_RE.search(text):
            warnings = ["Safety-critical: de-energize, apply lockout/tagout and wear the listed arc-flash PPE."]
        return {
            "answer": "\n".join(parts),
            "abstained": False,
            "escalate": bool(self.p.escalation and ESCALATE_RE.search(text)),
            "safety_notice": " ".join(warnings) if (self.p.safety_notices and warnings) else None,
            "citations": citations,
            "trace": trace,
        }
