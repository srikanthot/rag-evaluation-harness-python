"""Markdown (CI summaries, pull requests) and self-contained HTML reports."""

from __future__ import annotations

import html
from pathlib import Path

from agenteval.gate import GateResult
from agenteval.scorers import DIMENSIONS


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.0%}"


def markdown(report: dict, gate: GateResult | None = None, baseline: dict | None = None) -> str:
    s = report["summary"]
    lines = [f"## Evaluation: {report['label']}", ""]
    if gate is not None:
        lines += [f"**Gate: {'PASS ✅' if gate.passed else 'FAIL ❌'}**", ""]
        lines += [f"- {r}" for r in gate.reasons]
        lines.append("")
    lines += [
        f"Dataset `{report['dataset']['name']}` ({report['dataset']['cases']} cases, sha `{report['dataset']['sha256']}`) "
        f"against `{report['target']}`",
        "",
        "| Metric | Candidate | Baseline | Δ |",
        "|---|---|---|---|",
    ]
    base = baseline["summary"] if baseline else None
    rows = [("pass_rate", s["pass_rate"]), ("critical_pass_rate", s["critical_pass_rate"])]
    rows += [(d, s["metrics"][d]) for d in DIMENSIONS]
    for name, val in rows:
        b = None
        if base:
            b = base.get(name, base["metrics"].get(name))
        delta = "" if b is None else f"{val - b:+.3f}"
        lines.append(f"| {name} | {_pct(val)} | {_pct(b)} | {delta} |")
    lines += [
        f"| retrieval hit rate | {_pct(s['retrieval_hit_rate'])} | | |",
        f"| latency p50 / p95 | {s['latency_ms']['p50']} / {s['latency_ms']['p95']} ms | | |",
        "",
        "| Category | Cases | Pass rate |",
        "|---|---|---|",
    ]
    lines += [f"| {c} | {v['cases']} | {_pct(v['pass_rate'])} |" for c, v in s["by_category"].items()]
    if gate and gate.regressions:
        lines += ["", "### Regressions (passed in baseline, fail now)", ""]
        for r in gate.regressions:
            why = "; ".join(f"{k}: {v}" for k, v in r["reasons"].items())
            lines.append(f"- `{r['id']}`{' **critical**' if r['critical'] else ''}: {r['question']} — {why}")
    if gate and gate.fixes:
        lines += ["", "### Fixed (failed in baseline, pass now)", ""]
        lines += [f"- `{r['id']}`: {r['question']}" for r in gate.fixes]
    failing = [r for r in report["results"] if not r["passed"]]
    if failing:
        lines += ["", f"### Failing cases ({len(failing)})", ""]
        for r in failing[:25]:
            why = "; ".join(f"{k}: {v}" for k, v in r["reasons"].items())
            lines.append(f"- `{r['id']}` ({r['category']}): {why}")
    return "\n".join(lines) + "\n"


def write_html(report: dict, path: Path, gate: GateResult | None = None, baseline: dict | None = None) -> Path:
    import markdown as md_lib  # optional dependency

    body = md_lib.markdown(markdown(report, gate, baseline), extensions=["tables"])
    rows = "".join(
        f"<tr class='{'ok' if r['passed'] else 'bad'}'><td>{html.escape(r['id'])}</td><td>{r['category']}</td>"
        f"<td>{'✅' if r['passed'] else '❌'}</td><td>{html.escape(r['question'])}</td>"
        f"<td>{html.escape(r['answer'][:300])}</td><td>{html.escape('; '.join(r['reasons'].values()))}</td></tr>"
        for r in report["results"]
    )
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(report["label"])}</title>
<style>body{{font-family:system-ui,sans-serif;margin:32px;color:#1f2328}}table{{border-collapse:collapse;margin:10px 0 24px;font-size:13px}}
th,td{{border:1px solid #d0d7de;padding:5px 8px;text-align:left;vertical-align:top}}th{{background:#f6f8fa}}tr.bad td{{background:#fff5f5}}</style>
</head><body>{body}<h3>All cases</h3><table><tr><th>id</th><th>category</th><th></th><th>question</th><th>answer</th><th>why it failed</th></tr>{rows}</table></body></html>"""
    path.write_text(page, encoding="utf-8")
    return path
