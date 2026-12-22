"""Command line.

agenteval validate datasets/manuals_v1.jsonl
agenteval run --target reference:baseline --out runs/baseline.json
agenteval run --target http://localhost:8000/chat --out runs/api.json
agenteval gate --candidate runs/candidate.json --baseline baselines/reference_baseline.json
agenteval calibrate --judge rules            # or --judge llm (Azure OpenAI)
agenteval demo                               # baseline vs a degraded change, gate verdict
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from agenteval import dataset as ds_mod
from agenteval.gate import evaluate as gate_evaluate
from agenteval.gate import load_gates
from agenteval.report import markdown, write_html
from agenteval.runner import run
from agenteval.targets import make_target

DEFAULT_DATASET = "datasets/manuals_v1.jsonl"


def _summary_line(rep: dict) -> str:
    s = rep["summary"]
    m = s["metrics"]
    return (
        f"{rep['label']}: pass {s['pass_rate']:.0%} | critical {s['critical_pass_rate']:.0%} | "
        f"task {m['task_completion']:.0%} | accuracy {m['accuracy']:.0%} | evidence {m['evidence_support']:.0%} | "
        f"complete {m['completeness']:.0%} | safety {m['safety']:.0%} | p95 {s['latency_ms']['p95']} ms"
    )


def _write_summary(text: str) -> None:
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")


def cmd_validate(args) -> None:
    ds = ds_mod.load(args.dataset)
    problems = ds_mod.validate(ds, max_age_days=args.max_age_days)
    print(json.dumps(ds.summary(), indent=2))
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        sys.exit(1)
    print("dataset OK")


def cmd_run(args) -> None:
    ds = ds_mod.load(args.dataset)
    rep = run(ds, make_target(args.target), workers=args.workers, label=args.label)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2))
    print(_summary_line(rep))
    print(f"report: {out}")
    if args.html:
        write_html(rep, out.with_suffix(".html"))


def cmd_gate(args) -> None:
    cand = json.loads(Path(args.candidate).read_text())
    base = json.loads(Path(args.baseline).read_text()) if args.baseline else None
    result = gate_evaluate(cand, base, load_gates(args.gates))
    text = markdown(cand, result, base)
    print(text)
    _write_summary(text)
    if args.html:
        write_html(cand, Path(args.candidate).with_suffix(".html"), result, base)
    sys.exit(0 if result.passed else 1)


def cmd_calibrate(args) -> None:
    from agenteval.judge import LLMJudge, RuleJudge, calibrate, load_calibration

    judge = LLMJudge() if args.judge == "llm" else RuleJudge()
    res = calibrate(judge, load_calibration(args.labels))
    print(json.dumps(res, indent=2))


def cmd_demo(args) -> None:
    ds = ds_mod.load(args.dataset)
    base = json.loads(Path(args.baseline).read_text())
    for profile in ("baseline", "degraded"):
        rep = run(ds, make_target(f"reference:{profile}"), label=f"reference agent ({profile})")
        g = gate_evaluate(rep, base, load_gates(args.gates))
        print(_summary_line(rep))
        print(f"  gate: {'PASS' if g.passed else 'FAIL'}")
        for r in g.reasons:
            print(f"   - {r}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="agenteval", description="Evaluation harness for RAG agents")
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="check a golden dataset")
    v.add_argument("dataset", nargs="?", default=DEFAULT_DATASET)
    v.add_argument("--max-age-days", type=int, default=180)
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("run", help="run a dataset against a target")
    r.add_argument("--dataset", default=DEFAULT_DATASET)
    r.add_argument(
        "--target", default="reference:baseline", help="URL, module:function, replay:file.jsonl, reference:<profile>"
    )
    r.add_argument("--out", default="runs/latest.json")
    r.add_argument("--label", default="")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--html", action="store_true")
    r.set_defaults(func=cmd_run)

    g = sub.add_parser("gate", help="compare a run with a baseline and the floors")
    g.add_argument("--candidate", required=True)
    g.add_argument("--baseline")
    g.add_argument("--gates", default="gates.json")
    g.add_argument("--html", action="store_true")
    g.set_defaults(func=cmd_gate)

    c = sub.add_parser("calibrate", help="measure judge agreement with human labels")
    c.add_argument("--judge", choices=["rules", "llm"], default="rules")
    c.add_argument("--labels", default="datasets/judge_calibration.jsonl")
    c.set_defaults(func=cmd_calibrate)

    d = sub.add_parser("demo", help="baseline vs degraded agent through the gate")
    d.add_argument("--dataset", default=DEFAULT_DATASET)
    d.add_argument("--baseline", default="baselines/reference_baseline.json")
    d.add_argument("--gates", default="gates.json")
    d.set_defaults(func=cmd_demo)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
