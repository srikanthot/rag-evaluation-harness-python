"""Evaluation dashboard: compare two runs, see what regressed and why.

streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agenteval import dataset as ds_mod  # noqa: E402
from agenteval.gate import evaluate, load_gates  # noqa: E402
from agenteval.runner import run  # noqa: E402
from agenteval.scorers import DIMENSIONS  # noqa: E402
from agenteval.targets import make_target  # noqa: E402

st.set_page_config(page_title="Agent Evaluation", page_icon="🧪", layout="wide")
RUN_DIRS = [ROOT / "baselines", ROOT / "examples", ROOT / "runs"]


def run_files() -> dict[str, Path]:
    files = {}
    for d in RUN_DIRS:
        for f in sorted(d.glob("*.json")):
            files[f"{d.name}/{f.name}"] = f
    return files


st.sidebar.title("🧪 Agent Evaluation")
with st.sidebar.expander("Run an evaluation now"):
    dataset = st.selectbox(
        "Dataset", sorted(str(p.relative_to(ROOT)) for p in (ROOT / "datasets").glob("manuals*.jsonl"))
    )
    target = st.text_input(
        "Target", "reference:degraded", help="reference:<profile>, an http(s) chat URL, or module:function"
    )
    if st.button("Run", type="primary"):
        with st.spinner("Running cases..."):
            rep = run(ds_mod.load(ROOT / dataset), make_target(target), label=target)
        out = ROOT / "runs" / f"{rep['run_id']}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(rep, indent=2))
        st.success(f"saved runs/{out.name}")

files = run_files()
if not files:
    st.info("No runs found. Use the sidebar or `agenteval run` to create one.")
    st.stop()
names = list(files)
default_base = names.index("baselines/reference_baseline.json") if "baselines/reference_baseline.json" in names else 0
default_cand = names.index("examples/reference_degraded.json") if "examples/reference_degraded.json" in names else 0
base_name = st.sidebar.selectbox("Baseline", names, index=default_base)
cand_name = st.sidebar.selectbox("Candidate", names, index=default_cand)
base = json.loads(files[base_name].read_text())
cand = json.loads(files[cand_name].read_text())
gate = evaluate(cand, base, load_gates(ROOT / "gates.json"))

st.title("Evaluation")
st.caption(
    f"Candidate **{cand['label']}** vs baseline **{base['label']}** · dataset `{cand['dataset']['name']}` "
    f"({cand['dataset']['cases']} cases)"
)
if gate.passed:
    st.success("Release gate: PASS")
else:
    st.error("Release gate: FAIL\n\n" + "\n".join(f"- {r}" for r in gate.reasons))

cols = st.columns(7)
metrics = [("pass_rate", "Pass rate"), ("critical_pass_rate", "Critical cases")] + [
    (d, d.replace("_", " ").title()) for d in DIMENSIONS
]
for col, (key, label) in zip(cols, metrics, strict=False):
    c = cand["summary"].get(key, cand["summary"]["metrics"].get(key))
    b = base["summary"].get(key, base["summary"]["metrics"].get(key))
    col.metric(label, f"{c:.0%}", f"{(c - b) * 100:+.1f} pts")

tab_cat, tab_flip, tab_cases = st.tabs(["By category", "What changed", "All cases"])
with tab_cat:
    cats = sorted(set(cand["summary"]["by_category"]) | set(base["summary"]["by_category"]))
    df = pd.DataFrame(
        {
            "baseline": [base["summary"]["by_category"].get(c, {}).get("pass_rate", 0) for c in cats],
            "candidate": [cand["summary"]["by_category"].get(c, {}).get("pass_rate", 0) for c in cats],
        },
        index=cats,
    )
    st.bar_chart(df, stack=False)
with tab_flip:
    st.subheader(f"Regressions ({len(gate.regressions)})")
    for r in gate.regressions:
        with st.expander(f"{'🚨 ' if r['critical'] else ''}{r['id']} · {r['category']} · {r['question']}"):
            for k, v in r["reasons"].items():
                st.write(f"**{k}**: {v}")
            cr = next(x for x in cand["results"] if x["id"] == r["id"])
            br = next(x for x in base["results"] if x["id"] == r["id"])
            a, b = st.columns(2)
            a.markdown("**Baseline answer**")
            a.text(br["answer"][:1200])
            b.markdown("**Candidate answer**")
            b.text(cr["answer"][:1200])
    st.subheader(f"Fixed ({len(gate.fixes)})")
    for r in gate.fixes:
        st.write(f"✅ `{r['id']}` {r['question']}")
with tab_cases:
    rows = [
        {
            "id": r["id"],
            "category": r["category"],
            "critical": r["critical"],
            "passed": r["passed"],
            **{d: r["scores"][d] for d in DIMENSIONS},
            "why": "; ".join(r["reasons"].values()),
            "question": r["question"],
        }
        for r in cand["results"]
    ]
    only_fail = st.checkbox("Only failing cases", value=True)
    df = pd.DataFrame(rows)
    st.dataframe(df[~df.passed] if only_fail else df, hide_index=True, use_container_width=True)
