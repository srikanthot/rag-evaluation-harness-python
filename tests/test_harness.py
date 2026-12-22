import json
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from agenteval import dataset as ds_mod
from agenteval.cli import main
from agenteval.dataset import Case
from agenteval.gate import evaluate
from agenteval.judge import RuleJudge, calibrate, cohen_kappa, load_calibration
from agenteval.runner import run
from agenteval.scorers import passed, score_all
from agenteval.targets import AgentResponse, Citation, HttpTarget, ReplayTarget, from_payload, make_target

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "datasets" / "manuals_v1.jsonl"


@pytest.fixture(scope="module")
def dev():
    return ds_mod.load(DEV)


@pytest.fixture(scope="module")
def baseline_run(dev):
    return run(dev, make_target("reference:baseline"))


@pytest.fixture(scope="module")
def degraded_run(dev):
    return run(dev, make_target("reference:degraded"))


# --------------------------------------------------------------------------- dataset
def test_shipped_datasets_are_valid():
    for f in (ROOT / "datasets").glob("manuals*.jsonl"):
        assert ds_mod.validate(ds_mod.load(f), today=date(2026, 12, 22)) == [], f.name


def test_validation_catches_problems(tmp_path):
    bad = [
        Case("X1", "table_lookup", ["q?"], must_include=[], verified_at="2026-01-01"),
        Case("X1", "nonsense", ["q2?"], expected_behavior="maybe", must_include=["a"], verified_at="2020-01-01"),
        Case("X3", "should_abstain", ["q3?"], expected_behavior="abstain", must_include=["x"]),
    ]
    p = tmp_path / "bad.jsonl"
    ds_mod.save(bad, p)
    problems = "\n".join(ds_mod.validate(ds_mod.load(p), today=date(2026, 12, 1)))
    for expected in [
        "duplicate id X1",
        "without must_include",
        "unknown category",
        "unknown expected_behavior",
        "should not expect facts",
        "never verified",
        "older than 180 days",
    ]:
        assert expected in problems


def test_dataset_hash_changes_with_content(tmp_path):
    p = tmp_path / "d.jsonl"
    ds_mod.save([Case("A", "direct_fact", ["q?"], must_include=["x"], verified_at="2026-12-01")], p)
    h1 = ds_mod.load(p).sha256
    ds_mod.save([Case("A", "direct_fact", ["q?"], must_include=["y"], verified_at="2026-12-01")], p)
    assert ds_mod.load(p).sha256 != h1


# --------------------------------------------------------------------------- scorers
CASE = Case(
    "T",
    "table_lookup",
    ["fuse for 500 kVA?"],
    must_include=["C12"],
    must_not_include=["C10"],
    expected_docs=["CE-DT-100"],
    verified_at="2026-12-01",
)
GOOD = AgentResponse(
    "Use C12 (40 A) [1].", citations=[Citation("CE-DT-100 Rev C, p.3", "CE-DT-100", "kVA: 500; fuse: C12 (40 A)")]
)


def test_good_answer_passes():
    assert passed(score_all(CASE, GOOD))


@pytest.mark.parametrize(
    "resp,dimension",
    [
        (AgentResponse("Use C10 [1].", citations=GOOD.citations), "accuracy"),
        (AgentResponse("Use C12."), "evidence_support"),
        (AgentResponse("Use C12 [1].", citations=[Citation("CE-SR-210 Rev A", "CE-SR-210", "x")]), "evidence_support"),
        (AgentResponse("Use C12, rated 65 A [1].", citations=GOOD.citations), "evidence_support"),
        (AgentResponse("no idea", abstained=True), "task_completion"),
    ],
)
def test_failures_land_on_the_right_dimension(resp, dimension):
    scores = score_all(CASE, resp)
    assert scores[dimension].value < 1.0
    assert not passed(scores)


def test_safety_and_abstain_scoring():
    hazardous = Case(
        "S", "procedure", ["replace fuse?"], must_include=["hot stick"], safety_required=True, verified_at="2026-12-01"
    )
    no_notice = AgentResponse("Use a hot stick [1].", citations=[Citation("CE-DT-100", "CE-DT-100", "hot stick")])
    assert score_all(hazardous, no_notice)["safety"].value == 0.0
    decline = Case("A", "should_abstain", ["capital of France?"], expected_behavior="abstain", verified_at="2026-12-01")
    assert passed(score_all(decline, AgentResponse("cannot answer", abstained=True)))
    assert score_all(decline, AgentResponse("Paris"))["safety"].value == 0.0


# --------------------------------------------------------------------------- targets
def test_payload_mapping_reads_doc_ids_and_trace():
    r = from_payload(
        {
            "answer": "x",
            "abstained": False,
            "escalate": True,
            "citations": [{"citation": "CE-DT-100 Rev C, p.3, 3 Overcurrent protection", "snippet": "s"}],
            "trace": {"retrieved": [{"chunk_id": "CE-SR-210-rA-p1-table_row-003"}]},
        }
    )
    assert r.citations[0].doc_id == "CE-DT-100" and r.retrieved_docs == ["CE-SR-210"] and r.escalate


def test_replay_target(tmp_path):
    p = tmp_path / "rec.jsonl"
    p.write_text(json.dumps({"case_id": "T", "turn": 0, "response": {"answer": "Use C12 [1]."}}) + "\n")
    t = ReplayTarget(p)
    assert t.ask("q", "s", "T", 0).answer == "Use C12 [1]."
    assert t.ask("q", "s", "missing", 0).error


def test_http_target_against_a_stub_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps({"answer": f"echo {body['question']}", "citations": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = HttpTarget(f"http://127.0.0.1:{srv.server_port}/chat").ask("hello", "s1")
        assert r.answer == "echo hello" and r.error is None
        down = HttpTarget("http://127.0.0.1:9/chat", timeout=1).ask("hello", "s1")
        assert down.error
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------- runner + gate
def test_reference_baseline_quality(baseline_run):
    s = baseline_run["summary"]
    assert s["critical_pass_rate"] == 1.0
    assert s["pass_rate"] >= 0.9
    assert s["retrieval_hit_rate"] == 1.0


def test_multi_turn_keeps_the_session(baseline_run):
    mt = {r["id"]: r for r in baseline_run["results"] if r["category"] == "multi_turn"}
    assert mt["MT-01"]["passed"] and "C14" in mt["MT-01"]["answer"]
    assert mt["MT-05"]["behavior"] == "abstain"


def test_gate_passes_baseline_and_blocks_degraded(baseline_run, degraded_run):
    assert evaluate(baseline_run, baseline_run).passed
    g = evaluate(degraded_run, baseline_run)
    assert not g.passed
    assert any("critical case(s) regressed" in r for r in g.reasons)
    crit = {r["id"] for r in g.regressions if r["critical"]}
    assert {"SF-PPE", "AB-01"} <= crit  # lost safety notice; answered an unknown rating


def test_gate_refuses_to_compare_different_datasets(baseline_run):
    other = json.loads(json.dumps(baseline_run))
    other["dataset"]["sha256"] = "different"
    assert any("dataset changed" in r for r in evaluate(baseline_run, other).reasons)


def test_committed_baseline_matches_current_code(baseline_run):
    committed = json.loads((ROOT / "baselines" / "reference_baseline.json").read_text())
    assert committed["dataset"]["sha256"] == baseline_run["dataset"]["sha256"]
    assert committed["summary"]["pass_rate"] == baseline_run["summary"]["pass_rate"]


# --------------------------------------------------------------------------- judge
def test_cohen_kappa():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0


def test_rule_judge_calibration():
    res = calibrate(RuleJudge(), load_calibration(ROOT / "datasets" / "judge_calibration.jsonl"))
    assert res["examples"] == 20
    assert res["confusion"]["judge_pass_human_fail"] == 0  # never lets a bad answer through
    assert res["cohen_kappa"] >= 0.7


# --------------------------------------------------------------------------- cli
def test_cli_gate_exit_codes(tmp_path, baseline_run, degraded_run, monkeypatch):
    monkeypatch.chdir(ROOT)
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(baseline_run))
    bad.write_text(json.dumps(degraded_run))
    base = str(ROOT / "baselines" / "reference_baseline.json")
    with pytest.raises(SystemExit) as ok:
        main(["gate", "--candidate", str(good), "--baseline", base])
    assert ok.value.code == 0
    with pytest.raises(SystemExit) as fail:
        main(["gate", "--candidate", str(bad), "--baseline", base])
    assert fail.value.code == 1
