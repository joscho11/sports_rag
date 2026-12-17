"""Regression gate tests. The unit tests run anywhere; the two regression tests need the local corpus and cache.

The hermetic tests use fake claims and monkeypatched model calls, so they run in CI without any private data.
"""

import json

import pytest
import requests

from src import llm
from src.harness import config, gate
from src.harness.__main__ import main as harness_main
from src.rag import metrics


def fake_dev():
    """Dev-shaped claims with twice the eligible and non-eligible counts that each stratum needs."""
    claims = []
    for label, source, with_gold, without_gold in gate.STRATA:
        for n in range(2 * with_gold):
            claims.append({"claim_id": f"{label}-{source}-g{n:03d}", "label": label, "source_type": source,
                           "gold_evidence": [{"type": "sentence"}]})
        for n in range(2 * without_gold):
            evidence = [{"type": "stat"}] if source == "stat" else []
            claims.append({"claim_id": f"{label}-{source}-o{n:03d}", "label": label, "source_type": source,
                           "gold_evidence": evidence})
    return claims


def baseline_metrics():
    return dict(gate.load_baseline()["metrics"])


# --- Regression tests -------------------------------------------------------

@pytest.mark.regression
def test_gate_retrieval():
    cfg = config.load(gate.DEFAULT_CONFIG)
    try:
        measured = gate.measure_retrieval(cfg)
    except gate.GateSkipped as error:
        pytest.skip(f"retrieval gate not run: {error}")
    failures = gate.compare(measured, gate.load_baseline(), keys=("recall_at_5",))
    assert not failures, "; ".join(failures)


@pytest.mark.regression
def test_gate_answers():
    cfg = config.load(gate.DEFAULT_CONFIG)
    try:
        data = gate.prepare_subset(cfg)
    except gate.GateSkipped as error:
        pytest.skip(f"answer gate not run: {error}")
    answers = gate.measure_answers(cfg, data)
    if answers["missing_replies"]:
        pytest.skip(f"answer gate not run: {answers['missing_replies']} of {answers['n']} cached replies are "
                    "missing from the local model cache (data/raw/llm_cache); the gate never calls a model")
    failures = gate.compare(answers, gate.load_baseline(), keys=("macro_f1", "citation_precision"))
    assert not failures, "; ".join(failures)


# --- Comparison -------------------------------------------------------------

def test_compare_passes_on_the_baseline_itself():
    baseline = gate.load_baseline()
    assert gate.compare(dict(baseline["metrics"]), baseline) == []


@pytest.mark.parametrize("key", gate.METRICS)
def test_compare_fails_on_a_drop_beyond_tolerance(key):
    baseline = gate.load_baseline()
    measured = dict(baseline["metrics"])
    measured[key] = baseline["metrics"][key] - baseline["tolerances"][key] - 0.001
    failures = gate.compare(measured, baseline)
    assert len(failures) == 1 and failures[0].startswith(key)


@pytest.mark.parametrize("key", gate.METRICS)
def test_compare_passes_when_the_drop_equals_the_tolerance(key):
    baseline = gate.load_baseline()
    measured = dict(baseline["metrics"])
    measured[key] = baseline["metrics"][key] - baseline["tolerances"][key]
    assert gate.compare(measured, baseline) == []


def test_compare_passes_on_improvement_and_fails_on_missing_value():
    baseline = gate.load_baseline()
    better = {key: value + 0.2 for key, value in baseline["metrics"].items()}
    assert gate.compare(better, baseline) == []
    failures = gate.compare({"macro_f1": None}, baseline, keys=("macro_f1",))
    assert failures and "not measured" in failures[0]


def test_frozen_subset_matches_the_dev_file_and_its_own_hash():
    subset = gate.load_subset()
    assert len(subset["claim_ids"]) == 60 == len(set(subset["claim_ids"]))
    assert subset["claim_ids"] == sorted(subset["claim_ids"])


def test_load_subset_rejects_an_edited_id_list(tmp_path):
    subset = gate.load_subset()
    tampered = dict(subset, claim_ids=subset["claim_ids"][1:] + ["c-not-in-dev"])
    path = tmp_path / "subset.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(gate.GateError, match="does not match"):
        gate.load_subset(path)


# --- Subset generation ------------------------------------------------------

def test_make_subset_is_deterministic_and_stratified():
    first = gate.make_subset(7, dev=fake_dev())
    assert first == gate.make_subset(7, dev=fake_dev())
    assert first != gate.make_subset(8, dev=fake_dev())
    assert len(first["claim_ids"]) == 60 and first["claim_ids"] == sorted(first["claim_ids"])
    by_id = {c["claim_id"]: c for c in fake_dev()}
    counts = {}
    for claim_id in first["claim_ids"]:
        key = (by_id[claim_id]["label"], by_id[claim_id]["source_type"])
        counts[key] = counts.get(key, 0) + 1
    for label, source, with_gold, without_gold in gate.STRATA:
        assert counts[(label, source)] == with_gold + without_gold
    eligible = [i for i in first["claim_ids"] if metrics.gold_kind(by_id[i]) in gate.ELIGIBLE_KINDS]
    assert len(eligible) == sum(with_gold for _, _, with_gold, _ in gate.STRATA)


def test_make_subset_refuses_a_short_stratum():
    dev = [c for c in fake_dev() if c["label"] != "not_found"]
    with pytest.raises(ValueError, match="not_found"):
        gate.make_subset(7, dev=dev)


# --- Baseline command -------------------------------------------------------

def test_baseline_update_refuses_without_a_reason(monkeypatch):
    def must_not_measure(reason):
        pytest.fail("baseline was written without a reason")

    monkeypatch.setattr(gate, "write_baseline", must_not_measure)
    for argv in (["baseline", "--update"], ["baseline", "--update", "--reason", "   "]):
        with pytest.raises(SystemExit):
            harness_main(argv)


def test_baseline_update_passes_the_reason_through(monkeypatch):
    seen = []
    monkeypatch.setattr(gate, "write_baseline", seen.append)
    harness_main(["baseline", "--update", "--reason", "unit test reason"])
    assert seen == ["unit test reason"]


# --- Cache-only answers, with no cache and no network ----------------------

def test_measure_answers_reports_every_missing_reply_and_calls_nothing(monkeypatch, tmp_path):
    def no_model_call(*args, **kwargs):
        raise AssertionError("a model or the network was called")

    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "complete", no_model_call)
    monkeypatch.setattr(requests, "post", no_model_call)
    claims = [{"claim_id": f"c{n}", "text": f"claim {n}", "label": "supported", "source_type": "text"}
              for n in range(60)]
    chunk = {"chunk_id": "1-0", "text": "evidence", "metadata": {"page_id": 1}}
    cfg = config.load(gate.DEFAULT_CONFIG)
    answers = gate.measure_answers(cfg, {"claims": claims, "retrieved": [[chunk]] * 60})
    assert answers["missing_replies"] == 60
    assert answers["fresh_calls"] == 0
    assert answers["macro_f1"] is None and answers["citation_precision"] is None
    assert not any(tmp_path.iterdir())
