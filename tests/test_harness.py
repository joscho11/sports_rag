"""Tests for the harness wiring. Models and the network are blocked; the integration test needs the local cache."""

import json

import pytest
import requests

from src import llm
from src.harness import cacheonly, config, runner, scorecard
from src.harness.cacheonly import CacheMiss, CacheOnly

STAGE5_HASH = "9c53b2963c0b"
CFG = {"corpus": "v2", "retriever": "hybrid_page", "matcher": "names", "embed_model": "BAAI/bge-base-en-v1.5",
       "k_retrieve": 20, "k_prompt": 5, "prompt": "configs/prompts/rag_v1.txt", "provider": "gemini", "model": None,
       "retrieval_source": "saved", "metrics": ["classification", "retrieval", "citations"]}


def test_default_config_file_is_valid():
    assert config.load(config.ROOT / "configs" / "harness" / "hybrid_page_5b.yaml") == CFG


def test_cache_only_raises_and_never_reaches_the_network(monkeypatch, tmp_path):
    def no_network(*args, **kwargs):
        raise AssertionError("network was reached")

    monkeypatch.setattr(requests, "post", no_network)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    with CacheOnly() as guard:
        with pytest.raises(CacheMiss):
            llm.complete_cached("a prompt that was never saved", "gemini")
        with pytest.raises(CacheMiss):
            llm._timed_post("http://example.invalid")
    assert guard.misses == 1 and guard.fresh_calls == 0
    assert llm.complete is not guard._complete_guarded  # restored on exit


def test_cache_only_still_serves_saved_answers(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "complete", lambda prompt, provider, model=None, json_mode=False: {
        "text": "VERDICT: supported", "latency_s": 0.1, "input_tokens": 3, "output_tokens": 2,
        "provider": provider, "model": model or "m"})
    assert llm.complete_cached("saved prompt", "gemini")["cached"] is False
    with CacheOnly() as guard:
        assert llm.complete_cached("saved prompt", "gemini")["cached"] is True
    assert guard.misses == 0


def test_allow_fresh_counts_calls_and_tokens(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "complete", lambda prompt, provider, model=None, json_mode=False: {
        "text": "x", "latency_s": 0.1, "input_tokens": 3, "output_tokens": 2, "provider": provider, "model": "m"})
    with CacheOnly(allow_fresh=True) as guard:
        llm.complete_cached("p1", "gemini")
        llm.complete_cached("p2", "gemini")
    assert guard.fresh_calls == 2 and guard.fresh_tokens == 10


def test_test_split_is_rejected_everywhere():
    for call in (config.check_split, runner.load_claims):
        with pytest.raises(ValueError):
            call("test")
    assert "test" not in config.SPLITS
    with pytest.raises(ValueError):
        config.run_hash(CFG, "test")


def test_run_id_is_deterministic_and_not_the_stage5_hash():
    first = config.run_hash(CFG, "dev", stage5=STAGE5_HASH)
    assert first == config.run_hash(dict(CFG), "dev", stage5=STAGE5_HASH)
    assert first != STAGE5_HASH
    assert runner.run_dir(config.OUT, "dev", first).name == f"dev-{first}"


def test_hash_changes_with_every_config_field_and_the_split():
    base = config.run_hash(CFG, "dev", stage5=STAGE5_HASH)
    changes = {"corpus": "v1", "retriever": "hybrid", "matcher": "v1", "embed_model": "other", "k_retrieve": 10,
               "k_prompt": 3, "prompt": "configs/prompts/x.txt", "provider": "ollama", "model": "m",
               "retrieval_source": "live", "metrics": ["retrieval"]}
    assert set(changes) == set(CFG)
    assert len({config.run_hash({**CFG, key: value}, "dev", stage5=STAGE5_HASH) for key, value in changes.items()}
               | {base}) == len(CFG) + 1
    assert config.run_hash(CFG, "script_holdout", stage5=STAGE5_HASH) != base


def test_outputs_hold_ids_only(tmp_path):
    secret = "Zed Quimby caught 7 passes for 80 yards"
    cfg = CFG
    result = {"split": "dev", "n": 1, "config": cfg, "arm": "hybrid_page", "provider": "gemini", "model": "m",
              "retrieval_source": "saved", "fresh_calls": 0, "fresh_tokens": 0, "config_hash": "abc",
              "classification": {"overall": {"n": 1, "macro_f1": 0.5, "accuracy": 0.5, "recall_supported": 1.0,
                                             "recall_contradicted": 0.0, "recall_not_found": 0.0}},
              "retrieval": [["overall", "all", 1, 1.0, 1.0, 1.0, 1.0]],
              "citations": {"overall": {k: 1 for k in ("n_claims", "validity_claim", "validity_cite", "n_eligible",
                                                       "precision", "recall", "right_for_right_reason",
                                                       "accuracy_eligible", "accuracy_all", "uncited_verdicts",
                                                       "n_cites", "n_cites_strict")}}}
    records = [{"claim_id": "c1", "label": "supported", "predicted": "supported", "top5": ["7-0-0"], "cited": ["7-0-0"]}]
    runner.write_outputs(tmp_path / "dev-abc", result, records)
    files = {p.name: p.read_text(encoding="utf-8") for p in (tmp_path / "dev-abc").iterdir()}
    assert set(files) == {"metrics.json", "claims.jsonl", "scorecard.md"}
    assert all(secret not in text for text in files.values())
    assert json.loads(files["metrics.json"])["config_hash"] == "abc"
    assert "fresh model calls: 0" in scorecard.render(result)


@pytest.mark.regression
def test_reproduces_default_dev(tmp_path):
    cfg = config.load(config.ROOT / "configs" / "harness" / "hybrid_page_5b.yaml")
    try:
        from src.rag import run as rag_run

        saved = runner.saved_path(cfg, "dev")
        live_corpus = rag_run.corpus_name()
    except Exception as error:
        pytest.skip(f"corpus or cache not available: {error}")
    if not saved.exists() or live_corpus != cfg["corpus"] or not (config.ROOT / "data" / "raw" / "llm_cache").exists():
        pytest.skip("saved dev retrieval, live v2 corpus or the model cache is absent")
    try:
        result = runner.execute(cfg, "dev", log=False, out_root=tmp_path)
    except (SystemExit, FileNotFoundError, KeyError) as error:
        pytest.skip(f"inputs for the dev run are absent: {error}")
    overall = result["classification"]["overall"]
    retrieval = next(r for r in result["retrieval"] if r[0] == "overall")
    assert round(overall["macro_f1"], 4) == 0.8078 and round(overall["accuracy"], 4) == 0.8438
    assert round(retrieval[4], 4) == 0.9355
    assert result["fresh_calls"] == 0
