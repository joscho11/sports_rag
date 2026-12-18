"""Tests for the scoring, prompt and run code. Models and the vector store are faked.

All text here is made up. Nothing reads real articles or calls a model.
"""

import json
import types

import pytest

import src.rag
from src import llm
from src.evals import core
from src.rag import chunk, embed, hybrid, metrics, pipeline, run, store

SENTENCE = "Zed Quimby caught 7 passes for 80 yards in 1990."
ROW = "1995 | 14 | 3"
PAGES = {5: {"text": f"Season | G | Int\n{ROW}\n1996 | 15 | 4"}}
SIDECAR = {core.sha(SENTENCE): {"sha256": core.sha(SENTENCE), "page_id": 9, "section": "lead", "text": SENTENCE}}


def sentence_ref(text=SENTENCE, page_id=9):
    return {"type": "sentence", "page_id": page_id, "section": "lead", "sha256": core.sha(text)}


def row_ref(line=ROW, page_id=5):
    return {"type": "page_row", "page_id": page_id, "season": 1995, "column": "def_interceptions",
            "sha256": core.sha(line)}


STAT_REF = {"type": "stat", "table": "player_stats_reg", "player_id": "x", "season": 1995, "column": "receptions"}


def make_claim(refs, text="Zed Quimby had 7 catches in 1990.", label="supported", source="text"):
    return {"claim_id": "c1", "text": text, "label": label, "source_type": source, "mutation_type": "none",
            "fame_tier": "star", "era": "modern", "claim_season": 1990, "gold_evidence": refs}


def fake_chunk(page_id, number, body):
    """A retrieved chunk shaped like the store's answer: the text starts with a title and section."""
    return {"chunk_id": f"{page_id}-0-{number}", "text": f"Zed Quimby > Career: {body}",
            "metadata": {"page_id": page_id}, "distance": 0.1}


# --- Gold evidence and hits -------------------------------------------------

def test_hash_matches_core():
    assert metrics._sha("abc") == core.sha("abc")


def test_gold_from_sentence_row_and_stat():
    claim = make_claim([sentence_ref(), row_ref(), STAT_REF])
    gold, missing = metrics.gold_texts(claim, SIDECAR, PAGES)
    assert gold == [(9, SENTENCE), (5, ROW)]  # the stat reference gives no article text
    assert missing == 0


def test_missing_gold_is_skipped_and_counted():
    claim = make_claim([sentence_ref("Some other sentence."), row_ref("1999 | 1 | 1"), row_ref(page_id=77)])
    assert metrics.gold_texts(claim, SIDECAR, PAGES) == ([], 3)


def test_hit_needs_same_page_and_exact_text():
    gold = [(9, SENTENCE)]
    assert metrics.is_hit(fake_chunk(9, 0, f"He played. {SENTENCE} He retired."), gold)
    assert not metrics.is_hit(fake_chunk(8, 0, SENTENCE), gold)  # same words, other page
    assert not metrics.is_hit(fake_chunk(9, 0, "Zed Quimby caught 7 passes for 81 yards in 1990."), gold)  # near miss
    assert not metrics.is_hit(fake_chunk(9, 0, SENTENCE.lower()), gold)  # exact match only


def test_table_row_gold():
    gold, _ = metrics.gold_texts(make_claim([row_ref()]), SIDECAR, PAGES)
    assert metrics.is_hit(fake_chunk(5, 0, f"Season | G | Int\n{ROW}\n1996 | 15 | 4"), gold)
    assert not metrics.is_hit(fake_chunk(5, 0, "1996 | 15 | 4"), gold)  # the other season's row


def test_first_hit_rank_stops_at_twenty():
    gold = [(9, SENTENCE)]
    chunks = [fake_chunk(1, i, "filler") for i in range(25)]
    assert metrics.first_hit_rank(chunks, gold) is None
    chunks[2] = fake_chunk(9, 0, SENTENCE)
    assert metrics.first_hit_rank(chunks, gold) == 3
    chunks[2], chunks[19], chunks[20] = chunks[0], fake_chunk(9, 0, SENTENCE), fake_chunk(9, 1, SENTENCE)
    assert metrics.first_hit_rank(chunks, gold) == 20
    chunks[19] = chunks[0]
    assert metrics.first_hit_rank(chunks, gold) is None  # rank 21 is past the top 20


def test_recall_and_mrr_by_hand():
    ranks = [1, 3, None, 5]
    assert metrics.recall_at_k(ranks, 1) == 0.25
    assert metrics.recall_at_k(ranks, 5) == 0.75
    assert metrics.recall_at_k(ranks, 20) == 0.75
    assert metrics.mrr(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 5) / 4)
    assert metrics.summary(ranks)["n_eligible"] == 4
    assert metrics.recall_at_k([], 5) == 0.0 and metrics.mrr([]) == 0.0


def test_eligibility_groups():
    cases = {"none": [], "stat_only": [STAT_REF], "sentence": [sentence_ref(), row_ref()],
             "compound": [sentence_ref(), STAT_REF], "page_row": [row_ref(), STAT_REF]}
    for kind, refs in cases.items():
        claim = make_claim(refs)
        assert metrics.gold_kind(claim) == kind
        gold, _ = metrics.gold_texts(claim, SIDECAR, PAGES)
        assert metrics.eligible(claim, gold) == (kind in ("sentence", "compound", "page_row"))
    lost = make_claim([sentence_ref("Not in the sidecar.")])  # kind sentence, but no text to look for
    gold, missing = metrics.gold_texts(lost, SIDECAR, PAGES)
    assert metrics.gold_kind(lost) == "sentence" and not metrics.eligible(lost, gold) and missing == 1


def test_reachable():
    assert metrics.reachable(["Zed > Career: " + SENTENCE, "other"], SENTENCE)
    assert not metrics.reachable(["first half of the sent", "ence in two pieces"], SENTENCE)
    assert not metrics.reachable([], SENTENCE)


# --- Retrieval rows ---------------------------------------------------------

def test_retrieval_rows_and_groups():
    claims = [make_claim([sentence_ref()]), make_claim([row_ref()], source="stat"),
              make_claim([STAT_REF], source="stat"), make_claim([], label="not_found", source="not_found")]
    filler = [fake_chunk(1, i, "filler") for i in range(6)]
    retrieved = [filler[:2] + [fake_chunk(9, 0, SENTENCE)] + filler[2:], filler, filler, filler]
    rows, missing = run.retrieval_rows(claims, retrieved, SIDECAR, PAGES)
    assert missing == 0
    assert [r["gold_kind"] for r in rows] == ["sentence", "page_row", "stat_only", "none"]
    assert [r["eligible"] for r in rows] == [True, True, False, False]
    assert rows[0]["rank_of_first_hit"] == 3 and rows[0]["hit_at_1"] == 0 and rows[0]["hit_at_5"] == 1
    assert rows[1]["rank_of_first_hit"] == "" and rows[1]["hit_at_20"] == 0  # eligible but nothing found
    assert rows[2]["hit_at_5"] == ""  # not scored at all
    assert rows[0]["top5_chunk_ids"] == "1-0-0;1-0-1;9-0-0;1-0-2;1-0-3"

    table = {(group, value): rest for group, value, *rest in run.retrieval_metric_rows(rows)}
    assert table["overall", "all"] == [2, 0.0, 0.5, 0.5, round((1 / 3) / 2, 4)]
    assert table["gold_kind", "sentence"][0] == 1 and table["gold_kind", "page_row"][3] == 0.0
    assert ("source_type", "not_found") not in table  # ineligible claims are left out
    assert table["fame_x_era", "star / modern"][0] == 2


# --- Prompt and replies -----------------------------------------------------

def test_parse_cites():
    assert pipeline.parse_cites("VERDICT: supported\nCITES: 1-0-0, 2-1-3\nREASON: x") == ["1-0-0", "2-1-3"]
    assert pipeline.parse_cites("CITES: [1-0-0], [2-1-3];\n") == ["1-0-0", "2-1-3"]
    assert pipeline.parse_cites("cites: `1-0-0`, 1-0-0") == ["1-0-0"]  # repeats collapse
    assert pipeline.parse_cites("VERDICT: not_found\nCITES: none\nREASON: x") == []
    assert pipeline.parse_cites("VERDICT: not_found\nREASON: no cites line") == []
    assert pipeline.parse_cites("CITES:") == []


def test_build_prompt_has_everything_and_no_placeholders():
    chunks = [fake_chunk(i, 0, f"body {i} with {{braces}} and {{claim}} and {{chunks}}") for i in range(1, 6)]
    prompt = pipeline.build_prompt("A claim with {braces} too.", chunks)
    for chunk in chunks:
        assert f"[{chunk['chunk_id']}] {chunk['text']}" in prompt
    assert prompt.rstrip().endswith("Claim: A claim with {braces} too.")
    assert prompt.count("{chunks}") == 5 and prompt.count("{claim}") == 5  # only the ones inside chunk text
    assert pipeline.build_prompt("c", chunks[:1]).count("{") == 3  # no template placeholder is left over
    assert "VERDICT:" in prompt and "CITES:" in prompt and "not_found" in prompt


@pytest.fixture
def ask(monkeypatch):
    """Fake the model. Returns the list of prompts it was sent; set ask.text to change its reply."""
    sent = []

    def complete_cached(prompt, provider, model=None):
        sent.append(prompt)
        return {"text": ask.text, "model": "fake-model", "latency_s": 1.5, "input_tokens": 100,
                "output_tokens": 9, "provider": provider, "cached": False}

    ask.text, ask.sent = "", sent
    monkeypatch.setattr(llm, "complete_cached", complete_cached)
    return ask


def test_answer_claim_readable(ask):
    retrieved = [fake_chunk(i, 0, f"body {i}") for i in range(1, 8)]
    ask.text = "VERDICT: Contradicted\nCITES: 2-0-0, 3-0-0\nREASON: The text gives 6 catches."
    out = pipeline.answer_claim(make_claim([]), retrieved, "gemini")
    assert (out["predicted"], out["cites"], out["cites_valid"]) == ("contradicted", ["2-0-0", "3-0-0"], True)
    assert (out["model"], out["latency_s"], out["input_tokens"], out["output_tokens"]) == ("fake-model", 1.5, 100, 9)
    assert out["reply"] == ask.text
    prompt = ask.sent[0]
    assert "[5-0-0]" in prompt and "[6-0-0]" not in prompt  # only the top five are shown


def test_answer_claim_unreadable_and_invalid_cite(ask):
    retrieved = [fake_chunk(i, 0, f"body {i}") for i in range(1, 8)]
    ask.text = "I think the claim is probably true."
    out = pipeline.answer_claim(make_claim([]), retrieved, "gemini")
    assert (out["predicted"], out["cites"], out["cites_valid"]) == ("unreadable", [], True)
    ask.text = "VERDICT: supported\nCITES: 1-0-0, 7-0-0\nREASON: x"  # chunk 7 was never shown
    out = pipeline.answer_claim(make_claim([]), retrieved, "gemini")
    assert out["predicted"] == "supported" and out["cites_valid"] is False


# --- The command line -------------------------------------------------------

def test_split_test_is_refused():
    with pytest.raises(SystemExit) as error:
        run.main(["--split", "test", "--provider", "gemini"])
    assert error.value.code == 2  # argparse rejects it before anything is loaded
    with pytest.raises(SystemExit):
        run.main(["--split", "train", "--provider", "gemini"])


def test_missing_or_empty_store_is_refused(monkeypatch, tmp_path):
    collection = types.SimpleNamespace(count=lambda: 0)
    fake_store = types.SimpleNamespace(vector_dir=lambda: tmp_path / "nowhere", open_collection=lambda d: collection)
    monkeypatch.setattr(src.rag, "store", fake_store, raising=False)
    monkeypatch.setattr(src.rag, "embed", types.SimpleNamespace(MODEL_NAME="default-model"), raising=False)
    for argv in (["--split", "dev", "--provider", "gemini", "--retriever", "dense"],
                 ["--split", "dev", "--provider", "gemini", "--retriever", "hybrid_page",
                  "--embed-model", "default-model"]):
        with pytest.raises(SystemExit, match="does not exist yet"):
            run.main(argv)
    (tmp_path / "nowhere").mkdir()
    with pytest.raises(SystemExit, match="empty"):
        run.main(["--split", "dev", "--provider", "gemini", "--retriever", "dense"])


def test_quota_stops_a_partial_run_without_a_result(monkeypatch, capsys):
    claims = [make_claim([]) for _ in range(4)]
    calls = []

    def answer(claim, chunks, provider):
        calls.append(claim)
        if len(calls) == 3:
            raise llm.DailyQuotaError("Quota gone.")
        return {"predicted": "supported", "cached": len(calls) == 1}

    monkeypatch.setattr(pipeline, "answer_claim", answer)
    assert run.answer_all(claims, [[]] * 4, "gemini") is None
    out = capsys.readouterr().out
    assert "2 of 4 claims remain" in out and "1 fresh model calls" in out


def test_report_writes_files_and_one_leaderboard_row(monkeypatch, tmp_path, capsys):
    claims = [make_claim([], label=label) for label in ("supported", "contradicted", "not_found", "supported")]
    replies = [{"predicted": p, "cites": c, "cites_valid": ok, "reply": "r", "model": "fake-model",
                "latency_s": 2.0, "input_tokens": t, "output_tokens": 10}
               for p, c, ok, t in [("supported", ["1-0-0"], True, 900), ("supported", ["9-9-9"], False, 1200),
                                   ("not_found", [], True, 1000), ("unreadable", [], True, None)]]
    logged = []
    monkeypatch.setattr(run, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(run.runs, "log_run", logged.append)
    monkeypatch.setattr(src.rag, "chunk", types.SimpleNamespace(chunk_cfg_hash=lambda: "chunkhash"), raising=False)
    monkeypatch.setattr(src.rag, "embed", types.SimpleNamespace(MODEL_NAME="fake-embedder"), raising=False)

    run.report("ollama", claims, replies)
    predictions = core.read_csv(tmp_path / "predictions_ollama.csv")
    assert list(predictions[0]) == run.PREDICTION_COLUMNS
    assert [r["cites"] for r in predictions] == ["1-0-0", "9-9-9", "", ""]
    assert [r["cites_valid"] for r in predictions] == ["True", "False", "True", "True"]
    metric_file = core.read_csv(tmp_path / "metrics_ollama.csv")
    assert list(metric_file[0]) == run.closed_book.METRIC_COLUMNS and metric_file[0]["group"] == "overall"

    (row,) = logged
    assert (row["stage"], row["provider"], row["model"], row["split"], row["n"]) == (
        "04_baseline_rag", "ollama", "fake-model", "dev", 4)
    assert row["tokens_total"] == 900 + 1200 + 1000 + 40 and row["latency_s_mean"] == 2.0
    assert row["accuracy"] == 0.5  # the supported and not_found rows are right, the others are not
    assert len(row["config_hash"]) == 12
    assert "max_prompt_tokens=1200" in capsys.readouterr().out

    run.report("gemini", claims, replies)
    assert logged[1]["config_hash"] != row["config_hash"]  # the provider is part of the hash
def fake_replies():
    return [{"predicted": p, "cites": c, "cites_valid": ok, "reply": "r", "model": "fake-model",
             "latency_s": 2.0, "input_tokens": t, "output_tokens": 10}
            for p, c, ok, t in [("supported", ["1-0-0"], True, 900), ("supported", ["9-9-9"], False, 1200),
                                ("not_found", [], True, 1000), ("unreadable", [], True, None)]]


def test_report_writes_files_and_one_leaderboard_row(monkeypatch, tmp_path, capsys):
    claims = [make_claim([], label=label) for label in ("supported", "contradicted", "not_found", "supported")]
    replies, logged = fake_replies(), []
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "corpus_name", lambda: "v1")
    monkeypatch.setattr(run.runs, "log_run", logged.append)
    config = hybrid.arm_config("hybrid")

    run.report("ollama", claims, replies, config, embed.MODEL_NAME)
    predictions = core.read_csv(tmp_path / "predictions_hybrid_ollama.csv")
    assert list(predictions[0]) == run.PREDICTION_COLUMNS
    assert [r["cites"] for r in predictions] == ["1-0-0", "9-9-9", "", ""]
    assert [r["cites_valid"] for r in predictions] == ["True", "False", "True", "True"]
    metric_file = core.read_csv(tmp_path / "metrics_hybrid_ollama.csv")
    assert list(metric_file[0]) == run.closed_book.METRIC_COLUMNS and metric_file[0]["group"] == "overall"

    (row,) = logged
    assert (row["stage"], row["provider"], row["model"], row["split"], row["n"]) == (
        "05_retrieval", "ollama", "fake-model", "dev", 4)
    assert row["tokens_total"] == 900 + 1200 + 1000 + 40 and row["latency_s_mean"] == 2.0
    assert row["accuracy"] == 0.5  # the supported and not_found rows are right, the others are not
    assert len(row["config_hash"]) == 12
    assert "max_prompt_tokens=1200" in capsys.readouterr().out

    assert row["arm"] == "hybrid"
    other = "BAAI/bge-base-en-v1.5"
    run.report("ollama", claims, replies, hybrid.arm_config("hybrid", other), other)
    assert logged[1]["arm"] == "hybrid_bge-base"
    assert (tmp_path / "predictions_hybrid_ollama_BAAI__bge-base-en-v1.5.csv").exists()


def test_config_hash_follows_every_retrieval_setting():
    def name(provider="gemini", embed_model=embed.MODEL_NAME, **settings):
        config = hybrid.arm_config(**{"arm": "hybrid", "embed_model": embed_model, **settings})
        overall = ("x", "overall", "all", 4, 0.5, 0.5, *[0.5] * 6)
        return run.leaderboard_row(provider, "m", overall, fake_replies(), [{}], config, embed_model)["config_hash"]

    names = [name(), name(arm="dense"), name(arm="hybrid_page"), name(rrf_k=5), name(depth=20),
             name(embed_model="x/other"), name(arm="bm25"), name(arm="bm25", embed_model="x/other"),
             name(arm="hybrid_rerank", base="hybrid"), name(arm="hybrid_rerank", base="bm25"), name("ollama")]
    assert len(set(names)) == len(names) and name() == names[0]


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """main() over made-up claims and a fake retriever. No model, store or real file is touched."""
    claims = [{**make_claim([sentence_ref()]), "claim_id": "c1", "split": "dev"},
              {**make_claim([], label="not_found", source="not_found"), "claim_id": "c2"}]
    (tmp_path / "dev.jsonl").write_text("\n".join(map(json.dumps, claims)), encoding="utf-8")
    (tmp_path / "evidence_text.jsonl").write_text(json.dumps(SIDECAR[core.sha(SENTENCE)]), encoding="utf-8")
    calls = []

    class FakeRetriever:
        def run(self, arm, texts, **options):
            calls.append((arm, texts, options))
            return [{"ranked": ["9-0-0"], "dense": [], "bm25": [], "matched_page_ids": [9], "seconds": 0.5}
                    for _ in texts]

    collection = types.SimpleNamespace(count=lambda: 1)
    monkeypatch.setattr(store, "vector_dir", lambda: tmp_path)
    monkeypatch.setattr(store, "open_collection", lambda directory: collection)
    monkeypatch.setattr(store, "get_chunks", lambda *_: pytest.fail("the Chroma collection was read"))
    monkeypatch.setattr(chunk, "load_pages", lambda: [])
    monkeypatch.setattr(chunk, "chunk_lookup", lambda pages: {"9-0-0": fake_chunk(9, 0, SENTENCE)}, raising=False)
    monkeypatch.setattr(chunk, "corpus_name", lambda: "v1", raising=False)
    loaded = []
    monkeypatch.setattr(hybrid, "load_retriever",
                        lambda model, matcher="names", corpus=None: loaded.append((model, matcher)) or FakeRetriever())
    real_save = hybrid.save
    monkeypatch.setattr(hybrid, "save", lambda *args: real_save(*args, root=tmp_path / "cache"))
    monkeypatch.setattr(run, "CACHE", tmp_path / "cache")
    for name, value in (("OUT", tmp_path / "out"), ("EVALS", tmp_path), ("PRIVATE", tmp_path)):
        monkeypatch.setattr(run, name, value)
    monkeypatch.setattr(pipeline, "answer_claim", lambda *args: pytest.fail("a model was asked"))
    return types.SimpleNamespace(out=tmp_path / "out", calls=calls, loaded=loaded, monkeypatch=monkeypatch)


def only(*argv):
    run.main(["--split", "dev", "--retrieval-only", *argv])


def test_retrieval_only_writes_each_arm_once_and_auto_picks_the_base(cli, capsys):
    with pytest.raises(SystemExit, match="bm25, hybrid, hybrid_page"):
        only("--retriever", "hybrid_rerank")
    for arm in ("bm25", "hybrid", "hybrid_page", "hybrid"):  # the repeat replaces its own lines
        only("--retriever", arm, "--embed-model", embed.MODEL_NAME)
    assert all(isinstance(text, str) for _, texts, _ in cli.calls for text in texts)
    saved = core.read_csv(cli.out / "retrieval_metrics.csv")
    assert list(saved[0]) == run.ARM_METRIC_COLUMNS
    overall = [r for r in saved if r["group"] == "overall"]
    assert [r["arm"] for r in overall] == ["bm25", "hybrid_page", "hybrid"]
    assert overall[0]["recall_5"] == "1.0" and overall[0]["latency_s_mean"] == "0.5"
    (found,) = core.read_csv(cli.out / "hybrid_page_diagnostics.csv")
    assert (found["detection_rate"], found["evidence_claims"], found["gold_page_share"]) == ("1.0", "1", "1.0")
    assert core.read_csv(cli.out / "retrieval_hybrid.csv")[0]["top5_chunk_ids"] == "9-0-0"

    only("--retriever", "hybrid_rerank")
    assert cli.calls[-1][2] == {"base": "bm25"}  # all three tie, so the first candidate wins
    assert "rerank base: bm25" in capsys.readouterr().out


def test_other_embed_model_gets_its_own_files(cli):
    only("--retriever", "dense")
    only("--retriever", "dense", "--embed-model", "x/other")
    only("--retriever", "bm25", "--embed-model", "x/other")
    assert sorted(p.name for p in cli.out.glob("retrieval_*.csv")) == [
        "retrieval_bm25.csv", "retrieval_dense.csv", "retrieval_dense_x__other.csv", "retrieval_metrics.csv"]
    saved = core.read_csv(cli.out / "retrieval_metrics.csv")
    assert {(r["arm"], r["embed_model"]) for r in saved} == {
        ("dense", embed.MODEL_NAME), ("dense", "x/other"), ("bm25", embed.MODEL_NAME)}


def test_a_provider_is_needed_unless_retrieval_only(cli):
    with pytest.raises(SystemExit) as error:
        run.main(["--split", "dev"])
    assert error.value.code == 2 and not cli.calls


def test_split_choices_never_include_test():
    assert "test" not in run.SPLITS
    with pytest.raises(SystemExit) as error:
        run.main(["--split", "test", "--retrieval-only"])
    assert error.value.code == 2


def test_hybrid_page_default_never_opens_chroma(cli):
    cli.monkeypatch.setattr(store, "open_collection", lambda directory: pytest.fail("Chroma was opened"))
    only("--retriever", "hybrid_page")
    assert cli.loaded[-1] == (run.PAGE_EMBED_MODEL, "v1")


def test_script_holdout_and_v2_files_are_separate(cli):
    cli.monkeypatch.setattr(chunk, "corpus_name", lambda: "v2")
    (cli.out.parent / "script_holdout.jsonl").write_text(
        (cli.out.parent / "dev.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    only("--retriever", "hybrid_page", "--matcher", "names")
    run.main(["--split", "script_holdout", "--retrieval-only", "--retriever", "hybrid_page", "--matcher", "names"])
    names = sorted(p.name for p in cli.out.iterdir())
    assert "retrieval_hybrid_page_bge-base-en-v1.5_names_v2.csv".replace("bge-base-en-v1.5", "BAAI__bge-base-en-v1.5") in names
    assert any(n.endswith("_names_v2_script_holdout.csv") for n in names)
    assert "retrieval_metrics_script_holdout.csv" in names
    assert cli.loaded[-1][1] == "names"
    (folder,) = (cli.out.parent / "cache").iterdir()
    assert sorted(p.name for p in folder.iterdir()) == ["config.json", "dev.json", "script_holdout.json"]
    saved = core.read_csv(cli.out / "retrieval_metrics.csv")
    assert {r["arm"] for r in saved} == {"hybrid_page_names_v2"}


def test_leaderboard_row_takes_split_and_v2_suffix(monkeypatch):
    monkeypatch.setattr(chunk, "corpus_name", lambda: "v2", raising=False)
    other = run.PAGE_EMBED_MODEL
    config = hybrid.arm_config("hybrid_page", other)
    overall = ("x", "overall", "all", 4, 0.5, 0.5, *[0.5] * 6)
    row = run.leaderboard_row("gemini", "m", overall, fake_replies(), [{}], config, other, "script_holdout", "names")
    assert (row["arm"], row["split"]) == ("hybrid_page_bge-base_v2b", "script_holdout")
    base = run.leaderboard_row("gemini", "m", overall, fake_replies(), [{}], config, other)
    assert base["config_hash"] != row["config_hash"] and base["split"] == "dev"
