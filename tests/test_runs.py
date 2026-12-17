"""Tests for src/runs.py. Every file goes to a temporary folder."""

import csv

import pytest

from src import runs


def read(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_config_hash_ignores_order_and_sees_changes():
    first = runs.config_hash(model="m", k=5)
    assert first == runs.config_hash(k=5, model="m")
    assert first != runs.config_hash(model="m", k=6)
    assert len(first) == 12
    int(first, 16)  # raises if it is not hex


def test_log_run_creates_file_and_fills_blanks(tmp_path):
    path = tmp_path / "new" / "leaderboard.csv"
    row = {"stage": "s", "n": 3}
    written = runs.log_run(row, path)
    assert path.read_text(encoding="utf-8").splitlines()[0] == ",".join(runs.COLUMNS)
    [saved] = read(path)
    assert saved["run_id"] == written[0]["run_id"] != ""
    assert saved["timestamp"] == written[0]["timestamp"] != ""
    assert (saved["n"], saved["accuracy"]) == ("3", "")
    assert row == {"stage": "s", "n": 3}  # the caller's dict is untouched


def test_log_run_keeps_given_run_id_and_timestamp(tmp_path):
    path = tmp_path / "leaderboard.csv"
    runs.log_run({"run_id": "r1", "timestamp": "t1"}, path)
    assert (read(path)[0]["run_id"], read(path)[0]["timestamp"]) == ("r1", "t1")


def test_log_run_replaces_same_hash_only(tmp_path):
    path = tmp_path / "leaderboard.csv"
    runs.log_run([{"model": "setup"}, {"model": "old", "config_hash": "aaa"},
                  {"model": "other", "config_hash": "bbb"}], path)
    runs.log_run({"model": "new", "config_hash": "aaa"}, path)
    runs.log_run({"model": "setup again", "config_hash": ""}, path)
    assert [r["model"] for r in read(path)] == ["setup", "other", "new", "setup again"]


def test_unknown_column_leaves_file_alone(tmp_path):
    path = tmp_path / "leaderboard.csv"
    runs.log_run({"model": "m"}, path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        runs.log_run({"latency": 1}, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_rerun_with_same_config_hash_replaces_its_rows(tmp_path):
    """A repeated closed-book run must not leave two rows behind, and must keep the newest numbers."""
    path = tmp_path / "leaderboard.csv"
    first = {"stage": "03_closed_book", "provider": "gemini", "split": "dev", "n": 320,
             "config_hash": runs.config_hash(model="m", split="dev"), "macro_f1": 0.5, "accuracy": 0.5,
             "recall_supported": 0.6}
    runs.log_run([first, {**first, "provider": "ollama", "config_hash": runs.config_hash(model="o")}], path)
    runs.log_run({**first, "macro_f1": 0.6, "recall_supported": 0.7}, path)
    rows = read(path)
    mine = [r for r in rows if r["config_hash"] == first["config_hash"]]
    assert len(rows) == 2 and len(mine) == 1
    assert mine[0]["macro_f1"] == "0.6" and mine[0]["recall_supported"] == "0.7"


def test_superseded_defaults_to_false_including_old_rows(tmp_path):
    path = tmp_path / "leaderboard.csv"
    path.write_text("model,config_hash\nold,aaa\n", encoding="utf-8")
    runs.log_run([{"model": "new"}, {"model": "flagged", "superseded": "true"}], path)
    assert [r["superseded"] for r in read(path)] == ["false", "false", "true"]


def test_update_run_edits_matching_rows_in_place(tmp_path):
    path = tmp_path / "leaderboard.csv"
    runs.log_run([{"model": "a", "config_hash": "aaa"}, {"model": "b", "config_hash": "bbb"},
                  {"model": "c", "config_hash": "ccc"}], path)
    runs.update_run("bbb", path, superseded="true", precision_not_found=0.32)
    rows = read(path)
    assert [r["model"] for r in rows] == ["a", "b", "c"]
    assert [r["superseded"] for r in rows] == ["false", "true", "false"]
    assert rows[1]["precision_not_found"] == "0.32"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("wanted, fields", [("zzz", {"model": "x"}), ("", {"model": "x"}), ("aaa", {"nope": 1})])
def test_update_run_errors_leave_file_alone(tmp_path, wanted, fields):
    path = tmp_path / "leaderboard.csv"
    runs.log_run([{"model": "a", "config_hash": "aaa"}, {"model": "setup"}], path)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        runs.update_run(wanted, path, **fields)
    assert path.read_bytes() == before


def test_arm_column_is_written_and_defaults_blank(tmp_path):
    path = tmp_path / "leaderboard.csv"
    runs.log_run([{"stage": "s", "arm": "bm25", "config_hash": "a"}, {"stage": "t", "config_hash": "b"}], path)
    saved = read(path)
    assert [r["arm"] for r in saved] == ["bm25", ""]
