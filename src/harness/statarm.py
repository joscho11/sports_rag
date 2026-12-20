"""The stat tool arm: route a claim, run the tool, turn its rows into passages, log and summarize."""

import json

from src import llm
from src.evals import run as closed_book
from src.rag import pipeline
from src.stats import router

DB_PATH = llm.ROOT / "cache" / "stats" / "nfl.duckdb"
ARM = "hybrid_page_stat"
MAX_PASSAGES = 5  # tool.MAX_ROWS matches it, so no lookup returns a row the prompt would cut
# Tool code changes answers without changing any hashed file; without this a rerun overwrites the earlier run.
TOOL_VERSION = "stage8"
LOG_ROW_KEYS = ("entity_id", "season", "week", "through_week", "column", "game_id", "value", "rank", "n_ranked",
                "measure", "as_of", "stat", "from_week", "opponent", "meetings", "passer_id", "seasons")


def enabled(cfg):
    return bool(cfg.get("stat_tool"))


def _tool():
    from src.stats import tool  # imported here: the database library is only needed when the arm is on

    return tool


def open_store():
    return _tool().open_store()


def as_of(store):
    return f"{store.as_of} week {store.through_week}"


def router_prompt(cfg):
    """The router prompt file the config names, else the router's default."""
    return llm.ROOT / cfg["router_prompt"] if cfg.get("router_prompt") else router.PROMPT


def hash_parts(cfg, store=None):
    """The extra run fingerprint inputs of the stat arm. Empty when the tool is off, so old hashes hold."""
    if not enabled(cfg):
        return {}
    return {"tool": TOOL_VERSION, "rag_v2": closed_book.file_hash(pipeline.STAT_PROMPT),
            "router_prompt": closed_book.file_hash(router_prompt(cfg)), "stats_as_of": as_of(store or open_store())}


def lookup(claim, cfg, store, complete=None):
    """{"route", "result", "rows", "passages"} for one claim. rows and passages are empty without a hit."""
    route = router.route(claim["text"], cfg["provider"], model=cfg["model"], complete=complete,
                         prompt_path=router_prompt(cfg))
    result = None
    if route["stat_checkable"]:
        result = store.execute(route["tool"], route["args"], context=claim["text"])
    rows = result["rows"][:MAX_PASSAGES] if result and not result["error"] else []
    passages = [{"chunk_id": f"stat:{number}", "text": _tool().render_row(row), "metadata": {}, "distance": None}
                for number, row in enumerate(rows, start=1)]
    return {"route": route, "result": result, "rows": rows, "passages": passages}


def _short(value):
    # A model can echo the whole claim into a string arg, and the log must not hold claim text.
    return value[:40] if isinstance(value, str) else value


def log_entry(claim_id, found):
    route, result = found["route"], found["result"]
    args = route["args"]
    return {"claim_id": claim_id,
            "request": {"prefiltered": route["prefiltered"], "stat_checkable": route["stat_checkable"],
                        "tool": route["tool"], "args": args and {k: _short(v) for k, v in args.items()},
                        "value": _short(route["value"]), "comparison": route["comparison"],
                        "calls": route["calls"], "invalid": route["error"] is not None},
            "result": result and {"error": result["error"],
                                  "rows": [{k: row.get(k) for k in LOG_ROW_KEYS} for row in result["rows"]]}}


def write_log(directory, split, provider, claims, replies):
    directory = directory / TOOL_VERSION
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}-{provider}.jsonl"
    path.write_text("".join(json.dumps(log_entry(c["claim_id"], r["stat"]), sort_keys=True) + "\n"
                            for c, r in zip(claims, replies, strict=True)), encoding="utf-8")
    return path


def summarize(records, replies):
    """Run-level routing, tool and stat citation counts."""
    found = [r["stat"] for r in replies]
    errors = [f["result"]["error"] for f in found if f["result"] and f["result"]["error"]]
    gold = [r for r in records if r["stat_gold"]]
    return {
        "n_claims": len(records),
        "n_prefiltered": sum(f["route"]["prefiltered"] for f in found),
        "n_stat_checkable": sum(f["route"]["stat_checkable"] for f in found),
        "n_router_invalid": sum(f["route"]["error"] is not None for f in found),
        "n_with_rows": sum(bool(f["rows"]) for f in found),
        "tool_errors": {name: errors.count(name) for name in sorted(set(errors))},
        "router_calls": sum(f["route"]["calls"] for f in found),
        "router_tokens": sum(f["route"]["tokens"] for f in found),
        "claims_citing_stat": sum(bool(r["n_stat_cites"]) for r in records),
        "n_stat_cites": sum(r["n_stat_cites"] for r in records),
        "n_invalid_stat_cites": sum(r["n_invalid_stat_cites"] for r in records),
        "n_match_stat_cites": sum(r["n_match_stat_cites"] for r in records),
        "n_stat_gold": len(gold),
        "n_stat_gold_match_shown": sum(r["stat_match_shown"] for r in gold),
        "n_stat_gold_match_cited": sum(bool(r["n_match_stat_cites"]) for r in gold),
        "n_stat_gold_correct_and_matched": sum(r["correct"] and bool(r["n_match_stat_cites"]) for r in gold),
    }
