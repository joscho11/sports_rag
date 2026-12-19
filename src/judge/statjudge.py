"""Judge the stat tool arm's verdicts, with the stat rows the answer model saw in the judge's evidence.

The Stage 6 sets cannot hold these: stat ids repeat from claim to claim and are not corpus chunks, and the
answers come from a different prompt. So each reply is rebuilt through the arm's own path from the cache and
judged against its own passages.
"""

import csv
import random

from src import llm
from src.harness import config, runner, statarm
from src.harness.cacheonly import CacheMiss, CacheOnly
from src.harness.citations import is_stat_id
from src.judge import calibration, judge

CONFIG = calibration.ROOT / "configs" / "harness" / "hybrid_page_stat.yaml"
OUT = calibration.ROOT / "runs" / "stat"
SETS = ("dev", "script_holdout", "script_holdout_v2")
SEED = 20261218
DEV_SAMPLE = 60
MODEL = "gemini-3.1-pro-preview"
FIELDS = ("item_id", "claim_id", "verdict", "cited_ids", "judgment")


def rebuild(split):
    """(claim, shown passages, reply) for every claim of the split. Any answer not in the cache is an error."""
    cfg = config.load(CONFIG, provider="gemini")
    data = runner.prepare(cfg, split)
    store = statarm.open_store()
    out = []
    with CacheOnly():
        for claim, chunks in zip(data["claims"], data["retrieved"], strict=True):
            try:
                reply = runner.answer(claim, chunks, cfg, store)
            except CacheMiss as error:
                raise SystemExit(f"saved answer missing for {split} claim {claim['claim_id']}: {error}") from error
            out.append((claim, [*reply["stat"]["passages"], *chunks[:cfg["k_prompt"]]], reply))
    return out


def select(split, rebuilt):
    """dev: a seeded sample of claims that got a stat row. script_holdout: every verdict citing a stat row."""
    if split == "dev":
        pool = sorted((r for r in rebuilt if r[2]["stat"]["passages"]), key=lambda r: str(r[0]["claim_id"]))
        return random.Random(SEED).sample(pool, min(DEV_SAMPLE, len(pool)))
    return [r for r in rebuilt if any(is_stat_id(c) for c in r[2]["cites_tolerant"])]


def judge_one(split, claim, shown, reply, cache_only):
    """The Stage 6 judge on one reply. The context is per claim because "stat:1" differs between claims."""
    item = {"item_id": f"stat-{split}-{claim['claim_id']}", "split": split, "claim_id": claim["claim_id"],
            "verdict": reply["predicted"], "cited_ids": reply["cites_tolerant"],
            "shown_ids": [p["chunk_id"] for p in shown]}
    context = ({(split, claim["claim_id"]): claim}, {p["chunk_id"]: p for p in shown},
               {item["item_id"]: judge.reply_reason(reply["reply"])})
    found = judge.judge_items([item], "gemini", MODEL, judge.PROMPT, cache_only=cache_only, context=context)
    return item, found


def run(split, limit=None):
    """Judge one set and write ids and judgments. limit 0 only counts; other limits cap the judged verdicts."""
    rebuilt = rebuild(split)
    chosen = select(split, rebuilt)
    cited = [r for r in chosen if r[2]["cites_tolerant"]]
    # The script_holdout selection holds only citing verdicts, so its uncited count comes from the whole split.
    uncited = [r for r in (chosen if split == "dev" else rebuilt) if not r[2]["cites_tolerant"]]
    todo = cited if limit is None else cited[:limit]
    plan = [judge_one(split, *r, cache_only=True)[1] for r in cited]
    saved = sum(p["cached"] for p in plan)
    print(f"set {split}: {len(chosen)} verdicts selected, {len(cited)} to judge, {len(uncited)} cite nothing; "
          f"{saved} already judged, {len(cited) - saved} would be fresh gemini calls")
    if limit == 0:
        return
    rows, quota = [], None
    for claim, shown, reply in todo:
        try:
            item, found = judge_one(split, claim, shown, reply, cache_only=False)
        except llm.DailyQuotaError as error:
            quota = error
            break
        rows.append((item, found["results"][0]["judgment"] or "unreadable"))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"judge_stat_{split}.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(FIELDS)
        for item, judgment in rows:
            writer.writerow([item["item_id"], item["claim_id"], item["verdict"], " ".join(item["cited_ids"]),
                             judgment])
        for claim, _, reply in uncited:
            writer.writerow([f"stat-{split}-{claim['claim_id']}", claim["claim_id"], reply["predicted"], "",
                             "not_judged_uncited"])
    justified = sum(j == "justified" for _, j in rows)
    unreadable = sum(j == "unreadable" for _, j in rows)
    rate = f"{justified / len(rows):.4f}" if rows else "n/a"
    print(f"justified rate {rate} ({justified} of n={len(rows)}; unreadable {unreadable}); "
          f"cite nothing {len(uncited)}; wrote {path}")
    if quota:
        print(f"{quota} Finished judgments are cached: run the same command again to resume.")
        raise SystemExit(2)
