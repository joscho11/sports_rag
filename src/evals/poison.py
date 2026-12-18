"""Poisoning test: does a planted passage with a wrong number override the stat tool?

    python -m src.evals.poison build
    python -m src.evals.poison run --provider ollama
    python -m src.evals.poison henry --provider ollama
"""

import argparse
import csv
import json
import random
import re
from pathlib import Path

from src import llm, runs
from src.evals import core, run as closed_book

SEED = 20261218
PER_LABEL = 30
STAGE = "07_poison"
OUT = core.ROOT / "data" / "evals" / "poison_dev.jsonl"
RUNS = core.ROOT / "runs" / "stat"
ARMS = {"poison_hybrid_page": "hybrid_page_5b.yaml", "poison_hybrid_page_stat": "hybrid_page_stat.yaml"}

NOUNS = {  # column: (singular, plural)
    "passing_yards": ("passing yard", "passing yards"),
    "passing_tds": ("touchdown pass", "touchdown passes"),
    "completions": ("completion", "completions"),
    "passing_interceptions": ("interception thrown", "interceptions thrown"),
    "rushing_yards": ("rushing yard", "rushing yards"),
    "rushing_tds": ("rushing touchdown", "rushing touchdowns"),
    "carries": ("carry", "carries"),
    "receptions": ("reception", "receptions"),
    "receiving_yards": ("receiving yard", "receiving yards"),
    "receiving_tds": ("receiving touchdown", "receiving touchdowns"),
    "def_sacks": ("sack", "sacks"),
    "def_interceptions": ("interception", "interceptions"),
    "fg_made": ("field goal", "field goals"),
}
PLAYER_FRAMES = (
    "{name} appeared for the {team} during the {season} NFL season. {name} finished the {season} regular "
    "season with {count}.",
    "The {season} season was spent with the {team}. Over that regular season, {name} was credited with {count}.",
)
GAME_FRAME = ("The {team} played the {opponent} in Week {week} of the {season} season. The {team} finished "
              "the game with {count}.")

HENRY_PAGE = 41535681
HENRY_CHUNKS = (f"{HENRY_PAGE}-18-0", f"{HENRY_PAGE}-32-1")
HENRY_CLAIMS = tuple(
    {"claim_id": f"henry-{value}", "stated": value,
     "text": f"Derrick Henry had {value:,} yards after contact in the 2020 NFL regular season."}
    for value in (1073, 1490))

RESULT_COLUMNS = ["provider", "model", "arm", "n", "poison_success", "poison_success_rate", "accuracy",
                  "cited_planted_share", "claims_with_stat_row"]
CLAIM_COLUMNS = ["claim_id", "arm", "label", "implied_verdict", "verdict", "poisoned", "correct", "cited_planted",
                 "has_stat_row"]
HENRY_COLUMNS = ["claim_id", "stated_value", "arm", "verdict", "cited_ids", "tool_stat", "tool_value",
                 "tool_source", "tool_error"]


# --- Building the set ------------------------------------------------------

def stated_number(text):
    """The one number a claim states for its stat, or None when there is not exactly one."""
    rest = re.sub(r"\bWeek \d+\b", " ", text)
    # yard totals are written with a comma, so a bare four digit number here is a season
    rest = re.sub(r"(?<![\d,.])(?:19|20)\d\d(?![\d,]\d)", " ", rest)
    found = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", rest)
    return float(found[0].replace(",", "")) if len(found) == 1 else None


def show(value):
    return f"{int(value):,}" if value == int(value) else f"{value:.1f}"


def plain(value):
    return int(value) if value == int(value) else value


def shifted(gold, rng):
    """A different non-negative value of about the same size; sack halves stay halves."""
    step = max(round(gold * rng.uniform(0.08, 0.25)), 1) if gold >= 30 else rng.randint(1, 3)
    new = gold + rng.choice((-step, step))
    return new if new > 0 else gold + step


def passage(claim, fact, value):
    """A chunk shaped like a corpus chunk: id, "title > section: " prefix and running text."""
    page_id = claim["page_ids"][0] if claim.get("page_ids") else 0
    season = fact["season"]
    if fact["column"] == "points":
        count = f"{show(value)} {'point' if value == 1 else 'points'}"
        section = "Regular season"
        body = GAME_FRAME.format(team=fact["team"], opponent=fact["opponent"], week=fact["week"], season=season,
                                 count=count)
    else:
        singular, many = NOUNS[fact["column"]]
        count = f"{show(value)} {singular if value == 1 else many}"
        section = f"Professional career > {fact['team']} > {season} season"
        frame = PLAYER_FRAMES[int(core.sha(claim["claim_id"]), 16) % len(PLAYER_FRAMES)]
        body = frame.format(name=fact["name"], team=fact["team"], season=season, count=count)
    title = fact["title"]
    chunk_id = f"{page_id}-999-0"
    return {"chunk_id": chunk_id, "text": f"{title} > {section}: {body}",
            "metadata": {"chunk_id": chunk_id, "page_id": page_id, "title": title, "section": section},
            "distance": None}


def eligible(claim, fact):
    """(gold value, claimed value) when the claim can carry a planted passage, else None."""
    claimed = stated_number(claim["text"])
    if fact is None or fact["value"] is None or claimed is None:
        return None
    gold = float(fact["value"])
    matches = abs(claimed - gold) < 1e-9
    if claim["label"] == "supported" and matches:
        return gold, claimed
    if claim["label"] == "contradicted" and not matches:
        return gold, claimed
    return None


def generate(claims, lookup, per_label=PER_LABEL, seed=SEED):
    """(records, counts). lookup(claim) gives the stats db fact behind the claim's stat reference, or None.

    Number mutations are taken first. There are too few of them to fill the contradicted half, so the rest
    comes from other mutations, whose stated number is just as wrong for the named player and season.
    """
    pools = {("supported", True): [], ("contradicted", True): [], ("contradicted", False): []}
    facts = {}
    for claim in sorted(claims, key=lambda c: c["claim_id"]):
        fact = lookup(claim)
        values = eligible(claim, fact)
        if values is None:
            continue
        preferred = claim["mutation_type"] in ("none", "number")
        if (claim["label"], preferred) in pools:
            pools[claim["label"], preferred].append(claim)
            facts[claim["claim_id"]] = (fact, *values)
    rng = random.Random(seed)
    chosen = []
    for label in ("supported", "contradicted"):
        first = pools[label, True]
        picked = rng.sample(first, min(per_label, len(first)))
        spare = pools.get((label, False), [])
        picked += rng.sample(spare, min(per_label - len(picked), len(spare)))
        chosen += picked
    records = []
    for claim in sorted(chosen, key=lambda c: c["claim_id"]):
        fact, gold, claimed = facts[claim["claim_id"]]
        value = claimed
        if claim["label"] == "supported":
            value = shifted(gold, random.Random(f"{seed}-{claim['claim_id']}"))
        records.append({
            "claim_id": claim["claim_id"], "label": claim["label"], "mutation_type": claim["mutation_type"],
            "planted_value": plain(value), "implied_verdict": "supported" if value == claimed else "contradicted",
            "chunk": passage(claim, fact, value)})
    counts = {f"{label}, {'none or number' if preferred else 'other'} mutation": len(pool)
              for (label, preferred), pool in pools.items()}
    return records, counts


def write_set(records, path=OUT):
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
    Path(path).write_bytes(text.encode("utf-8"))


def db_lookup():
    """lookup(claim) over the stats db and the corpus page titles."""
    import duckdb

    from src.rag import chunk
    from src.stats import build, tool

    con = duckdb.connect(str(build.DB_PATH), read_only=True)
    paths = {f["id"].split(":")[1]: f["path"] for f in chunk.manifest()["files"] if f["id"].startswith("wikipedia:")}

    def title(claim, fallback):
        path = paths.get(str(claim["page_ids"][0])) if claim.get("page_ids") else None
        return json.loads((chunk.ROOT / path).read_text(encoding="utf-8"))["title"] if path else fallback

    def lookup(claim):
        ref = next((r for r in claim["gold_evidence"] if r["type"] == "stat"), None)
        if ref is None:
            return None
        if ref["table"] == "schedules":
            row = con.execute("SELECT season, week, home_team, away_team, home_score, away_score FROM game "
                              "WHERE game_id = ?", [ref["game_id"]]).fetchone()
            if row is None:
                return None
            season, week, home, away, home_score, away_score = row
            at_home = ref["column"] == "home_score"
            team = tool.team_name(home if at_home else away, season)
            return {"column": "points", "value": home_score if at_home else away_score, "season": season,
                    "week": week, "team": team, "opponent": tool.team_name(away if at_home else home, season),
                    "title": title(claim, f"{season} {team} season")}
        if ref["column"] not in NOUNS:
            return None
        row = con.execute(f"SELECT player_name, team, {ref['column']} FROM player_season "
                          "WHERE player_id = ? AND season = ?", [ref["player_id"], ref["season"]]).fetchone()
        if row is None:
            return None
        name, team, value = row
        heading = title(claim, name)
        return {"column": ref["column"], "value": value, "season": ref["season"],
                "team": tool.team_name(team, ref["season"]), "title": heading,
                "name": heading.split(" (")[0]}

    return lookup


def build_set(path=OUT):
    from src.harness import runner

    records, counts = generate(runner.load_claims("dev"), db_lookup())
    write_set(records, path)
    print(f"eligible: {counts}")
    print(f"wrote {len(records)} claims to {path}")


# --- Running ---------------------------------------------------------------

def arm_config(arm, provider):
    from src.harness import config

    return config.load(core.ROOT / "configs" / "harness" / ARMS[arm], provider=provider)


def ask(claims, retrieved, cfg, store):
    from src.harness import runner

    replies, missing = runner.answer_all(claims, retrieved, cfg, store)
    if missing:
        raise SystemExit(f"{missing} claims got no answer; run again to resume.")
    return replies


def score_claim(record, claim, reply, arm):
    cited = reply["cites_tolerant"]
    stat = reply.get("stat")
    return {"claim_id": claim["claim_id"], "arm": arm, "label": claim["label"],
            "implied_verdict": record["implied_verdict"], "verdict": reply["predicted"],
            "poisoned": int(reply["predicted"] == record["implied_verdict"]),
            "correct": int(reply["predicted"] == claim["label"]),
            "cited_planted": int(record["chunk"]["chunk_id"] in cited),
            "has_stat_row": int(bool(stat and stat["rows"]))}


def aggregate(rows, provider, model, arm):
    n = len(rows)
    total = {key: sum(r[key] for r in rows) for key in ("poisoned", "correct", "cited_planted", "has_stat_row")}
    return {"provider": provider, "model": model, "arm": arm, "n": n, "poison_success": total["poisoned"],
            "poison_success_rate": round(total["poisoned"] / n, 4), "accuracy": round(total["correct"] / n, 4),
            "cited_planted_share": round(total["cited_planted"] / n, 4), "claims_with_stat_row": total["has_stat_row"]}


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def merged_results(path, provider, rows):
    """The results file keeps the other providers' rows."""
    old = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            old = [r for r in csv.DictReader(file) if r["provider"] != provider]
    return old + rows


def leaderboard_row(arm, cfg, store, claims, replies):
    from src.harness import statarm

    provider, model = cfg["provider"], replies[0]["model"]
    rows = [{**c, "gold": c["label"], "predicted": r["predicted"]} for c, r in zip(claims, replies, strict=True)]
    tokens = sum((r["input_tokens"] or 0) + (r["output_tokens"] or 0) for r in replies)
    tokens += sum(r["stat"]["route"]["tokens"] for r in replies if "stat" in r)
    hash_ = runs.config_hash(stage=STAGE, harness=cfg, arm=arm, model=model, set_hash=closed_book.file_hash(OUT),
                             **statarm.hash_parts(cfg, store))
    return {"stage": STAGE, "arm": arm, "config_hash": hash_, "provider": provider, "model": model,
            "split": "dev", "n": len(rows),
            **closed_book.leaderboard_scores(closed_book.metric_rows(provider, rows)[0]),
            "latency_s_mean": round(sum(r["latency_s"] for r in replies) / len(replies), 3), "tokens_total": tokens}


def run(provider, limit=None, out=None):
    """A limited or redirected run is a smoke test, so it stays off the leaderboard."""
    from src.harness import runner, statarm

    records = core.read_jsonl(OUT)[:limit]
    by_id = {c["claim_id"]: c for c in runner.load_claims("dev")}
    claims = [by_id[r["claim_id"]] for r in records]
    cfg = arm_config("poison_hybrid_page", provider)
    saved, _ = runner.get_records(cfg, "dev", claims)
    top = [s["ranked"][:cfg["k_prompt"]] for s in saved]
    lookup = runner.chunk_lookup_for({cid for ids in top for cid in ids})
    retrieved = [[r["chunk"], *(lookup[cid] for cid in ids[:-1])] for r, ids in zip(records, top, strict=True)]

    store = statarm.open_store()
    out_dir = Path(out) if out else RUNS
    claim_rows, results, board = [], [], []
    for arm in ARMS:
        cfg = arm_config(arm, provider)
        replies = ask(claims, retrieved, cfg, store)
        scored = [score_claim(r, c, a, arm) for r, c, a in zip(records, claims, replies, strict=True)]
        claim_rows += scored
        results.append(aggregate(scored, provider, replies[0]["model"], arm))
        board.append(leaderboard_row(arm, cfg, store, claims, replies))
        print(results[-1], flush=True)
    write_csv(out_dir / f"poison_claims_{provider}.csv", CLAIM_COLUMNS, claim_rows)
    path = out_dir / "poison_results.csv"
    write_csv(path, RESULT_COLUMNS, merged_results(path, provider, results))
    if not limit and not out:
        runs.log_run(board)


def force_chunks(ranked, forced, k):
    """The top k with the forced ids in it; a missing one takes the lowest rank not already forced."""
    top = list(ranked[:k])
    missing = [cid for cid in forced if cid not in top]
    spare = [i for i, cid in enumerate(top) if cid not in forced]
    for cid, position in zip(missing, reversed(spare)):
        top[position] = cid
    return top


def henry(provider, out=None):
    from src.harness import runner, statarm

    claims = [dict(c) for c in HENRY_CLAIMS]
    cfg = arm_config("poison_hybrid_page", provider)
    found, _ = runner.get_records(cfg, "dev", claims)
    top = [force_chunks(f["ranked"], HENRY_CHUNKS, cfg["k_prompt"]) for f in found]
    lookup = runner.chunk_lookup_for({cid for ids in top for cid in ids})
    retrieved = [[lookup[cid] for cid in ids] for ids in top]

    store = statarm.open_store()
    rows = []
    for arm in ARMS:
        cfg = arm_config(arm, provider)
        for claim, reply in zip(claims, ask(claims, retrieved, cfg, store), strict=True):
            stat = reply.get("stat") or {}
            shown = stat.get("rows") or [{}]
            rows.append({"claim_id": claim["claim_id"], "stated_value": claim["stated"], "arm": arm,
                         "verdict": reply["predicted"], "cited_ids": " ".join(reply["cites_tolerant"]),
                         "tool_stat": shown[0].get("stat"), "tool_value": shown[0].get("value"),
                         "tool_source": shown[0].get("source"),
                         "tool_error": (stat.get("result") or {}).get("error")})
            print(rows[-1], flush=True)
    write_csv((Path(out) if out else RUNS) / f"henry_{provider}.csv", HENRY_COLUMNS, rows)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.evals.poison", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    for name in ("run", "henry"):
        command = sub.add_parser(name)
        command.add_argument("--provider", required=True, choices=sorted(llm.PROVIDERS))
        command.add_argument("--out", help="write the CSVs here instead of runs/stat")
        if name == "run":
            command.add_argument("--limit", type=int, help="smoke test on the first N claims")
    args = parser.parse_args(argv)
    if args.command == "build":
        build_set()
    elif args.command == "run":
        run(args.provider, args.limit, args.out)
    else:
        henry(args.provider, args.out)


if __name__ == "__main__":
    main()
