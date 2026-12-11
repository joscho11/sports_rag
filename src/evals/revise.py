"""Stage 3 close-out edits to train and dev (D12). Test is never written.

    python -m src.evals.revise apply   # script holdout, pre-1999 claims, label sheets, leak numbers
    python -m src.evals.revise leak    # print the wording-leak classifier before and after

`apply` can be run again: it changes nothing once the edits are in. Do not run `run build` afterwards,
it would put the script claims back and rewrite test.
"""

import json
import random
import re
import subprocess
import sys
from collections import Counter

from src.evals import core, run, stat
from src.evals.core import EVALS, LABELS, ROOT, SEED, SPLITS
from src.evals.other import kind_of
from src.evals.stat import STATS, nudge, show, wording

HOLDOUT = EVALS / "script_holdout.jsonl"
SCRIPT_SHEET = EVALS / "joseph_script_label.csv"  # gitignored
RELABEL_SHEET = EVALS / "joseph_relabel.csv"  # gitignored
LEAK_BEFORE = ROOT / "runs" / "03_evals" / "leak_before.json"
FIRST_TABLE_SEASON = core.SEASONS[0]
# (group header, column header) -> stat column, for the season tables on player pages
TABLE_COLUMNS = {
    ("Passing", "Cmp"): "completions", ("Passing", "Yds"): "passing_yards", ("Passing", "TD"): "passing_tds",
    ("Passing", "Int"): "passing_interceptions", ("Rushing", "Att"): "carries", ("Rushing", "Yds"): "rushing_yards",
    ("Rushing", "TD"): "rushing_tds", ("Receiving", "Rec"): "receptions", ("Receiving", "Yds"): "receiving_yards",
    ("Receiving", "TD"): "receiving_tds", ("Interceptions", "Int"): "def_interceptions",
    ("Field goals", "FGM"): "fg_made",
}
SKIP_SECTION = re.compile(r"post-?season|playoff|college|CFL|UFL|XFL|USFL|AFL|Olympic", re.I)
PATTERN = ("supported", "number", "supported", "year")  # half supported


# --- Pre-1999 season tables on Wikipedia ------------------------------------

def season_table(data, page_id):
    """({(season, column): value}, {season: row text}) for 1950-1998 from NFL regular-season tables.

    A season that appears twice (a trade, two tables) is dropped.
    """
    found, rows, seen = {}, {}, Counter()
    groups = active = None
    lines = data.lines(page_id)
    for i, (section, line) in enumerate(lines):
        cells = [c.strip() for c in line.split(" | ")]
        if cells[:2] == ["Year", "Team"]:
            if i + 1 < len(lines) and lines[i + 1][1].startswith("Year | Team |"):  # group row, then abbreviations
                groups, active = cells, None
            elif groups and not SKIP_SECTION.search(section):
                active, groups = (groups, cells), None
            else:
                active = groups = None
            continue
        if not active:
            continue
        if not re.fullmatch(r"\d{4}", cells[0]):
            active = None  # "Career" or anything else ends the table
            continue
        if len(cells) != len(active[1]):
            continue
        season = int(cells[0])
        seen[season] += 1
        if not 1950 <= season < FIRST_TABLE_SEASON or "TM" in cells[1].upper():
            continue
        rows[season] = line
        for group, abbr, cell in zip(*active, cells):
            column = TABLE_COLUMNS.get((group, abbr))
            if column and re.fullmatch(r"\d[\d,]*", cell):
                found[season, column] = int(cell.replace(",", ""))
    drop = {s for s, n in seen.items() if n > 1}
    return ({k: v for k, v in found.items() if k[0] not in drop},
            {s: row for s, row in rows.items() if s not in drop})


def old_table_claims(data, split, count, taken):
    """Up to count supported / contradicted claims, worded like the stat claims, about seasons before 1999."""
    rng = random.Random(f"{SEED}-pre1999-{split}")
    tables, cells = {}, {}
    for page_id in data.players(split):
        values, rows = season_table(data, page_id)
        options = [(page_id, s, c) for (s, c), v in sorted(values.items()) if v >= STATS[c][0]]
        if options:
            tables[page_id] = (values, rows)
            cells.setdefault(data.cell(page_id), []).append(rng.sample(options, len(options)))
    # one candidate per page first, so the two-claim cap is reached last
    queues = {cell: [o[0] for o in opts] + [o[1] for o in opts if len(o) > 1] for cell, opts in cells.items()}
    used, seen = Counter(), set(taken)

    def take(candidate, kind):
        page_id, season, column = candidate
        if used[page_id] >= 2:
            return None
        values, rows = tables[page_id]
        minimum, phrase, _ = STATS[column]
        value, claimed, year = values[season, column], values[season, column], season
        if kind == "number":
            claimed = nudge(value, minimum, rng)
        elif kind == "year":
            others = [s for (s, c), v in values.items() if c == column and v >= minimum and v != value]
            if not others:
                return None
            year = rng.choice(sorted(others))
        name = core.display_name(data.pages[page_id]["title"])
        words = wording(name, phrase.format(show(claimed)), year, f"{page_id}|{year}|{column}")
        if words in seen or (kind != "supported" and claimed == values[year, column]):
            return None
        seen.add(words)
        used[page_id] += 1
        gold = [{"type": "page_row", "page_id": page_id, "season": year, "column": column,
                 "sha256": core.sha(rows[year])}]
        label = "supported" if kind == "supported" else "contradicted"
        return data.claim(words, label, "stat", split, "none" if kind == "supported" else kind, gold, [page_id], year)

    return core.spread(queues, count, take, PATTERN)


# --- The wording-leak classifier ---------------------------------------------

def leak_scores(train, dev, only_stat_style=False):
    """TF-IDF + logistic regression on train claim text, scored on dev. Returns macro F1 and recalls."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, recall_score

    def keep(c):
        if c["label"] not in LABELS:
            return False
        return not only_stat_style or c["source_type"] == "stat" or (
            c["source_type"] == "not_found" and kind_of(c)[0] == "old_season")

    train, dev = [c for c in train if keep(c)], [c for c in dev if keep(c)]
    vector = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    model = LogisticRegression(C=10, max_iter=2000, class_weight="balanced", random_state=SEED)
    model.fit(vector.fit_transform([c["text"] for c in train]), [c["label"] for c in train])
    gold = [c["label"] for c in dev]
    predicted = model.predict(vector.transform([c["text"] for c in dev]))
    recalls = recall_score(gold, predicted, labels=list(LABELS), average=None, zero_division=0)
    return {"n_train": len(train), "n_dev": len(dev),
            "macro_f1": round(float(f1_score(gold, predicted, average="macro", labels=sorted(set(gold)),
                                              zero_division=0)), 3),
            "recall": dict(zip(LABELS, (round(float(r), 3) for r in recalls)))}


def git_claims(split):
    """The claim file as committed (a31bcbb), for the 'before' leak numbers."""
    shown = subprocess.run(["git", "show", f"HEAD:data/evals/{split}.jsonl"], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8", check=True).stdout
    return [json.loads(line) for line in shown.splitlines() if line]


def leak_report():
    """{'before': ..., 'after': ...} each with all-claims and stat-style-only scores."""
    before = json.loads(LEAK_BEFORE.read_text(encoding="utf-8"))
    train, dev, test = (core.read_jsonl(EVALS / f"{s}.jsonl") for s in ("train", "dev", "test"))
    after = {"all": leak_scores(train, dev), "stat_style": leak_scores(train, dev, True)}
    on_test = {"all": leak_scores(train, test), "stat_style": leak_scores(train, test, True)}
    return {"before": before, "after": after, "after_on_test": on_test}


# --- Label sheets ------------------------------------------------------------

def script_sheet(data, claims):
    """Sheet for the needs_joseph script claims: claim, whatever evidence the pipeline found, blank label."""
    extracted = {r["text"].strip(): r for r in core.read_jsonl(core.PRIVATE / "evidence_extracted.jsonl")} \
        if (core.PRIVATE / "evidence_extracted.jsonl").exists() else {}
    extracted.update({r["text"].strip(): r for r in core.read_jsonl(core.PRIVATE / "script_extracted.jsonl")})
    rows = []
    for c in claims:
        if c["label"] != "needs_joseph":
            continue
        meta = extracted.get(c["text"].strip(), {})
        found = [f"script: {meta.get('script_slug', '?')} (stat: {meta.get('stat', '?')}, value: {meta.get('value', '?')})"]
        found += [data.pages[i]["url"] for i in c["page_ids"]]
        rows.append((c["claim_id"], c["split"], c["text"], " || ".join(found), ""))
    core.write_csv(SCRIPT_SHEET, ["claim_id", "origin_split", "claim", "evidence_found", "joseph_label"], rows,
                   encoding="utf-8-sig")
    return len(rows)


def relabel_sheet(valid):
    """Joseph-labelled rows whose claims are no longer in the claim set, with a blank label to fill in."""
    old = {r["claim_id"]: r for r in core.read_csv(run.LABEL_FILE)}
    gone = [r for r in core.read_csv(EVALS / "joseph_labels_only.csv") if r["claim_id"] not in valid]
    rows = [(r["claim_id"], old[r["claim_id"]]["source_type"], old[r["claim_id"]]["claim"],
             old[r["claim_id"]]["evidence"], r["auto_label"], r["joseph_label"], "") for r in gone]
    core.write_csv(RELABEL_SHEET, ["claim_id", "source_type", "claim", "evidence", "auto_label",
                                   "old_joseph_label", "joseph_label"], rows, encoding="utf-8-sig")
    return len(rows)


def agreement(valid):
    """Joseph vs automatic labels on the rows whose claims still exist: (same, total, by source)."""
    rows = [r for r in core.read_csv(EVALS / "joseph_labels_only.csv") if r["claim_id"] in valid]
    by_source = {}
    for r in rows:
        hit, n = by_source.get(valid[r["claim_id"]], (0, 0))
        by_source[valid[r["claim_id"]]] = (hit + (r["auto_label"] == r["joseph_label"]), n + 1)
    return sum(r["auto_label"] == r["joseph_label"] for r in rows), len(rows), by_source


# --- Apply -------------------------------------------------------------------

def apply():
    data = core.Data()
    train, dev, test = (core.read_jsonl(EVALS / f"{s}.jsonl") for s in ("train", "dev", "test"))
    if not LEAK_BEFORE.exists():
        LEAK_BEFORE.write_text(json.dumps({
            "all": leak_scores(git_claims("train"), git_claims("dev")),
            "stat_style": leak_scores(git_claims("train"), git_claims("dev"), True),
            "on_test_all": leak_scores(git_claims("train"), git_claims("test")),
            "on_test_stat_style": leak_scores(git_claims("train"), git_claims("test"), True)}, indent=1),
            encoding="utf-8")
    # script claims as committed (a31bcbb): train and dev no longer hold them, test keeps its 2
    scripts = [c for split in SPLITS for c in git_claims(split) if c["source_type"] == "script"]
    core.write_jsonl(HOLDOUT, sorted(scripts, key=lambda c: c["claim_id"]))
    train = [c for c in train if c["source_type"] != "script"]
    dev = [c for c in dev if c["source_type"] != "script"]

    taken = {c["text"] for rows in (train, dev, test) for c in rows}
    ids = {c["claim_id"] for rows in (train, dev, test) for c in rows}
    for split, rows in (("train", train), ("dev", dev)):
        old = sum(c["source_type"] == "not_found" and kind_of(c)[0] == "old_season" for c in rows)
        have = sum(c["source_type"] == "stat" and c["claim_season"] < FIRST_TABLE_SEASON for c in rows)
        added = old_table_claims(data, split, max(2 * old - have, 0), taken)
        added = [c for c in added if c["claim_id"] not in ids]
        rows += added
        print(f"{split}: {old} pre-1999 stat-style not_found; added {Counter(c['label'] for c in added)}")
    for split, rows in (("train", train), ("dev", dev)):
        core.write_jsonl(EVALS / f"{split}.jsonl", sorted({c["claim_id"]: c for c in rows}.values(),
                                                         key=lambda c: c["claim_id"]))
    everything = [c for s in SPLITS for c in core.read_jsonl(EVALS / f"{s}.jsonl")] + scripts
    valid = {c["claim_id"]: c["source_type"] for c in everything}
    print("script holdout:", len(scripts), dict(Counter((c["split"], c["label"]) for c in scripts)))
    print("joseph script sheet rows:", script_sheet(data, scripts))
    print("joseph relabel sheet rows:", relabel_sheet(valid))
    print("agreement on still-valid rows: %d/%d" % agreement(valid)[:2], agreement(valid)[2])
    for split in SPLITS:
        rows = core.read_jsonl(EVALS / f"{split}.jsonl")
        print(split, len(rows), dict(sorted(Counter((c["source_type"], c["label"]) for c in rows).items())))
    print(json.dumps(leak_report(), indent=1))


def rebuild_test():
    """Test v2 (D14): drop its 2 script claims (kept in the holdout) and add pre-1999 supported / contradicted
    claims, same recipe as train and dev. Run once on the frozen v1 file; refuses to run on v2."""
    data = core.Data()
    train, dev, test = (core.read_jsonl(EVALS / f"{s}.jsonl") for s in ("train", "dev", "test"))
    if any(c["gold_evidence"] and c["gold_evidence"][0].get("type") == "page_row" for c in test if c["source_type"] == "stat"):
        print("test already v2; nothing to do")
        return
    test = [c for c in test if c["source_type"] != "script"]
    taken = {c["text"] for rows in (train, dev, test) for c in rows}
    ids = {c["claim_id"] for rows in (train, dev, test) for c in rows}
    old = sum(c["source_type"] == "not_found" and kind_of(c)[0] == "old_season" for c in test)
    have = sum(c["source_type"] == "stat" and c["claim_season"] < FIRST_TABLE_SEASON for c in test)
    added = [c for c in old_table_claims(data, "test", max(2 * old - have, 0), taken) if c["claim_id"] not in ids]
    core.write_jsonl(EVALS / "test.jsonl", sorted({c["claim_id"]: c for c in test + added}.values(),
                                                 key=lambda c: c["claim_id"]))
    print(f"test v2: {old} pre-1999 not_found; added {Counter(c['label'] for c in added)}")
    print(json.dumps(leak_report(), indent=1))


def main(argv=None):
    step = (argv or sys.argv[1:] or ["apply"])[0]
    if step == "apply":
        apply()
    elif step == "test_v2":
        rebuild_test()
    else:
        print(json.dumps(leak_report(), indent=1))


if __name__ == "__main__":
    main()
