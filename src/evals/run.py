"""Command line for the claim set and the closed-book baseline.

    python -m src.evals.run <link|splits|pilot|build|slice|agree|freeze|baseline>

Run in that order. Model answers are cached, so an interrupted build or baseline resumes.
"""

import argparse
import hashlib
import math
import random
import re
from collections import Counter

from src import llm, runs
from src.evals import core, other, stat, text
from src.evals.core import EVALS, LABELS, PRIVATE, ROOT, SEED, SPLITS

QUOTAS = {"stat": 600, "text": 600, "not_found": 200, "script": 100}
GAME_CLAIMS = 60  # part of the stat quota
NEEDS_JOSEPH = {"train": 30, "dev": 10}  # most script claims left for him to label
AGREEMENT = {"text": 45, "not_found": 25, "stat": 20, "script": 10}  # 100 rows, text and not_found extra
PROMPT = ROOT / "configs" / "prompts" / "closed_book_v1.txt"
ARTIFACTS = ROOT / "runs" / "03_evals" / "artifacts"
PARSER_VERSION = "1"
LABEL_FILE = EVALS / "joseph_label_v2.csv"  # holds evidence text: gitignored
EARLIER_LABELS = EVALS / "joseph_label.csv"  # only ever read, to carry labels over


def split_claims(split):
    return core.read_jsonl(EVALS / f"{split}.jsonl")


def evidence_text(data_rows, claim, stats):
    """Readable evidence for one claim: sentences from the sidecar and table cells."""
    out = []
    for ref in claim["gold_evidence"]:
        if ref["type"] == "sentence":
            row = data_rows.get(ref["sha256"])
            out.append(f"[{ref['section']}] {row['text']}" if row else f"[sentence {ref['sha256'][:8]} missing]")
        elif ref["type"] == "page_row":  # a season row of the player's own Wikipedia stat table (pre-1999)
            out.append(f"page {ref['page_id']}: {ref['season']} {ref['column']} row, sha {ref['sha256'][:8]}")
        elif ref["table"] == "schedules":
            out.append(f"schedules: {ref['game_id']} (week_away_home) {ref['column']} = {ref['value']}")
        else:
            mine = stats[(stats["player_id"] == ref["player_id"]) & (stats["season"] == ref["season"])]
            name, value = mine["player_display_name"].iloc[0], mine[ref["column"]].iloc[0]
            out.append(f"{ref['table']}: {name} {ref['season']} {ref['column']} = {stat.show(value)}")
    return out


# --- Building ---------------------------------------------------------------

def pilot(data):
    """About 50 claims from the train split only, for reading by eye. Nothing tracked is written."""
    split = "train"
    claims = stat.build(data, split, 18)
    queue = text.candidates(data, split)[:32]
    made, rejects = text.process(data, split, queue)
    claims += made + other.not_found(data, split, 12)

    rows = [{**c, "evidence_text": evidence_text(data.evidence, c, data.stats), "note": data.notes.get(c["claim_id"])}
            for c in claims]
    core.write_jsonl(PRIVATE / "pilot.jsonl", rows)
    core.write_jsonl(PRIVATE / "pilot_rejects.jsonl", rejects)

    print("pilot claims:", dict(Counter((c["source_type"], c["label"]) for c in claims)))
    print("mutations:", dict(Counter(c["mutation_type"] for c in claims)))
    tried = Counter(item["want"] for item in queue)
    for label, count in tried.items():
        lost = [r for r in rejects if r["want"] == label]
        print(f"text {label}: {len(lost)} of {count} rejected ({len(lost) / count:.0%})",
              dict(Counter(r["reason"] for r in lost)))
    estimate(queue, rejects, data.calls)


def estimate(queue, rejects, calls):
    """Gemini calls the full build would take at the pilot's pass rates."""
    tried = Counter(item["want"] for item in queue)
    passed = {label: 1 - sum(r["want"] == label for r in rejects) / tried[label] for label in tried}
    worst = min(passed.values())
    needed = QUOTAS["text"] / 2 * 1.1 / worst * 2 if worst else float("inf")
    per_candidate = calls / len(queue)
    print(f"pilot used {calls} Gemini calls for {len(queue)} candidates; full text build needs about "
          f"{needed:,.0f} candidates, about {math.ceil(needed * per_candidate):,} calls")


def joseph_labels():
    """{claim_id: label} from the file `agree` wrote. Only ever read."""
    path = EVALS / "joseph_labels_only.csv"
    return {r["claim_id"]: r["joseph_label"] for r in core.read_csv(path)} if path.exists() else {}


def build(data):
    """Write train, dev and test, plus the private sentence sidecar."""
    before = {split: split_claims(split) for split in SPLITS}  # claims that still pass are kept
    data.evidence.update({r["sha256"]: r for r in core.read_jsonl(PRIVATE / "evidence_text.jsonl")})
    known = {c["claim_id"] for claims in before.values() for c in claims}
    scripts = other.script(data)
    random.Random(SEED).shuffle(scripts)
    scripts.sort(key=lambda c: c["claim_id"] not in known)
    everything, room = {}, QUOTAS["script"]
    for split, share in SPLITS.items():
        games = stat.games(data, split, round(GAME_CLAIMS * share))
        claims = games + stat.build(data, split, round(QUOTAS["stat"] * share) - len(games))
        claims += text.build(data, split, round(QUOTAS["text"] * share),
                             [c for c in before[split] if c["source_type"] == "text"])
        old = [c for c in before[split] if c["source_type"] == "not_found"]
        open_ones = [c for c in old if other.still_open(data, c)]
        print(f"not_found {split}: {len(old) - len(open_ones)} of {len(old)} settled by the player's page")
        claims += other.not_found(data, split, round(QUOTAS["not_found"] * share), open_ones)
        mine = [c for c in scripts if c["split"] == split]
        auto = [c for c in mine if c["label"] != "needs_joseph"][:room]
        picked = auto + [c for c in mine if c["label"] == "needs_joseph"][:NEEDS_JOSEPH.get(split, 0)]
        room -= len(auto)
        claims += picked
        everything[split] = sorted({c["claim_id"]: c for c in claims}.values(), key=lambda c: c["claim_id"])
        ids = {c["claim_id"] for c in everything[split]}
        print(f"{split}: {sum(c['claim_id'] in ids for c in before[split])} of {len(before[split])} claim_ids kept")
        print(split, len(everything[split]), dict(Counter((c["source_type"], c["label"]) for c in everything[split])))
    labels = joseph_labels()
    applied = 0
    for claim in (c for claims in everything.values() for c in claims if c["claim_id"] in labels):
        claim["label"], claim["label_method"] = labels[claim["claim_id"]], "joseph"
        applied += 1
    print(f"Joseph's labels applied: {applied} of {len(labels)}")
    for split, claims in everything.items():
        core.write_jsonl(EVALS / f"{split}.jsonl", claims)
    used = {ref["sha256"] for claims in everything.values() for c in claims
            for ref in c["gold_evidence"] if ref["type"] == "sentence"}
    core.write_jsonl(PRIVATE / "evidence_text.jsonl", [data.evidence[digest] for digest in sorted(used)])
    wording_leak(everything["train"], everything["dev"])
    for label in ("supported", "contradicted"):
        reasons = [reason for want, reason in data.text_log if want == label]
        lost = Counter(r for r in reasons if r)
        print(f"text {label}: {sum(lost.values())} of {len(reasons)} rejected", dict(lost))
    print("needs_joseph:", sum(c["label"] == "needs_joseph" for claims in everything.values() for c in claims))
    print("not_found kinds:", dict(Counter(data.notes[c["claim_id"]]["kind"] for claims in everything.values()
                                           for c in claims if c["source_type"] == "not_found")))
    print("game claims:", sum("schedules" in str(c["gold_evidence"]) for claims in everything.values() for c in claims))


def tokens(claim_text):
    return ["<num>" if t[0].isdigit() else t for t in re.findall(r"[a-z]+|\d[\d,.]*", claim_text.lower())]


def naive_bayes(train, dev):
    """train and dev are [(text, class)]. Returns (accuracy on dev, majority-class accuracy)."""
    words, documents = {}, Counter(label for _, label in train)
    for claim_text, label in train:
        words.setdefault(label, Counter()).update(tokens(claim_text))
    vocabulary = len(set().union(*words.values()))

    def predict(claim_text):
        def score(label):
            total = sum(words[label].values()) + vocabulary
            return math.log(documents[label]) + sum(math.log((words[label][t] + 1) / total) for t in tokens(claim_text))
        return max(sorted(documents), key=score)

    common = documents.most_common(1)[0][0]
    return (sum(predict(t) == label for t, label in dev) / len(dev),
            sum(common == label for _, label in dev) / len(dev))


def wording_leak(train, dev):
    """Can the label be guessed from the claim's words alone?"""
    train, dev = ([c for c in rows if c["label"] in LABELS] for rows in (train, dev))
    for title, classes in (("all labels", lambda c: c["label"]),
                           ("not_found vs rest", lambda c: c["label"] == "not_found")):
        accuracy, majority = naive_bayes([(c["text"], classes(c)) for c in train],
                                         [(c["text"], classes(c)) for c in dev])
        print(f"wording leak, {title}: words alone {accuracy:.3f}, majority class {majority:.3f}")


# --- Joseph's labels --------------------------------------------------------

def saved_labels():
    """{claim_id: joseph_label} from both label files."""
    return {r["claim_id"]: r["joseph_label"] for path in (EARLIER_LABELS, LABEL_FILE) if path.exists()
            for r in core.read_csv(path) if r["joseph_label"].strip()}


def make_slice(data):
    """The file Joseph labels: 100 agreement rows from train and dev, plus every needs_joseph claim."""
    labels_so_far = saved_labels()
    claims = split_claims("train") + split_claims("dev")
    rng = random.Random(f"{SEED}-slice")
    cells = {}
    for claim in claims:
        if claim["label"] in LABELS:
            cells.setdefault(claim["source_type"], {}).setdefault(claim["label"], []).append(claim)
    queues = {}
    for source, labels in cells.items():
        for rows in labels.values():
            rng.shuffle(rows)
            rows.sort(key=lambda c: c["claim_id"] not in labels_so_far)  # keep rows already labelled
        queues[source] = core.interleave(labels)
    chosen = [c for source, rows in queues.items() for c in rows[:AGREEMENT[source]]]
    spare = core.interleave({source: rows[AGREEMENT[source]:] for source, rows in queues.items()})
    chosen += spare[:max(0, sum(AGREEMENT.values()) - len(chosen))]
    rng.shuffle(chosen)
    chosen = [(c, "agreement") for c in chosen]
    chosen += [(c, "needs_label") for c in claims if c["label"] == "needs_joseph"]

    sidecar = {r["sha256"]: r for r in core.read_jsonl(PRIVATE / "evidence_text.jsonl")}

    def shown(claim):
        """The evidence, or for claims with none, the page to look at."""
        return " || ".join(evidence_text(sidecar, claim, data.stats)
                           or [data.pages[i]["url"] for i in claim["page_ids"]])

    core.write_csv(LABEL_FILE, ["claim_id", "slice", "source_type", "claim", "evidence", "auto_label",
                                "joseph_label"],
                   [(c["claim_id"], part, c["source_type"], c["text"], shown(c), c["label"],
                     labels_so_far.get(c["claim_id"], "")) for c, part in chosen], encoding="utf-8-sig")
    print("labels carried over:", sum(c["claim_id"] in labels_so_far for c, _ in chosen))
    print(len(chosen), "rows:", dict(Counter((part, c["source_type"], c["label"]) for c, part in chosen)))


def agree():
    """How often Joseph and the automatic labels match, on the rows he filled in."""
    sources = {c["claim_id"]: c["source_type"] for split in SPLITS for c in split_claims(split)}
    rows = core.read_csv(LABEL_FILE)
    for row in rows:
        row["joseph_label"] = row["joseph_label"].strip().lower().replace(" ", "_")
    bad = [r["claim_id"] for r in rows if r["joseph_label"] and r["joseph_label"] not in LABELS]
    if bad:
        raise SystemExit(f"Labels must be one of {LABELS}. Fix: {bad}")
    done = [r for r in rows if r["joseph_label"]]
    scored = [r for r in done if r["slice"] == "agreement"]
    print(f"{len(done)} of {len(rows)} rows labelled")
    groups = [("overall", lambda r: "all"), ("source", lambda r: sources.get(r["claim_id"], "?")),
              ("label", lambda r: r["auto_label"])]
    for title, key in groups:
        for value in sorted({key(r) for r in scored}):
            mine = [r for r in scored if key(r) == value]
            same = sum(r["auto_label"] == r["joseph_label"] for r in mine)
            print(f"  {title}={value}: {same}/{len(mine)} ({same / len(mine):.0%})")
    core.write_csv(EVALS / "joseph_labels_only.csv", ["claim_id", "slice", "auto_label", "joseph_label"],
                   [(r["claim_id"], r["slice"], r["auto_label"], r["joseph_label"]) for r in done])


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    print(f"sha256 of data/evals/test.jsonl: {file_hash(EVALS / 'test.jsonl')}")


# --- Closed-book baseline ---------------------------------------------------

def parse_verdict(reply):
    """The label on the VERDICT line, or None if there is no readable one."""
    match = re.search(r"^\W*VERDICT\W*:\W*(supported|contradicted|not[ _]found)\b", reply, re.I | re.M)
    return match[1].lower().replace(" ", "_") if match else None


def f1(gold, predicted, label):
    pairs = list(zip(gold, predicted))
    hit = sum(g == label and p == label for g, p in pairs)
    wrong = sum((g == label) != (p == label) for g, p in pairs)
    return 2 * hit / (2 * hit + wrong) if hit else 0.0


def score(gold, predicted):
    """(accuracy, macro F1 over the labels present in gold). Macro F1 is the primary metric."""
    labels = sorted(set(gold))
    return (sum(g == p for g, p in zip(gold, predicted)) / len(gold),
            sum(f1(gold, predicted, label) for label in labels) / len(labels))


def recalls(gold, predicted):
    """{label: share of that label's claims answered correctly, or "" if gold has none}."""
    return {label: (sum(g == p == label for g, p in zip(gold, predicted)) / gold.count(label)
                    if label in gold else "") for label in LABELS}


def precisions(gold, predicted):
    """{label: share of the claims answered with that label that are right, or "" if it was never answered}."""
    return {label: (sum(g == p == label for g, p in zip(gold, predicted)) / predicted.count(label)
                    if label in predicted else "") for label in LABELS}


def metric_rows(provider, rows):
    """One line per group: accuracy, macro F1, then recall and precision for each label.

    For a label group, accuracy is that label's recall, while F1 and precision count the whole set.
    """
    gold, predicted = [r["gold"] for r in rows], [r["predicted"] for r in rows]

    def line(group, value, mine, macro=None, exact=None):
        g, p = [r["gold"] for r in mine], [r["predicted"] for r in mine]
        accuracy, own = score(g, p)
        found = recalls(g, p)
        exact = precisions(g, p) if exact is None else exact
        return (provider, group, value, len(mine), accuracy, own if macro is None else macro,
                *(found[label] for label in LABELS), *(exact[label] for label in LABELS))

    out = [line("overall", "all", rows)]
    groups = {"label": lambda r: r["gold"], "source_type": lambda r: r["source_type"],
              "stat_period": lambda r: (("stat before 1999" if (r["claim_season"] or 9999) < core.SEASONS[0]
                                         else "stat 1999 on") if r["source_type"] == "stat" else None),
              "fame_x_era": lambda r: f"{r['fame_tier']} / {r['era']}", "mutation_type": lambda r: r["mutation_type"]}
    for title, key in groups.items():
        for value in sorted({key(r) for r in rows} - {None}):
            mine = [r for r in rows if key(r) == value]
            # precision inside a single gold label would always be 1, so it is taken over every row
            exact = ({label: precisions(gold, predicted)[label] if label == value else "" for label in LABELS}
                     if title == "label" else None)
            out.append(line(title, value, mine, f1(gold, predicted, value) if title == "label"
                            else "" if title == "mutation_type" else None, exact))
    return out


def leaderboard_scores(overall):
    """The score columns of a leaderboard row, from the first line of metric_rows()."""
    scores = dict(zip(METRIC_COLUMNS, overall))
    names = ["accuracy", "macro_f1", *(f"{kind}_{label}" for kind in ("recall", "precision") for label in LABELS)]
    return {name: "" if scores[name] == "" else round(scores[name], 4) for name in names}


def ask_models(claims, split, split_file, tag):
    """Ask each model every claim with no documents, log leaderboard rows, return (predictions, metrics)."""
    prompt = PROMPT.read_text(encoding="utf-8")
    predictions, metrics = [], []
    for provider in ("ollama", "gemini"):
        rows, replies = [], []
        try:
            for claim in claims:
                reply = llm.complete_cached(prompt.replace("{claim}", claim["text"]), provider)
                verdict = parse_verdict(reply["text"])
                replies.append(reply)
                rows.append({**claim, "gold": claim["label"], "predicted": verdict or "unreadable"})
        except llm.DailyQuotaError as error:
            print(f"{provider}: {error} {len(claims) - len(rows)} of {len(claims)} claims remain. "
                  "No leaderboard row for a partial run.")
        predictions += [(provider, replies[i]["model"], r["claim_id"], r["gold"], r["predicted"], r["source_type"],
                         r["mutation_type"], r["fame_tier"], r["era"], r["claim_season"], replies[i]["text"])
                        for i, r in enumerate(rows)]
        if len(rows) < len(claims):
            continue
        found = metric_rows(provider, rows)
        metrics += found
        overall = found[0]
        unreadable = sum(r["predicted"] == "unreadable" for r in rows)
        print(f"{tag} {provider}: n={len(rows)} macro_f1={overall[5]:.3f} accuracy={overall[4]:.3f} "
              f"recall={dict(zip(LABELS, overall[6:9]))} precision={dict(zip(LABELS, overall[9:]))} "
              f"unreadable={unreadable}")
        config = llm.load_models()
        model = replies[0]["model"]
        runs.log_run({
            "stage": "03_closed_book", "arm": "closed_book", "provider": provider, "model": model,
            "split": split, "n": len(rows),
            "config_hash": runs.config_hash(
                stage="03_closed_book", provider=provider, model=model,
                params={"temperature": config["temperature"], "seed": config["seed"], "json_mode": False},
                prompt_hash=file_hash(PROMPT), split=split, split_file_hash=file_hash(split_file),
                parser_version=PARSER_VERSION),
            **leaderboard_scores(overall),
            "latency_s_mean": round(sum(r["latency_s"] for r in replies) / len(replies), 3),
            "tokens_total": sum((r["input_tokens"] or 0) + (r["output_tokens"] or 0) for r in replies),
        })
    return predictions, metrics


PREDICTION_COLUMNS = ["provider", "model", "claim_id", "gold", "predicted", "source_type", "mutation_type",
                      "fame_tier", "era", "claim_season", "reply"]
METRIC_COLUMNS = ["provider", "group", "value", "n", "accuracy", "macro_f1",
                  *(f"recall_{label}" for label in LABELS), *(f"precision_{label}" for label in LABELS)]


def baseline():
    """Closed-book answers for every dev claim, then for the labelled script holdout. Cached, so resumable."""
    claims = [c for c in split_claims("dev") if c["label"] in LABELS]
    if not claims:
        raise SystemExit("No dev claims. Run build first.")
    holdout = [c for c in core.read_jsonl(EVALS / "script_holdout.jsonl") if c["label"] in LABELS]
    predictions, metrics = ask_models(claims, "dev", EVALS / "dev.jsonl", "dev")
    core.write_csv(ARTIFACTS / "predictions.csv", PREDICTION_COLUMNS, predictions)
    core.write_csv(ARTIFACTS / "metrics.csv", METRIC_COLUMNS, metrics)
    predictions, metrics = ask_models(holdout, "script_holdout", EVALS / "script_holdout.jsonl", "script holdout")
    core.write_csv(ARTIFACTS / "predictions_script_holdout.csv", PREDICTION_COLUMNS, predictions)
    core.write_csv(ARTIFACTS / "metrics_script_holdout.csv", METRIC_COLUMNS, metrics)


def main(argv=None):
    data_steps = {"link": core.link, "splits": core.make_splits, "pilot": pilot, "build": build,
                  "slice": make_slice}
    other_steps = {"agree": agree, "freeze": freeze, "baseline": baseline}
    parser = argparse.ArgumentParser(description="Build and score the claim set.")
    parser.add_argument("step", choices=[*data_steps, *other_steps])
    step = parser.parse_args(argv).step
    try:
        if step in data_steps:
            data_steps[step](core.Data())
        else:
            other_steps[step]()
    except llm.DailyQuotaError as error:
        raise SystemExit(f"{error} Finished answers are cached: run the same step again to resume.")


if __name__ == "__main__":
    main()
