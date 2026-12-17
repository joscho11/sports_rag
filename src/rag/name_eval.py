"""Evaluation of the page-name matcher: how often a claim's player page is found, and found correctly.

    python -m src.rag.name_eval variants                  # writes data/evals/name_variants_dev.jsonl
    python -m src.rag.name_eval current-variants          # writes data/evals/name_variants_current_dev.jsonl
    python -m src.rag.name_eval detect [--corpus v1=<manifest> v2=<manifest>] [--name-gold <csv>]
    python -m src.rag.name_eval retrieval --retriever hybrid_page --matcher names

Detection reads the claim text and nothing else. Gold pages come only from the claim's sentence and
table-row evidence (or a supplied claim_id,page_ids file), and are used afterwards for scoring.
"""

import argparse
import hashlib
import json
import random
import re
import sys

from src.evals import core
from src.evals.core import EVALS, ROOT

ARTIFACTS = ROOT / "runs" / "05b_library_gap" / "artifacts"
PAGES = ROOT / "data" / "raw" / "wikipedia" / "pages"
VARIANTS_PATH = EVALS / "name_variants_dev.jsonl"
CURRENT_PATH = EVALS / "name_variants_current_dev.jsonl"
CURRENT_FIRST_ERA = "2015+"
CURRENT_N = 40
SEED = core.SEED
VARIANT_TYPES = ("last_name", "misspelling", "nickname_or_initial")
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
GOLD_FIELDS = ("label", "gold_evidence", "page_ids", "era", "fame_tier", "claim_season")
SETS = ("dev", "name_variants", "name_variants_current", "script_holdout")
DETECTION_COLUMNS = ["matcher", "corpus", "set", "group", "value", "n", "detected", "detection_rate",
                     "n_gold_known", "n_detected_gold_known", "gold_page_match", "gold_page_match_rate",
                     "wrong_page", "wrong_page_rate", "extra_pages", "extra_pages_per_detected"]
CLAIM_COLUMNS = ["matcher", "corpus", "set", "claim_id", "variant_type", "era_group", "detected", "gold_known",
                 "gold_match", "n_matched", "n_extra", "pages", "rules"]
NICKNAME_PATTERNS = (
    re.compile(r"^Nicknames?(?:\(s\))?:\s*[\"“]?([^\n,;\"”(]+)", re.M),
    re.compile(r"\bnicknamed\s+[\"“']?([A-Z][\w.'-]*(?: [A-Z][\w.'-]*)?)"),
    re.compile(r"\bknown (?:professionally |colloquially )?as\s+[\"“]([^\"”]{2,30})[\"”]"),
)


# --- Variants ---------------------------------------------------------------

def _page_map(pages):
    return pages if isinstance(pages, dict) else {int(p["page_id"]): p for p in pages}


def name_words(title):
    """(first name, last name, full name without a note) or None when the title is not a two-word-plus name."""
    full = core.display_name(title)
    words = full.split()
    core_words = [w for w in words if w.lower().strip(".,") not in SUFFIXES]
    if len(core_words) < 2:
        return None
    return core_words[0], core_words[-1].strip(","), full


def _replace_name(text, full, surface):
    pattern = re.compile(rf"(?<!\w){re.escape(full)}(?!\w)")
    return pattern.sub(lambda _: surface, text), bool(pattern.search(text))


def edit_distance(a, b):
    """Levenshtein distance."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (ca != cb)))
        previous = row
    return previous[-1]


def misspell(word, rng):
    """One substitute, delete or double of a letter after the first, always different from word."""
    spots = list(range(1, len(word)))
    for position in rng.sample(spots, len(spots)):
        if not word[position].isalpha():
            continue
        kind = rng.choice(("substitute", "delete", "double"))
        if kind == "delete":
            return word[:position] + word[position + 1:]
        if kind == "double":
            return word[:position] + word[position] + word[position:]
        pool = [c for c in "abcdefghijklmnopqrstuvwxyz" if c != word[position].lower()]
        letter = rng.choice(pool)
        return word[:position] + (letter.upper() if word[position].isupper() else letter) + word[position + 1:]
    return None


def page_nickname(page):
    """A nickname the page's infobox or opening text gives, or None."""
    head = page["text"][:2500]
    for pattern in NICKNAME_PATTERNS:
        found = pattern.search(head)
        if found:
            nick = found[1].strip(" .\"'“”")
            if len(nick) >= 3 and nick.lower() not in core.display_name(page["title"]).lower().split():
                return nick
    return None


def _surface(kind, page, first, last, full, rng):
    if kind == "last_name":
        return last
    if kind == "misspelling":
        targets = [w for w in (last, first) if w.isalpha() and len(w) >= 4]
        if not targets:
            return None
        word = rng.choice(targets)
        changed = misspell(word, rng)
        if changed is None or changed == word:
            return None
        return full.replace(word, changed, 1) if word in full else None
    nick = page_nickname(page)
    if nick:
        return f"{nick} {last}" if nick[0].lower() == first[0].lower() and " " not in nick else nick
    return f"{first[0]}. {last}"


def build_variants(claim, page, seed):
    """The three variant rows for one claim, or None if any of them cannot be built."""
    parsed = name_words(page["title"])
    if not parsed:
        return None
    first, last, full = parsed
    rng = random.Random(f"{seed}:{claim['claim_id']}")
    rows = []
    for kind in VARIANT_TYPES:
        surface = _surface(kind, page, first, last, full, rng)
        if not surface or surface == full:
            return None
        text, found = _replace_name(claim["text"], full, surface)
        if not found or text == claim["text"]:
            return None
        rows.append({"claim_id": claim["claim_id"], "variant_id": f"{claim['claim_id']}_{kind}",
                     "variant_type": kind, "text": text, "original_text": claim["text"],
                     "source_type": claim["source_type"], **{k: claim[k] for k in GOLD_FIELDS},
                     "name_surface": surface})
    return rows


def gold_pages(claim):
    """Pages named by a claim's sentence or table-row evidence, in order."""
    return list(dict.fromkeys(ref["page_id"] for ref in claim["gold_evidence"]
                              if ref["type"] in ("sentence", "page_row")))


def make_variants(dev_claims, pages, seed=SEED, n=60):
    """Name variants of up to n dev claims: last name only, a one-letter misspelling, a nickname or initial.

    Deterministic: the same claims, pages and seed give the same rows. No model is involved.
    """
    by_id = _page_map(pages)
    candidates = []
    for claim in sorted(dev_claims, key=lambda c: c["claim_id"]):
        for page_id in gold_pages(claim):
            page = by_id.get(page_id)
            parsed = name_words(page["title"]) if page and page.get("article_type") == "player" else None
            if parsed and re.search(rf"(?<!\w){re.escape(parsed[2])}(?!\w)", claim["text"]):
                candidates.append((claim, page))
                break
    random.Random(seed).shuffle(candidates)
    out = []
    for claim, page in candidates:
        rows = build_variants(claim, page, seed)
        if rows:
            out += rows
        if len(out) >= n * len(VARIANT_TYPES):
            break
    return sorted(out, key=lambda r: (r["claim_id"], r["variant_type"]))


def make_current_variants(claims, pages, seed=SEED, n=CURRENT_N):
    """Last-name-only variants of up to n claims whose gold player page is a 2015+ player.

    Gold pages choose which claims to rewrite and are never an input to the matcher. Deterministic for the
    same claims, pages and seed; no model is involved.
    """
    by_id = _page_map(pages)
    candidates = []
    for claim in sorted(claims, key=lambda c: c["claim_id"]):
        for page_id in gold_pages(claim):
            page = by_id.get(page_id)
            if not page or page.get("article_type") != "player" or page.get("era") != CURRENT_FIRST_ERA:
                continue
            parsed = name_words(page["title"])
            if parsed and re.search(rf"(?<!\w){re.escape(parsed[2])}(?!\w)", claim["text"]):
                candidates.append((claim, parsed))
                break
    random.Random(f"{seed}:current").shuffle(candidates)
    out = []
    for claim, (first, last, full) in candidates:
        text, found = _replace_name(claim["text"], full, last)
        if found and text != claim["text"]:
            out.append({"claim_id": claim["claim_id"], "variant_id": f"{claim['claim_id']}_last_name",
                        "variant_type": "last_name", "text": text, "original_text": claim["text"],
                        "source_type": claim["source_type"], **{k: claim[k] for k in GOLD_FIELDS},
                        "name_surface": last})
        if len(out) >= n:
            break
    return sorted(out, key=lambda r: r["claim_id"])


def variants_bytes(rows):
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def load_gold_pages(claims):
    ids = {p for c in claims for p in gold_pages(c)}
    return {i: json.loads((PAGES / f"{i}.json").read_text(encoding="utf-8")) for i in sorted(ids)
            if (PAGES / f"{i}.json").exists()}


def write_variants(dev_path=None, out=None, seed=SEED, n=60):
    """Build and write the variants file. Returns (path, sha256 of its bytes)."""
    claims = core.read_jsonl(dev_path or EVALS / "dev.jsonl")
    data = variants_bytes(make_variants(claims, load_gold_pages(claims), seed, n))
    path = out or VARIANTS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def write_current_variants(dev_path=None, out=None, seed=SEED, n=CURRENT_N):
    """Build and write the current-player variants file. Returns (path, sha256 of its bytes)."""
    claims = core.read_jsonl(dev_path or EVALS / "dev.jsonl")
    data = variants_bytes(make_current_variants(claims, load_gold_pages(claims), seed, n))
    path = out or CURRENT_PATH
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


# --- Detection --------------------------------------------------------------

def _rule_names(explained):
    """Rule names from whatever explain() returned: a dict, or a list of strings or dicts."""
    if not explained:
        return []
    items = explained.values() if isinstance(explained, dict) else explained
    names = []
    for item in items:
        found = item if isinstance(item, str) else (item.get("rule") or item.get("match_rule")) \
            if isinstance(item, dict) else getattr(item, "rule", None)
        if found:
            names.append(str(found))
    return sorted(set(names))


def detect(matcher, claims):
    """[{claim_id, pages, rules}]. The matcher is given the claim text only."""
    explain = getattr(matcher, "explain", None)
    out = []
    for claim in claims:
        text = claim["text"]
        if not isinstance(text, str):
            raise TypeError(f"detection takes the claim text only, got {type(text).__name__}")
        out.append({"claim_id": claim["claim_id"], "pages": [int(p) for p in matcher.match(text)],
                    "rules": _rule_names(explain(text)) if explain else []})
    return out


def read_name_gold(path):
    """{claim_id: set of page ids} from a claim_id,page_ids CSV with ids joined by ';'."""
    return {r["claim_id"]: {int(p) for p in r["page_ids"].split(";") if p} for r in core.read_csv(path)}


def claim_gold(claim, name_gold=None):
    """The gold page set, or None when the claim has none to check against."""
    pages = set(gold_pages(claim))
    if not pages and name_gold:
        pages = set(name_gold.get(claim["claim_id"], ()))
    return pages or None


def era_group(claim):
    return "2015+" if claim["era"] == "2015+" else "older"


def score_claims(detections, claims, name_gold=None):
    """One row per claim: was a page found, and was it a gold page."""
    rows = []
    for found, claim in zip(detections, claims, strict=True):
        gold, matched = claim_gold(claim, name_gold), set(found["pages"])
        rows.append({"claim_id": claim["claim_id"], "variant_type": claim.get("variant_type", ""),
                     "era_group": era_group(claim), "detected": bool(matched), "gold_known": gold is not None,
                     "gold_match": bool(gold and matched & gold) if matched else False,
                     "n_matched": len(matched), "n_extra": len(matched - gold) if gold else 0,
                     "pages": ";".join(map(str, found["pages"])), "rules": ";".join(found["rules"])})
    return rows


def _rate(part, whole):
    return round(part / whole, 4) if whole else ""


def _line(group, value, rows):
    detected = [r for r in rows if r["detected"]]
    scored = [r for r in detected if r["gold_known"]]
    match = sum(r["gold_match"] for r in scored)
    extra = sum(r["n_extra"] for r in scored)
    return [group, value, len(rows), len(detected), _rate(len(detected), len(rows)),
            sum(r["gold_known"] for r in rows), len(scored), match, _rate(match, len(scored)),
            len(scored) - match, _rate(len(scored) - match, len(scored)), extra, _rate(extra, len(scored))]


def aggregate(rows):
    """Metric lines (group, value, n, detected, ...) overall, by variant type and by era group."""
    out = [_line("overall", "all", rows)]
    for group, key in (("variant_type", "variant_type"), ("era_group", "era_group")):
        for value in sorted({r[key] for r in rows} - {""}):
            out.append(_line(group, value, [r for r in rows if r[key] == value]))
    return out


def fill_table(matcher_builders, corpora, claim_sets, name_gold=None):
    """The matcher x corpus grid: one block of metric lines per cell and claim set.

    matcher_builders is {name: callable(pages) -> matcher}, corpora is {name: pages} and claim_sets is
    {set name: claims}. Returns (metric rows for DETECTION_COLUMNS, per-claim rows for CLAIM_COLUMNS).
    """
    metric_rows, claim_rows = [], []
    for matcher_name, build in matcher_builders.items():
        for corpus_name, pages in corpora.items():
            matcher = build(pages)
            for set_name, claims in claim_sets.items():
                scored = score_claims(detect(matcher, claims), claims, name_gold)
                prefix = [matcher_name, corpus_name, set_name]
                metric_rows += [[*prefix, *line] for line in aggregate(scored)]
                claim_rows += [[*prefix, *(r[c] for c in CLAIM_COLUMNS[3:])] for r in scored]
    return metric_rows, claim_rows


# --- Retrieval on the variants ----------------------------------------------

RANK_COLUMNS = ["variant_id", "variant_type", "eligible", "rank_of_first_hit", "matched_page_ids",
                "boosted_page_ids", "top5_chunk_ids"]


def variant_retrieval(retriever, arm, variants, lookup, sidecar, pages, k=None, **options):
    """(metric lines, per-claim rows) of one arm on the variant claims.

    Metric lines are recall@1/5/20 and MRR by variant type and overall. Per-claim rows hold the rank of the first
    gold chunk, so a table can be rebuilt without searching again. lookup is chunk.chunk_lookup(pages). Scoring is
    run.retrieval_rows, so the numbers match the dev runs.
    """
    from src.rag import metrics, pipeline, run

    scored = [{**v, "claim_id": v["variant_id"]} for v in variants]
    records = retriever.run(arm, [v["text"] for v in scored], **options)
    retrieved = [[lookup[cid] for cid in r["ranked"][:k or pipeline.RETRIEVE_K]] for r in records]
    rows, _ = run.retrieval_rows(scored, retrieved, sidecar, pages)
    out = []
    for group, key in (("overall", lambda v: "all"), ("variant_type", lambda v: v["variant_type"])):
        for value in sorted({key(v) for v in scored}):
            ranks = [r["rank"] for r, v in zip(rows, scored, strict=True) if r["eligible"] and key(v) == value]
            found = metrics.summary(ranks)
            out.append((group, value, found["n_eligible"], *(round(found[c], 4) for c in run.RETRIEVAL_METRIC_COLUMNS[3:])))
    per_claim = [[v["variant_id"], v["variant_type"], r["eligible"], r["rank_of_first_hit"],
                  ";".join(map(str, rec.get("matched_page_ids", []))),
                  ";".join(map(str, rec.get("boosted_page_ids", []))), r["top5_chunk_ids"]]
                 for v, r, rec in zip(scored, rows, records, strict=True)]
    return out, per_claim


# --- Command line -----------------------------------------------------------

def pages_from_manifest(path):
    """Wikipedia page records listed in a manifest file."""
    files = [f for f in json.loads(path.read_text(encoding="utf-8"))["files"] if f["id"].startswith("wikipedia:")]
    return sorted((json.loads((ROOT / f["path"]).read_text(encoding="utf-8")) for f in files),
                  key=lambda p: p["page_id"])


def _builders(names):
    def v1(pages):
        from src.rag import hybrid

        return hybrid.TitleMatcher(pages)

    def v2(pages):
        from src.rag import hybrid

        return hybrid.build_matcher("names", pages)

    return {name: {"v1": v1, "v2": v2}[name] for name in names}


def run_detect(args):
    corpora = {}
    for item in args.corpus:
        name, _, path = item.partition("=")
        corpora[name] = pages_from_manifest(ROOT / path) if path else None
    if any(p is None for p in corpora.values()):
        from src.rag import chunk

        current = chunk.load_pages()
        corpora = {k: current if v is None else v for k, v in corpora.items()}
    sets = {"dev": [c for c in core.read_jsonl(EVALS / "dev.jsonl") if c["label"] in core.LABELS],
            "name_variants": [{**v, "claim_id": v["variant_id"]} for v in core.read_jsonl(VARIANTS_PATH)],
            "name_variants_current": [{**v, "claim_id": v["variant_id"]} for v in core.read_jsonl(CURRENT_PATH)]
            if CURRENT_PATH.exists() else [],
            "script_holdout": [c for c in core.read_jsonl(EVALS / "script_holdout.jsonl")
                               if c["label"] in core.LABELS]}
    sets = {k: v for k, v in sets.items() if v}
    gold = read_name_gold(args.name_gold) if args.name_gold else None
    metric_rows, claim_rows = fill_table(_builders(args.matchers), corpora, sets, gold)
    core.write_csv(ARTIFACTS / "name_detection.csv", DETECTION_COLUMNS, metric_rows)
    core.write_csv(ARTIFACTS / "name_detection_claims.csv", CLAIM_COLUMNS, claim_rows)
    for row in metric_rows:
        if row[3] == "overall":
            print(" ".join(f"{c}={v}" for c, v in zip(DETECTION_COLUMNS, row)))


def run_retrieval(args):
    from src.rag import chunk, hybrid, run

    arm = args.retriever
    model = args.embed_model or run.PAGE_EMBED_MODEL
    retriever = hybrid.load_retriever(model, matcher=args.matcher)
    lookup = chunk.chunk_lookup(chunk.load_pages())
    sidecar = {r["sha256"]: r for r in core.read_jsonl(core.PRIVATE / "evidence_text.jsonl")}
    suffix = run.variant_suffix(args.matcher if run.uses_matcher(arm) else "v1", run.corpus_name())
    for stem, path in (("name_variant", VARIANTS_PATH), ("name_variant_current", CURRENT_PATH)):
        if not path.exists():
            continue
        variants = core.read_jsonl(path)
        rows, per_claim = variant_retrieval(retriever, arm, variants, lookup, sidecar, run.load_pages(
            [{**v, "claim_id": v["variant_id"]} for v in variants]))
        core.write_csv(ARTIFACTS / f"{stem}_retrieval_{arm}{suffix}.csv", ["group", "value", "n_eligible",
                       *run.RETRIEVAL_METRIC_COLUMNS[3:]], rows)
        core.write_csv(ARTIFACTS / f"{stem}_ranks_{arm}{suffix}.csv", RANK_COLUMNS, per_claim)
        print(stem, arm, suffix)
        for row in rows:
            print(row)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Name matcher evaluation.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("variants")
    commands.add_parser("current-variants")
    detect_parser = commands.add_parser("detect")
    detect_parser.add_argument("--corpus", nargs="+", default=["v1", "v2"], help="name or name=manifest path")
    detect_parser.add_argument("--matchers", nargs="+", choices=["v1", "v2"], default=["v1", "v2"])
    detect_parser.add_argument("--name-gold", type=lambda p: ROOT / p)
    retrieval = commands.add_parser("retrieval")
    retrieval.add_argument("--retriever", default="hybrid_page")
    retrieval.add_argument("--matcher", choices=["names", "v1"], default="names")
    retrieval.add_argument("--embed-model")
    args = parser.parse_args(argv)
    if args.command == "variants":
        path, digest = write_variants()
        print(f"{path}\nsha256 {digest}")
    elif args.command == "current-variants":
        path, digest = write_current_variants()
        print(f"{path}\nsha256 {digest}")
    elif args.command == "detect":
        run_detect(args)
    else:
        run_retrieval(args)


if __name__ == "__main__":
    sys.exit(main())
