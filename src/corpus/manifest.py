"""Write data/manifest.json: one line per corpus file, with hashes and a corpus version.

    python -m src.corpus.manifest [--data-dir PATH] [--out PATH]

The manifest holds ids, hashes and counts only: no titles, no article text, no absolute paths.
The same input files always give the same output.
"""

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
TABLES = ("schedules", "player_stats_reg", "player_stats_post")
COUNT_FIELDS = ("article_type", "era", "position", "fame_tier", "is_star")
SUFFIXES = {"jr", "sr", "ii", "iii"}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def corpus_version(files, extractor_version):
    """Hash of every (id, sha256) pair plus the extractor version. Pull times are not included."""
    payload = [sorted((f["id"], f["sha256"]) for f in files), extractor_version]
    return hashlib.sha256(json.dumps(payload).encode("utf-8")).hexdigest()


def normalize_title(title):
    words = re.sub(r"\([^)]*\)", " ", title.lower())
    words = re.sub(r"[^\w\s]", "", words).split()
    return " ".join(w for w in words if w not in SUFFIXES)


def excluded_page_ids():
    """Page ids that configs/corpus.yaml says to leave out."""
    config = yaml.safe_load((ROOT / "configs" / "corpus.yaml").read_text(encoding="utf-8"))
    return set(config.get("exclude_page_ids") or [])


def _relative(path):
    return Path(os.path.relpath(path, ROOT)).as_posix()


def read_markers(wiki_dir):
    """(v1 marker, v2 marker); each is {} when its file does not exist."""
    def read(name):
        path = wiki_dir / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return read("complete.json"), read("complete_v2.json")


def wiki_entries(wiki_dir, exclude=frozenset()):
    """Return (entries, titles by page id, dropped ids, shortfalls, extractor version, records)."""
    done, extra = read_markers(wiki_dir)
    pages = wiki_dir / "pages"
    v1_ids = set(done.get("page_ids") or [])
    ids = sorted(v1_ids | set(extra.get("page_ids") or [])) if v1_ids else [
        int(p.stem) for p in pages.glob("*.json")]
    ids = [page_id for page_id in ids if page_id not in exclude]
    if not ids:
        raise SystemExit("No Wikipedia pages found. Run the pull first.")

    entries, records, titles, dropped, seen, versions = [], [], {}, [], set(), set()
    for page_id in sorted(ids):  # the lowest id of a duplicated text is the one kept
        path = pages / f"{page_id}.json"
        data = path.read_bytes()
        page = json.loads(data)
        text_hash = hashlib.sha256(page["text"].encode("utf-8")).digest()
        if text_hash in seen:
            dropped.append(page_id)
            continue
        seen.add(text_hash)
        versions.add(page["extractor_version"])
        titles[page_id] = page["title"]
        records.append({field: page.get(field) for field in COUNT_FIELDS})
        entry = {"id": f"wikipedia:{page_id}", "sport": page["sport"], "source": page["source"],
                 "source_tier": page["source_tier"], "path": _relative(path),
                 "revision_id": page["revision_id"], "sha256": hashlib.sha256(data).hexdigest(),
                 "words": page["words"], "pulled_at": page["pulled_at"]}
        if page.get("fame_tier"):
            entry["fame_tier"] = page["fame_tier"]
        entries.append(entry)
    lost = sorted(v1_ids.intersection(dropped))
    if lost:
        raise SystemExit(f"Duplicate removal would drop v1 pages: {lost}")
    if len(versions) > 1:
        raise SystemExit(f"Pages come from different extractor versions: {sorted(versions)}")
    return entries, titles, dropped, done.get("shortfalls", {}), versions.pop(), records


def stat_entries(stats_dir):
    meta = json.loads((stats_dir / "meta.json").read_text(encoding="utf-8"))
    entries = []
    for name in TABLES:
        path = stats_dir / f"{name}.parquet"
        tags = pq.read_table(path, columns=["sport", "source_tier"])
        sport, tier = (tags[column].unique().to_pylist() for column in ("sport", "source_tier"))
        if len(sport) != 1 or len(tier) != 1:
            raise SystemExit(f"{name}: expected one sport and one source tier")
        entries.append({"id": f"nflverse:{name}", "sport": sport[0], "source": "nflverse",
                        "source_tier": tier[0], "path": _relative(path), "sha256": sha256_file(path),
                        "rows": tags.num_rows, "pulled_at": meta[name]["pulled_at"]})
    return entries


def write_near_duplicates(path, titles):
    groups = {}
    for page_id, title in titles.items():
        groups.setdefault(normalize_title(title), []).append((page_id, title))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["normalized_title", "page_id", "title"])
        for name in sorted(groups):
            if len(groups[name]) > 1:
                writer.writerows((name, page_id, title) for page_id, title in sorted(groups[name]))


def dump(manifest):
    """Indented header, then one compact line per file."""
    head = json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2, sort_keys=True)
    lines = ",\n".join("    " + json.dumps(f, separators=(",", ":")) for f in manifest["files"])
    return head[:-2] + ',\n  "files": [\n' + lines + "\n  ]\n}\n"


def build(wiki_dir, stats_dir, out_dir):
    entries, titles, dropped, shortfalls, extractor, records = wiki_entries(wiki_dir, excluded_page_ids())
    stats = stat_entries(stats_dir)
    files = entries + stats
    totals = {"files": len(files), "words": sum(e["words"] for e in entries),
              "stat_rows": sum(e["rows"] for e in stats)}
    for field in COUNT_FIELDS:  # "none" means the field does not apply to that page
        totals[field] = dict(Counter("none" if r[field] is None else str(r[field]).lower()
                                     for r in records))
    v2 = read_markers(wiki_dir)[1]
    parent = out_dir / "manifest_v1.json"
    manifest = {"corpus_version": corpus_version(files, extractor), "extractor_version": extractor,
                "corpus_name": "v2" if v2 else "v1", "as_of": v2.get("as_of"),
                "parent_corpus_version": (json.loads(parent.read_text(encoding="utf-8"))["corpus_version"]
                                          if parent.exists() else None),
                "totals": totals, "dropped_duplicates": dropped, "shortfalls": shortfalls,
                "files": files}

    out_dir.mkdir(parents=True, exist_ok=True)
    write_near_duplicates(out_dir / "near_duplicate_titles.csv", titles)
    temp = out_dir / "manifest.json.tmp"
    temp.write_text(dump(manifest), encoding="utf-8", newline="\n")
    os.replace(temp, out_dir / "manifest.json")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write the corpus manifest.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw" / "wikipedia")
    parser.add_argument("--nflverse-dir", type=Path, default=ROOT / "data" / "raw" / "nflverse")
    parser.add_argument("--out", type=Path, default=ROOT / "data", help="output folder")
    args = parser.parse_args(argv)

    manifest = build(args.data_dir, args.nflverse_dir, args.out)
    totals = manifest["totals"]
    print(f"{totals['files']} files, {totals['words']} words, {totals['stat_rows']} stat rows, "
          f"{len(manifest['dropped_duplicates'])} duplicates dropped")
    print(f"corpus_version: {manifest['corpus_version']}")


if __name__ == "__main__":
    main()
