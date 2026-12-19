"""Rank the most-viewed NFL player articles on en.wikipedia and save them with their view counts.

    python -m src.corpus.top_viewed [--data-dir PATH] [--count N]

Source: the monthly top-1000 pageview lists. A player outside a month's top 1000 adds 0 for that month,
so the sum is a lower bound that still orders well-known players. The corpus keeps these pages whatever
the star cap decided (wikipedia_v2.add_top_viewed).
"""

import argparse
import csv
import re
from pathlib import Path

from src.corpus import wikipedia, wikipedia_v2

TOP_URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/en.wikipedia/all-access"
CSV_COLUMNS = ["rank", "title", "page_id", "views", "months_in_top1000"]
NON_ARTICLE = re.compile(r"^(Main_Page|Special:|[A-Z][a-z_]+:)")
BIRTHS = re.compile(r"^\d{4} births$")


def month_range(first, last):
    """["2025-12", ...] from first to last inclusive."""
    year, month = map(int, first.split("-"))
    out = []
    while f"{year}-{month:02d}" <= last:
        out.append(f"{year}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def monthly_totals(client, months):
    """{title: [total views, months listed]} over the monthly top-1000 lists."""
    totals = {}
    for month in months:
        year, number = month.split("-")
        result = client.get(f"{TOP_URL}/{year}/{number}/all-days")
        if result["status"] != 200:
            raise RuntimeError(f"no top list for {month}")
        for item in result["data"]["items"][0]["articles"]:
            if NON_ARTICLE.match(item["article"]):
                continue
            row = totals.setdefault(item["article"].replace("_", " "), [0, 0])
            row[0] += item["views"]
            row[1] += 1
    return totals


def is_nfl_player(page, resolver):
    """Passes the corpus football test and sits in a franchise "<team> players" or an NFL category.

    The corpus test alone also admits college players, coaches and entertainers with an "American football"
    category, who are not NFL players.
    """
    cats = page["categories"]
    return (not page["disambiguation"] and resolver.football_page(page)
            and any(BIRTHS.match(c) for c in cats)
            and any(c in resolver.categories or c.startswith("National Football League ") for c in cats))


def rank_players(client, config, config_v2, months):
    """[(title, page_id, views, months)] for NFL players, most viewed first."""
    totals = monthly_totals(client, months)
    corpus = wikipedia.Corpus(config, wikipedia.ROOT / "data" / "raw" / "wikipedia", False)
    resolver = wikipedia_v2.Resolver(client, config_v2, corpus.categories, corpus.names)
    resolver.lookup(list(totals))
    rows = []
    for title, (views, listed) in totals.items():
        page = resolver.pages.get(title)
        if page and is_nfl_player(page, resolver):
            rows.append((page["title"], page["page_id"], views, listed))
    return sorted(rows, key=lambda r: (-r[2], r[0]))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        writer.writerows((rank, *row) for rank, row in enumerate(rows, 1))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rank the most-viewed NFL player articles.")
    parser.add_argument("--data-dir", type=Path, default=wikipedia.ROOT / "data" / "raw" / "wikipedia")
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args(argv)
    config, config_v2 = wikipedia.load_config(), wikipedia_v2.load_config_v2()
    settings = config_v2["top_viewed"]
    client = wikipedia.Client(args.data_dir, config["min_interval_s"])
    rows = rank_players(client, config, config_v2, month_range(*settings["months"]))
    print(f"{len(rows)} NFL players in the monthly top-1000 lists", flush=True)
    write_csv(wikipedia.ROOT / settings["file"], rows[:args.count])
    print(f"wrote the top {min(args.count, len(rows))} to {settings['file']}", flush=True)


if __name__ == "__main__":
    main()
