"""Command line for the judge.

    python -m src.judge build [--version v1|v2]
    python -m src.judge run --provider gemini --model ID --set calibration|selfpref|holdout|calibration_v2|selfpref_v2 [--limit N]
    python -m src.judge stat --set dev|script_holdout|script_holdout_v2 [--limit N]
    python -m src.judge report --provider gemini --model ID --set calibration|selfpref|holdout|calibration_v2|selfpref_v2

run with --limit 0 only prints how many prompts there are and how many are already saved. Answers are cached,
so a run that stops on the daily quota resumes by running the same command again.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from src import llm
from src.judge import calibration, judge, statjudge, stats

OUT = calibration.ROOT / "runs" / "06_judge"
SET_FILES = {"calibration": calibration.CALIBRATION, "selfpref": calibration.SELFPREF, "holdout": calibration.HOLDOUT,
             "calibration_v2": calibration.CALIBRATION_V2, "selfpref_v2": calibration.SELFPREF_V2}


def slug(text):
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")


def run_path(args, suffix=".jsonl"):
    model = args.model or llm.load_models()[args.provider]
    prompt = Path(args.prompt).stem
    return OUT / f"{args.set}-{args.provider}-{slug(model)}-{prompt}{suffix}"


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))


def load_set(name):
    path = SET_FILES[name]
    if not path.exists():
        raise SystemExit(f"{path.name} is missing: run `python -m src.judge build` first.")
    return calibration.read_items(path)


def build(args):
    if args.version == "v2":
        found = calibration.build_v2(args.seed or calibration.SEED_V2)
        print(json.dumps(found, indent=2, sort_keys=True))
        print("sha256", calibration.sha256_of_file(calibration.CALIBRATION_V2))
        return
    found = calibration.build(args.seed or calibration.SEED)
    print(json.dumps(found, indent=2, sort_keys=True))
    print("sha256", calibration.sha256_of_file(calibration.CALIBRATION))


def run(args):
    items = load_set(args.set)
    if args.limit is not None and args.limit > 0:
        items = items[:args.limit]
    model = args.model or llm.load_models()[args.provider]
    prompt_file = Path(args.prompt)
    prompt_file = prompt_file if prompt_file.is_absolute() else calibration.ROOT / prompt_file
    context = judge.load_context(items)
    plan = judge.judge_items(items, args.provider, model, prompt_file, cache_only=True, context=context)
    fresh = len(items) - plan["cached"]
    print(f"set {args.set}: {len(items)} prompts, {plan['cached']} already saved, {fresh} would be fresh "
          f"{args.provider} calls")
    if args.limit == 0:
        return
    if fresh and args.provider == "gemini":
        print(f"WARNING: {fresh} fresh Gemini calls are about to run (daily quota applies)")
    by_id = {i["item_id"]: i for i in items}
    done = []
    quota = None
    try:
        found = judge.judge_items(items, args.provider, model, prompt_file, context=context, on_result=done.append)
    except llm.DailyQuotaError as error:
        quota, found = error, {"fresh_calls": 0, "fresh_tokens": 0}
    rows = [{"item_id": r["item_id"], "kind": by_id[r["item_id"]]["kind"], "truth": by_id[r["item_id"]]["truth"],
             "answer_provider": by_id[r["item_id"]]["provider"], "claim_id": by_id[r["item_id"]]["claim_id"],
             "verdict": by_id[r["item_id"]]["verdict"], "label": by_id[r["item_id"]].get("label"),
             "judgment": r["judgment"]} for r in done]
    write_lines(run_path(args), rows)
    write_lines(run_path(args, ".reasons.jsonl"),
                [{"item_id": r["item_id"], "judge_reason": r["judge_reason"]} for r in done])
    unread = sum(r["judgment"] is None for r in done)
    print(f"wrote {len(rows)} of {len(items)} judgments to {run_path(args)}; unreadable {unread}")
    if quota:
        print(f"{quota} Finished judgments are saved: run the same command again to resume.")
        sys.exit(2)
    print(f"fresh calls {found['fresh_calls']}  fresh tokens {found['fresh_tokens']}")


def report(args):
    rows = [json.loads(line) for line in run_path(args).read_text(encoding="utf-8").splitlines() if line]
    if args.set.startswith("calibration"):
        found = stats.summary([r["truth"] for r in rows], [r["judgment"] for r in rows])
        print(json.dumps(found, indent=2, sort_keys=True))
        for line in stats.by_source(rows):
            print(json.dumps(line, sort_keys=True))
    elif args.set.startswith("selfpref"):
        for line in stats.self_preference(rows):
            print(json.dumps(line, sort_keys=True))
    else:
        for line in stats.holdout_disagreements(rows):
            print(json.dumps(line, sort_keys=True))


def stat(args):
    statjudge.run(args.set, args.limit)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.judge")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--seed", type=int)
    b.add_argument("--version", choices=("v1", "v2"), default="v1")
    s = sub.add_parser("stat")
    s.add_argument("--set", required=True, choices=statjudge.SETS)
    s.add_argument("--limit", type=int)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--provider", required=True, choices=sorted(llm.PROVIDERS))
        p.add_argument("--model")
        p.add_argument("--prompt", default="configs/prompts/judge_v1.txt")
        p.add_argument("--set", required=True, choices=sorted(SET_FILES))
        if name == "run":
            p.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    {"build": build, "run": run, "report": report, "stat": stat}[args.command](args)


if __name__ == "__main__":
    main()
