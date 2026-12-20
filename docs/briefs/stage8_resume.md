# Stage 8 resume note (paused 2026-12-19)

Scope: Part 1 of `stage8_coverage_round2.md` only. Holdout v3 is deferred (0 scripts changed after
2026-12-19) and so is the fine-tune lab (Joseph chose Part 1 only).

## Done
- Data layer (`player_week_rate`, `connection`, team EPA without two-point tries, kneels, spikes), D131 and D132.
- Tool, aliases, `router_v3`, tool version in the run hash, Stage 7b rescore pinned to 7b runs.
- Tests with `--ignore=tests/test_evals.py`: 503 passed, 1 skipped, 2 expected `test_gate` config-hash failures.
- Router-only dev replay: stat claims with a matching row 107 to 118 (Gemini), 107 to 120 (llama). Dev-tuned.

## For D21
- Player EPA and success come from `player_week_rate` (2015+). QB "per attempt" means per dropback,
  including sacks and scrambles.
- Rates exclude two-point tries, kneels, spikes, null EPA. Lateral players get no carry, target or EPA.
- QB bare "touchdowns" also returns passing TDs. Game rows cap at 5. Connection excludes spikes and two-point tries.
- Player "EPA per play" and team EPA per rush stay unknown.
- Published checks, 10 new-stat values: 9 match. Chase 2024 W10 EPA/target is 1.02 (success 64.7%) here,
  1.05 (70%, 20 plays) on rbsdm.com; likely penalty plays, not confirmed. rbsdm is public nflverse-based,
  not official. Matches: NFL.com 2023 and 2022 standings (DET 12-5, MIN 13-4), ESPN 2024 game logs
  (Chase W10, Allen W14, Chase vs BAL, Barkley vs DAL, Burrow to Chase), ESPN 2021 (Stafford to Kupp
  190 targets; the page's 191 includes another passer), rbsdm.com (Henry 2024 W10).
- D19 and D20 published values unchanged.

## Left
1. Dev runs (stopped mid-Gemini; cached replies are kept):
   `python -m src.harness run --config configs/harness/hybrid_page_stat.yaml --split dev --provider gemini|ollama --allow-fresh`
2. `scripts/stage8_readback.py`: fixed and broken against `dev-e1c0caa81746` and `dev-c3f58ee050b6`,
   router declines, no-row claims identical, not_found with no row and no gold chunk.
3. Freeze commit, rescore v2.1 ("seen"), gate re-baseline "Stage 8 coverage", `-m regression`.
4. `notebooks/08_coverage_round2.ipynb` (Part 1 cells), D21, ROADMAP row. Hand-check one EPA per carry
   and one connection against play-by-play; review the diff.
