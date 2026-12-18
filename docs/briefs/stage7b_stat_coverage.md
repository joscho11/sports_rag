# Stage 7b brief: stat coverage and a clean script holdout

You are the build session for Stage 7b of `sports_rag`. The project lead (another Claude session) reviews your work and Joseph signs off. The roadmap is `docs/ROADMAP.md`; Stage 7 is recorded in D19 of `DECISIONS.md`.

## Why
- **The stat tool works, but only on stats it knows.** Gemini dev went from 0.808 to 0.932, and every clean script claim that got a stat row was right (15 of 15).
- **The real-world gap is coverage, not reasoning.** On the 56 script_holdout claims that did not shape Stage 7, Gemini went from only 45 to 46 right. 14 of those 56 failed with `unknown_stat`.
- **The old holdout is used up.** Stage 7 tuned on 6 of its 62 claims, so Stage 8 needs a fresh holdout with double-checked labels.
- **This stage:** widen stat coverage on principle (from the tables, not from failures), freeze a new double-checked script holdout, and score both.

## Ground rules
- Repo: `C:\Users\josep\Desktop\random_stuff\cowork_OS\sports_rag`. Read `docs/ROADMAP.md`, D19 in `DECISIONS.md`, `src/stats/` and `configs/stats/`.
- Always use `.venv/Scripts/python`. Never push. Commit locally once tests pass.
- Follow the AGENTS.md rules: comments say why only, no em or en dashes, cells under 8 minutes, long jobs in the background. Scratch goes in `%TEMP%\cowork_OS\sports_rag\`.
- Read `workspace/DATA_DEFECTS.md` before any join on nflverse data, and log new defects there.
- Skills: `cowork-debugging-playbook`, `cowork-failure-archaeology`, `cowork-change-control`. Use Sonnet subagents for logic and Haiku for routine scripting.
- **Never read or score `data/evals/test.jsonl`** (sha256 `ee0604ea1f402a532eb3dca7ed9805bafa35bd8a47f9411c2557b0f61e4b8f79`).
- **Holdout discipline:** before Part 1 is committed, do not open `runs/stat/script_holdout-*.jsonl`, the script_holdout `unknown_stat` requests, `data/evals/joseph_script_label_v2.csv` or any new holdout file. Part 1 is designed from the table columns and from dev only.
- Gemini paid tier is approved for the runs listed here.

## Part 1: stat coverage, from the tables (dev only)
1. **Column inventory.** For every column in `player_season` and `team_season`, plus `team_season_rank`, write the common ways a football writer says it (abbreviations, "per game", "a game", "on the season", plural and singular forms). Generate the phrasings from the column list, not from claims.
2. **Common stats not yet in the tables,** added from data already on disk (play-by-play 2015 on, player_stats 1999 on), each with a counting rule in DECISIONS:
   - Receiving: target share, air yards, aDOT, catch rate, yards per target, yards per route run only if the route data exists (otherwise `unknown_stat`), red-zone targets.
   - Rushing: rushing first downs, rushes of 10+ and 20+ yards, red-zone carries, rushing success rate.
   - Passing: completion percentage, yards per attempt, passer rating, sack rate, air yards per attempt, CPOE where nflverse provides it.
   - Scrimmage: scrimmage yards, touches, total touchdowns.
   - Team: yards per play, third-down rate, red-zone touchdown rate, turnovers and takeaways, sacks and sacks allowed, plays per game.
   - **Out of scope** (keep returning `unknown_stat`, so the verdict is not_found): PFF grades, all-time or franchise-history ranks before 1999, and anything the data on disk cannot compute.
3. **Per-game and rank forms.** Every counting stat answers "per game" and "rank" (qualified thresholds stated in DECISIONS).
4. **Checks:** 10 published values for the new stats, verified on primary pages with URLs in DECISIONS, and unit tests for each new stat and phrasing family.
5. **Dev rerun:** Gemini and llama on dev with the wider tool. Report macro F1, the stat-only subgroup with fixed/broken counts, `unknown_stat` counts before and after, and whether claims without a row stay identical.
6. **Two items the lead added after seeing the holdout v2 sheet** (disclose this in D20, because they are not blind):
   - **Player stats through a week or over a range of weeks** (`through_week`, `weeks`), as team stats already have. In-season scripts mostly say "through Week N".
   - **Tom Brady has no page in the corpus.** Find out why: title filter, redirect or crawl miss. Then check the 50 most-viewed NFL player titles for the same gap, fix the cause, and log it.
7. **Commit Part 1 before Part 2.** The commit hash goes in DECISIONS as the frozen tool for the holdout runs.

## Part 2: script holdout v2 (double-checked labels)
1. Labels are in `final_label` of `data/evals/joseph_script_label_v2.csv` (44 claims from scripts not used before). Two independent checks made them: a proposer and a blind second checker that never saw the proposals. The project lead settled every disagreement. If any `final_label` is blank, stop after Part 1 and say so.
2. Build `data/evals/script_holdout_v2.jsonl` with the existing claim schema: `label_method` "claude_double", `source_type` "script", gold evidence filled where a table row or page settles it. Record its sha256 in DECISIONS **before any model run on it**.
3. List in DECISIONS the claim ids where the two checks disagreed, with the lead's ruling (`blind_label`, `ruling_note`). `final_label` wins. The checks agreed on 37 of 44 claims.
4. **Labeling rule used, to record in D20:**
   - A standard stat over a stated window (season, week range, through Week N) is settled by the tables. "Per target" and "per carry" mean the regular season, nflverse definitions.
   - Custom aggregates are not_found even when they could be computed from play-by-play. That covers win-probability splits, garbage time, ranks that need a chosen cutoff or rolling pool, and live article properties.

## Part 3: runs and results
- Gemini and llama, the 5b arm and `hybrid_page_stat`, on `script_holdout_v2`. Report:
  - Macro F1, accuracy, per-label recall and precision, the stat subgroup, and `unknown_stat` count.
  - Every miss, one line each, by cause: coverage, routing, reasoning, label.
- Old `script_holdout` with the Part 1 tool, labeled "partly tuned" (6 claims), reporting the clean 56 separately.
- **Judge leftover from Stage 7:** resume `python -m src.judge stat --set dev` and `--set script_holdout` on the daily quota. Run it on `script_holdout_v2` too if quota allows. Report where it stopped if quota runs out.
- **Gate:** re-baseline deliberately only if dev answers changed, reason "Stage 7b coverage".
- **Do not change Part 1 after seeing holdout v2 results.** If a holdout miss shows a real bug, log it for Stage 8 instead of patching it here.

## Lab
- `notebooks/07b_stat_coverage.ipynb`, short (about 15 cells):
  - **Predict:** what share of script misses are coverage gaps?
  - How phrasings are generated from columns.
  - One new stat computed by hand from play-by-play rows, then by the tool.
  - Before/after `unknown_stat` chart.
  - Holdout v2 results with the clean-vs-tuned explanation.
  - **Check yourself:** why the holdout must be labeled and frozen before it is scored.
- Dark charts, readable at notebook size, outputs cleared when committed.

## Records
- Add D20 to DECISIONS with the coverage list, the counting rules, the frozen Part 1 hash, the holdout v2 sha256, results and caveats.
- Update the ROADMAP row for 7b.
- Tests pass, and `pytest -m regression` passes after any re-baseline.

## Done means
- Part 1 is committed and frozen, and holdout v2 is hashed before it is scored.
- Every number in D20 reproduces from saved run files.
- A final report under 400 words: the dev and holdout v2 tables, the miss list by cause, the judge status, and what you did not do.
