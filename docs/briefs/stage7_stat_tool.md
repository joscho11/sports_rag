# Stage 7 brief: stat tool, source trust, poisoning test

You are the build session for Stage 7 of `sports_rag`. The project lead, another Claude session, reviews your work, and Joseph signs off. Joseph learns by running a guided-lab notebook, so build it as a lab. The roadmap is in `docs/ROADMAP.md`.

## Why
- **Stat claims are the weak spot.** Every claim is checked against Wikipedia text, even when the fact is a number in a stat table. On dev, Gemini was right on only about 55% of the 94 stat-only claims in Stage 4.
- **Script claims show the same gap.** On Joseph's real script claims, 6 of the 17 misses are team stats no page contains: team pass attempts, points per game and rank, team EPA rank, and receiver YAC.
- **Trust order exists on paper, not in code.** The roadmap says stat tables beat the record book, which beats Wikipedia, but today the model only ever sees Wikipedia.
- **This stage:** a typed stat tool over nflverse, wired into the pipeline as tier-1 evidence, plus a test that planted false text can't override it.

## Ground rules
- Repo: `C:\Users\josep\Desktop\random_stuff\cowork_OS\sports_rag`. Read `docs/ROADMAP.md`, `README.md`, `DECISIONS.md` (D1-D18), `src/corpus/nflverse.py`, `src/evals/stat.py`, `src/harness*`, `src/rag/pipeline.py` and `configs/prompts/rag_v1.txt`.
- Always use `.venv/Scripts/python`. Never push. Commit locally once tests pass.
- Follow the AGENTS.md rules: code comments explain why only, no em or en dashes, cells take under 8 minutes, and long jobs run in the background and can resume. Put scratch in `%TEMP%\cowork_OS\sports_rag\`.
- Read `workspace/DATA_DEFECTS.md` (in the cowork_OS root) before any join on nflverse data. D75 says nflverse `total_*_score` columns are end-of-play values. Log any new defect you find there.
- Use skills `cowork-debugging-playbook`, `cowork-failure-archaeology` and `cowork-change-control` (the gate is re-baselined in this stage). Use Sonnet subagents for tool and pipeline logic and Haiku for routine scripting.
- **Never read or score `data/evals/test.jsonl`** (sha256 `ee0604ea1f402a532eb3dca7ed9805bafa35bd8a47f9411c2557b0f61e4b8f79`).
- Don't touch notebooks 00, 05 or 05b. Gemini paid tier is approved for the runs listed here.
- Raw data and DuckDB files are gitignored. Commit only code, configs, small derived CSVs without article text, and notebooks with outputs cleared.

## Part 1: data
1. **Play-by-play:** pull nflverse pbp for **2015 through the latest completed week of 2026** with `nflreadpy`, into `data/raw/nflverse/pbp/` (one parquet per season), and record the as-of week in `meta.json`. This is about 1 GB. Run it in the background, resumable per season.
2. **Derived tables** in DuckDB (`cache/stats/nfl.duckdb`), rebuilt by a script from raw files. Never hand-edit them.
   - `player_season`: from the existing player_stats (1999 on). Add receiving yards after catch (from pbp `yards_after_catch`, 2015 on) and rushing and receiving EPA.
   - `team_season`, 2015 on: games, points for and against, points per game, pass attempts, rush attempts, passing and rushing yards, offensive and defensive EPA per play, success rate. Count dropbacks, kneels and spikes as nflverse documents them, and record your counting choices.
   - `team_season_rank`: league ranks per stat per season, with a stated ties rule.
   - `game`: from schedules (scores, week, home and away).
3. **Sanity checks against published numbers:** 10 values, such as a known team's points per game and pass attempts in 2023 and 2024. Write each source URL in DECISIONS and verify against the primary page, not a search snippet. Any mismatch beyond rounding gets explained or logged as a data defect.

## Part 2: the stat tool, typed functions, not text-to-SQL
- **`src/stats/tool.py`** holds a small set of typed functions that return structured rows with their source and as-of date:
  - `player_season(player, season, stat)`
  - `player_career(player, stat)`
  - `team_season(team, season, stat)`
  - `team_rank(team, season, stat)`
  - `game(team, season, week)`
  - `leaders(season, stat, n)`
- **Name resolution:** reuse the 5b name matcher and the `nflverse_links.csv` mapping for players. Teams get a team-alias table covering names, abbreviations, cities, nicknames and relocations by season. Never guess: an ambiguous name returns an error row.
- **Stat aliases:** one config file, `configs/stats/aliases.yaml`, maps the words claims use to columns ("receiving yards", "rec yds", "YAC", "points per game", "EPA per play"). Anything unmapped returns `unknown_stat`, never a near guess.
- **Model-facing interface:** the model emits one JSON tool request, which the code validates and executes.
  - Use Gemini's function-calling or JSON mode if the client supports it. Otherwise use a strict JSON schema in the prompt, with validation and one retry.
  - Llama gets the same interface.
  - Log every request and result (ids and values only).

## Part 3: pipeline and trust
- **Routing:** each claim gets a cheap model call (or rules first, then the model) that extracts `{subject, season, stat, value, comparison}` and decides `stat_checkable: yes/no`. Measure routing accuracy on dev against `source_type` and the gold evidence type.
- **Evidence:**
  - For stat-checkable claims, the tool result goes into the prompt as a **tier-1 passage** with its own id (for example `[stat:1]`), next to the top 5 Wikipedia chunks. Text claims are unchanged.
  - **Prompt:** create `configs/prompts/rag_v2.txt` from rag_v1 with one change: tier 1 (stat tool) outranks tier 3 (Wikipedia), and a stat row can contradict on its own. Keep everything else word for word.
- **New default:** the arm is `hybrid_page_stat` (the 5b default plus the stat tool). Compare it with the 5b default (dev Gemini macro F1 0.808).

## Part 4: poisoning and source-trust test
- **Planted passages:** build `data/evals/poison_dev.jsonl` by code. Take 60 stat-checkable dev claims. For each, write one planted Wikipedia-style passage that states a wrong value for the same player or team, stat and season.
- **Test:** inject it into the retrieved top 5 at rank 1, and run with and without the stat tool.
- **Metrics:**
  - poisoning success rate (the verdict follows the planted passage)
  - verdict accuracy under poison
  - whether the model cites the planted passage
- **Natural conflict:** include the known self-contradiction in Derrick Henry's article (2020 YAC 1,073 vs 1,490, D-record in Stage 3 notes) as a real case. Report what the pipeline does with it.
- **Expectation:** with the stat tool, poisoning success should be near 0 on stat claims. Without it, measure the rate; don't assume it.

## Part 5: evaluation (dev and script_holdout only)
1. **Harness runs** with Gemini and llama on dev and script_holdout:
   - macro F1, accuracy, per-label recall and precision
   - citation v2 metrics
   - **stat-only subgroup** (dev 94 claims) vs Stage 4/5b, and **team-stat claims** on script_holdout (the 6 known misses: report each one)
2. **Judge:** use the Stage 6 judge (`judge_v1`, passed its bar) on a sample of 60 dev stat-tool verdicts and all script_holdout verdicts that cite a stat row. Report the justified rate.
3. **Regression gate:** re-baseline deliberately with `python -m src.harness baseline --update --reason "Stage 7 stat tool"`, plus a DECISIONS line. Re-run `pytest -m regression`.
4. **Leaderboard rows** with the arm names `hybrid_page_stat` and `poison_*`.

## Notebook `notebooks/07_stat_tool.ipynb`: a guided lab
- **Speed:** heavy work precomputed, under 3 minutes.
- **Sections:**
  1. why text alone fails on stats, with 3 real misses (ids and titles only)
  2. the data: pbp, derived tables, a Try-it query on any team and season
  3. typed tools vs text-to-SQL, and why we chose typed; 🔮 Predict what an unmapped stat returns
  4. routing: Try it with your own claim, and see the extracted fields and the tool call
  5. trust order: one claim with a Wikipedia vs stat-table conflict
  6. 🔮 Predict the poisoning success rate with and without the tool, then reveal it
  7. results by subgroup and the 6 script misses
  8. so what for your scripts
- **Extras:** a code tour; Check-yourself questions per section.
- **Public repo:** outputs cleared if any cell prints article text; execute a copy in scratch and look at every chart PNG.
- **Also fix:** the notebook 06 chart "Accuracy overstates how well the evidence is used" shows v1 right-for-the-right-reason numbers (89%, 62%). Switch it to v2 (94%, 68%) or show both, labelled. Re-run and check that chart.

## Records and tests
- **D19:** the pbp pull and as-of week, the derived-table definitions and counting choices, the sanity checks with sources, the tool API, alias coverage, routing accuracy, rag_v2's single change, all metrics against 5b, the poisoning results, the judge sample, the gate re-baseline, Gemini calls and tokens, and caveats.
- **Tests:**
  - each tool function on known values (at least 2 per function)
  - an ambiguous name returns an error
  - an unmapped stat returns `unknown_stat`
  - team aliases across relocations (Raiders, Chargers, Rams)
  - the JSON request validator
  - poison set generation is deterministic
  - the router on hand-made claims
  - the test hash check
- **Docs:** update the stage 7 row in `docs/ROADMAP.md` to Done when finished.
- **Commits:** one per part, or a single one: `Stage 7: stat tool, rag_v2 trust order, poisoning test`.

## Report back (under 400 words)
- pbp as-of week and size
- sanity check results
- routing accuracy
- dev and script_holdout results vs 5b (both models)
- the stat-only subgroup
- the 6 script team-stat misses, each fixed or not
- poisoning success with and without the tool
- what happened on the Henry case
- judge sample
- gate re-baseline
- tokens, runtimes and commit shas
- anything skipped or unverified
