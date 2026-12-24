# Stage 8b brief: right row or no row, then the new scripts

You are the build session for Stage 8b of `sports_rag`. The project lead (another Claude session) reviews your work and Joseph signs off. Read `docs/ROADMAP.md`, D19 to D21 in `DECISIONS.md`, `src/stats/` and `src/harness/statarm.py` first.

## Why
- **Stage 8's reported numbers hold.** The review reproduced every one of them.
- **The checker is not ready for new scripts.** The lead ran invented claims, aimed at weak spots, through the live Gemini checker at the frozen commit 54399d0:

| What was tested | Result |
|---|---|
| True claims in many phrasings (260) | 27 called false, 2 crashed |
| Of those, correctly rounded numbers (62) | 9 called false |
| Slightly wrong numbers (64) | 60 caught, 0 approved |
| False claims that use a number from the wrong scope (35) | 16 approved |
| "Through Week 15" claims against Week 14 data (18) | 9 called false from Week 14 numbers |

The probes target weak spots, so these are not error rates for normal scripts.

- **Cause 1: the tool returns its closest row.** When a claim carries a limit the request cannot hold ("for the Jets", "allowed", "last five games"), the tool drops the limit and returns the full total. The prompt ranks that row above Wikipedia, so it overrules text that had the right number.
- **Cause 2: the model does the rounding.** It called Josh Allen's 63.6 percent false because the table says 63.56.
- **Dev cannot show either problem.** Gemini already gets 309 of 320 dev claims right, and those claims use exact numbers and plain scopes.

## Ground rules
- Repo: `C:\Users\josep\Desktop\random_stuff\cowork_OS\sports_rag`. Use `.venv/Scripts/python`. Never push. Commit locally once tests pass.
- AGENTS.md rules apply: comments say why only, no em or en dashes, cells under 8 minutes, long jobs in the background. Scratch goes in `%TEMP%\cowork_OS\sports_rag\`.
- **Never read or score `data/evals/test.jsonl`** (sha256 `ee0604ea1f402a532eb3dca7ed9805bafa35bd8a47f9411c2557b0f61e4b8f79`). That includes repo-wide searches: exclude it from every grep and scan. Run pytest with `--ignore=tests/test_evals.py`.
- **Never open the new scripts or their answer key:** nothing under `sports_analytics_tiktok/`, and nothing under `data/raw/sealed_holdout_v3/`. This holds until the lead says go.
- Do not open memory daily notes, video project notes, or `%TEMP%\cowork_OS\sports_rag\stage8_review\`. They can leak script topics or the lead's own tests.
- **Tests may change only where a rule below changes the behavior** (touchdown rows, target share, router prompt name, hash keys, fixture columns). List each changed assertion and its rule in D22. A new router prompt is `router_v4.txt`; leave v3 as it is.
- Read `workspace/DATA_DEFECTS.md` before nflverse joins, and log new defects there.
- Skills: `cowork-debugging-playbook`, `cowork-failure-archaeology`, `cowork-change-control`. Use Sonnet subagents for logic and Haiku for routine work.
- The Gemini paid tier is approved for the runs listed here.

## Part 1: fixes, by general rule
No rule may name a probe's player, team or exact sentence. The lead will test with fresh claims you have not seen.

### 1. Week 15 data
- Use `data/raw/nflverse_2026w15/`. The lead saved it on 2026-12-24 before the first Week 16 game, and checked that weekly rows sum to the season totals.
- **Do not run `--refresh`.** Files published after that night include Week 16 games, and the season file cannot be cut back to Week 15.
- **Do not edit `data/raw/nflverse/`.** The corpus manifest pins its hashes, and a test checks them. Assemble `data/raw/nflverse_w15_build/` and build with `--raw-dir`:
  - Whole files from the Week 15 folder: `schedules`, `players`, `pfr_rushing_season`, `pbp_2026` (into `pbp/`, next to the old 2015 to 2025 files).
  - `player_stats_reg` and `player_stats_week`: old rows with season other than 2026, plus the new 2026 file, with `UNION ALL BY NAME`. The new weekly file has 152 columns and the old one 117.
  - Check that `meta.json` gives the build `through_week` 15 and as-of 2026-12-24. A trial build did, with Josh Allen at 3,377 passing yards and the Lions 11-3.
- Before rebuilding, copy `cache/stats/nfl.duckdb` (sha256 `3088ed837ae3584a8135eabf2a524432af98cb68189bd7f17629ef45267d674a`) to a dated backup, so Stage 8 runs can be replayed.
- Record the build command and the new database sha256 in D22. Log the 2 new 2026 mismatches in `def_tackles_solo`.
- **A window that ends after the loaded week returns `out_of_coverage`.** Today every windowed lookup silently cuts it back to the last loaded week.

### 2. Crash
- "Lamar Jackson ran for 1,005 yards in 2020" raises an AttributeError in `_narrow`: two players share the name that season and the stat word ("yards") is unknown. Return error `unknown_stat`.
- A claim that raises in routing or the tool gets the prediction `error`, which never equals a label. The run continues and the summary counts it. Model API errors still stop the run.

### 3. Rounding, in code
- Code adds the value rounded to the claim's own number of digits, for example "63.56 (63.6 to one decimal)". Round half up from the raw value, not the printed one.
- **Code never writes "matches" or "does not match".** That would be a verdict on whichever row came back, right or wrong.
- Add it only when the claim's number belongs to that stat: not a year, week, game count, cutoff or rank. With several stat numbers, give each its own row or no note.
- Leave "about", "roughly", "more than", "nearly" and similar words to the model.
- Do not rely on the prompt alone. A one-line prompt rule cut false alarms from 11 to 1 in a scratch test, but it approved 69.0 percent for a table value of 67.47.

### 4. Right row or no row
- **Rule: return a row only when the request carries every limit the claim puts on that number.** Otherwise return an error, so the answer comes from Wikipedia or is not_found.
- Prefer one general mechanism over a longer word list. For example, the router could list the claim words that narrow the number, and code declines when no argument carries one of them. Test it on dev before adopting it.
- `validate()` in `router.py` strips a correct week window when `PARTIAL_SEASON` misses the wording ("last five games"), and the full season comes back. A partial-season claim must never become a full-season lookup.
- Every filtered row stores its filter, names it in the label, and never counts as a match for a full-season gold reference.
- **Support these, because the data is on disk** (if one turns out expensive, decline it and say so):
  - What a defense allowed: yards, yards per play, third-down rate and red-zone rate, from `team_week` by opponent.
  - One team's part of a traded player's season, and a player's total with one team.
  - First or last N games, counted in games played. A game played is a week with a `player_week` row, so allow this for QB, RB, FB, WR and TE only. Barkley's first eight games of 2024 run through Week 9 because of the bye.
  - Rank within the position the claim names, and ranks or leaders through a week.
  - Team records at home, on the road, in the division or against one opponent. Add `div_game` and `location` from schedules to the game table; neutral sites are neither home nor road.
- Passing yards allowed means net passing yards.
- **Decline the rest:** playoffs in any wording, against the spread, one-score games, streaks, months, halves, "before the bye", quarter or red-zone splits of a player's totals, rookies-only, and minimums the claim sets itself. Keep the current red-zone stats and the `min_attempts` argument.
- One game named by city, stadium or date is one game or nothing. Never fall back to the season.

### 5. Which side of the ball
- Today a word anywhere in the claim can flip the side: "The Broncos had 63 sacks and allowed 18.3 points per game" returns sacks allowed.
- Read only the clause that holds the number. A side word there decides. With no side word, keep today's default. Return both rows only when that clause has words for both sides.
- Every team row's label names its side.

### 6. Touchdowns
- A quarterback's "total touchdowns" includes passing. Return passing, rushing plus receiving, and the combined total, each labeled. Jalen Hurts 2022 shows 13 today; the usual total is 35. If several seasons are asked for, return only the combined total, so the 5-row cap holds.
- Defensive touchdowns leave out fumble returns (DeMarcus Lawrence 2025 shows 0, true 2). nflverse keeps them in `fumble_recovery_tds`; check for double counting before adding them.
- A count copied into the stat words ("43 touchdowns") drops the passing row. Clean the stat words once, before any branch.

### 7. Names and careers
- A career total needs `rookie_season` from `players.parquet`. Return `out_of_coverage` when it is before 1999, or when it is missing and the first stats row is 1999. This covers 86 players, for example Garrison Hearst: 3,027 shown, 7,966 true.
- A career lookup returns `ambiguous_name` when an older player shares the name and nothing in the claim settles it.
- If the claim says the player played for a team ("for the Jaguars") and he was not on it that season, return `ambiguous_name`. "Josh Allen had 17.5 sacks for the Jaguars" returns the Bills quarterback today. Check every team in `player_week`, because `player_season` keeps only the latest one. Never apply this to an opponent.
- A passer-to-receiver lookup without a season is allowed when every season they shared a team is 2015 or later. Mahomes to Kelce is refused today.

### 8. Ranks and leaders
- A rank row says which end it counts from. "Lowest" and "fewest" count from the low end.
- "Led the league" with a team as the subject uses team ranks. For a quarterback, interceptions and sacks are the passing stats.
- No lookup returns more than 5 rows. Past 5, ties included, return error `too_many_rows` and no rows; never cut silently. Check that in `execute`, and correct the comment in `statarm.py` that says it already holds.

### 9. Target share
- Three definitions are in use. Puka Nacua through Week 14 of 2026 is 21.2 percent of his team's season targets, 36.0 percent in the games he played, and 27.6 percent in our table (first to last game played).
- Return two labeled rows: share in games played, and share of the team's season targets. Drop the third. Ranks, leaders, careers and week windows use games played only, and the label says so.

### 10. Phrasings already known to miss
- "Defensive EPA per play allowed", "share of the <team> targets", and game-line claims the router declined by week or opponent (D21 lists them).
- Every label the tool prints must resolve back to its own stat. Add that test.
- The EPA per carry label says that scrambles count and kneels do not. Player EPA and success labels say penalty plays are left out.

### 11. Run fingerprint
- Hash the stats code, the alias and team files, and the database into the run hash. Save the stat log inside the run folder. Today a code fix can overwrite an earlier run.

## Checks before you freeze
1. **Probe set:** `data/evals/probes_v1.jsonl` has 361 invented claims (260 true, 101 false), each checked against raw tables or a local Wikipedia page. No truth depends on the loaded week. Stage 8 verdicts are in `runs/08b_probes/stage8_gemini.jsonl`. Add a way to score it like a script split, run Gemini, and report:

| Measure | Stage 8 | Needed |
|---|---|---|
| False alarms: true claims called contradicted | 27 of 260 | 8 or fewer |
| Wrong approvals: false claims called supported | 17 of 101 | 4 or fewer |
| True claims called supported | 181 | 195 or more |
| Right definite verdicts | 251 | 265 or more |
| Rounded numbers called false | 9 of 62 | 1 or fewer |
| Slightly wrong numbers approved | 0 of 64 | 0 |
| Crashes | 2 | 0 |

   - Also score the rows. `expect_row` is `row` (288), `none` (38) or `either` (35). Needed: the right row for at least 90 percent of `row`, and no row for at least 95 percent of `none`.
   - List every claim that was right and definite in Stage 8 and is not now. More than 8 needs a reason.
   - This is a tuned score, not proof. If you miss a target, say so and stop; do not tune to single probes.
2. **Dev** (Gemini and llama): macro F1, stat-only claims, fixed and broken counts, router declines. A drop of more than two claims needs a reason. List every claim that had a row before and has none now.
3. **Holdout v2.1** (Gemini): label it seen data.
4. **Unit tests** for every rule above, including a claim the rule must leave alone. For rounding, also test off by one in the last digit, a truncated number, a wrong "about", and two numbers with one wrong.
5. Full tests and `-m regression` pass.
6. Commit. Record the hash and the database sha256 in D22 as the frozen tool.
7. **Stop and report** (under 300 words). The lead tests the frozen tool with at least 150 true and 100 false fresh claims. To pass: false alarms and wrong approvals at most 5 percent each, and no crashes. If it fails, you get feedback by rule, not by claim, and the next test uses new claims. Two failed rounds go to Joseph.

## Part 2: the new scripts (only after the lead says go)
- **Answer key:** made after the lead says go, by separate agents: one extracts, two label every claim, and neither labeler sees the tool or its answers. You receive `data/evals/script_holdout_v3.jsonl` with its sha256 already in DECISIONS.
- **Labels follow the truth, not what the tool can do.** Playoff, against-the-spread and streak claims are supported or contradicted. `not_found` is only for opinions, private facts and custom cutoffs (D20). Each claim is marked in or out of the tool's scope before any run.
- **Dates:** a season-to-date or career-to-date claim gets "through Week N" added, where N is the last week finished on the script's date. A claim that needs a game after Week 15 is dropped and counted.
- Before running, check that the commit, database, prompts and model names equal those in D22. If a run stops, resume from the cache with no code change.
- Run Gemini and llama once each, with the 5b arm and `hybrid_page_stat`. No judge run.
- Also run the Stage 8 tool (54399d0 with the backup database) once with Gemini, and report fixed and broken claims. List claims that need Week 15 apart.
- Report:
  - Macro F1 and accuracy next to always answering "supported".
  - How often a definite verdict is right, false alarms and wrong approvals.
  - Contradicted recall, and per-label recall and precision.
  - Every rate as a count with a 95 percent interval, plus results per script. With fewer than 20 false claims, give the count and draw no conclusion about catch rate.
  - Every miss by cause: coverage, routing, reasoning or label.
- **Change nothing in Part 1 after seeing v3.** Log misses for Stage 9.

## Small cleanups
- **Dev labels:** apply one code rule to all 40 dev `not_found` claims and change whatever the tables settle, citing the row or season total. `cfec3f7f1f2be` and `c2beff3e8a773` are the two known cases. A missing game row alone settles nothing. Show the gate passing on the old labels first, then update `dev_sha256` in `regression_dev60.json` without drawing new claims, rescore the saved Stage 7b and 8 runs, and re-baseline once at the end.
- **Test set rule:** write in D22, before the test set is ever scored, how that same rule will relabel its `not_found` claims by code alone (per-game claims from 1999 on, yards after contact from 2018 on), with scores reported both ways. Do not run it.
- **Notebook 00:** clear the outputs of cells 16, 22, 44, 48, 65, 70 and 84. They hold article text, and the repo is public.
- **D21:** add the claim Stage 8 broke (`c02eaa7dcea15`, target share) and the `--v21` command that reproduces its holdout numbers.
- **README and ROADMAP:** list labs 07, 07b, 08 and 08b, fix the note on lab 00, and update the status date.
- **JAC and JAX:** 514 weekly rows from 2001 and 2002 use the old code, so single-game lookups fail. Fix it and log it in DATA_DEFECTS.

## Lab
`notebooks/08b_right_row.ipynb`, about 15 cells, no model calls, dark charts, outputs cleared:
- **Predict:** of 62 correctly rounded numbers, how many did the old checker call false?
- One rounding check by hand, then by the tool.
- First eight games against first eight weeks for Barkley 2024, by hand from weekly rows.
- The same claim before and after: Davante Adams' yards for the Jets.
- Before and after chart: false alarms and wrong approvals.
- After Part 2: new-script results with the always-supported line.
- **Check yourself:** the probe claims were never in a script, so why do they still not count as held out?

## Done means
- Part 1 is frozen before anyone on the build side sees v3, and D22 records every number with the command that reproduces it.
- The ROADMAP row says what is done and what is not.
- The final report is under 400 words: the probe table, dev, new scripts against always "supported", the miss list, and what you did not do.
