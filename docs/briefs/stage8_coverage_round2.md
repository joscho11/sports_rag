# Stage 8 brief: stat coverage round 2, fresh holdout v3, fine-tune lab

You are the build session for Stage 8 of `sports_rag`. The project lead (another Claude session) reviews your work and Joseph signs off. Read `docs/ROADMAP.md` and D19 and D20 (with amendments) in `DECISIONS.md`.

## Why
- **On fresh script claims, the checker loses to a constant.** On holdout v2.1 (44 claims), Gemini with the stat tool got 27 right. Always answering "supported" gets 31.
- **The misses are coverage, not reasoning.** Whenever the tool returned the right row, Gemini was right. It answered not_found 22 times, and only 6 of those were correct.
- **It caught 2 of 7 wrong numbers.** All 4 wrong EPA claims went uncaught, because the tool has no EPA per carry or per target.
- **Fine-tuning has little to fix.** Retrieval already puts the evidence in the top 5 for 93% of dev claims, so the original Stage 8 fine-tunes shrink to a learning lab.
- **This stage:** close the coverage gaps D20 lists, by general rule. Then score once on a fresh holdout v3 from scripts written after 2026-12-19. Add a small fine-tune lab for learning.

## Ground rules
- Repo: `C:\Users\josep\Desktop\random_stuff\cowork_OS\sports_rag`. Use `.venv/Scripts/python`. Never push. Commit locally once tests pass.
- AGENTS.md rules apply: comments say why only, no em or en dashes, cells under 8 minutes, long jobs in the background. Scratch goes in `%TEMP%\cowork_OS\sports_rag\`.
- Read `workspace/DATA_DEFECTS.md` before nflverse joins, and log new defects there (D129 covers the weekly file versus season totals).
- Skills: `cowork-debugging-playbook`, `cowork-failure-archaeology`, `cowork-change-control`. Use Sonnet subagents for logic and Haiku for routine work.
- **Never read or score `data/evals/test.jsonl`** (sha256 `ee0604ea1f402a532eb3dca7ed9805bafa35bd8a47f9411c2557b0f61e4b8f79`).
- **Holdout v2 and v2.1 are seen data.** You may read their misses, since D20 already lists them. Any gain on them is tuned, not held out, and must be labeled so.
- Gemini paid tier is approved for the runs listed here.

## Part 1: coverage round 2 (general rules, dev for checks)
1. **Bug:** a bare "touchdowns" on a player claim maps to `def_tds`. It should mean total touchdowns for offensive players and defensive touchdowns only when the claim says defensive. Add a test.
2. **Rate stats from play-by-play, for player season, week range and through-week:**
   - EPA per carry, rush, target, reception and dropback.
   - Success rate per carry and per target.
   - Defensive EPA per play phrasings.
   - Define them the nflverse way: regular season, two-point tries excluded, kneels and spikes excluded from rate stats. Record the counting rules in DECISIONS.
   - Fix or work around D129, so EPA windows stop returning `out_of_coverage`. Use play-by-play as the source for window stats.
3. **Lookups that scripts use and the tool lacks:**
   - Single-game player lines (player and week, or player and opponent).
   - Team record (wins, losses and ties, season or through Week N).
   - Passer-to-receiver targets, receptions and yards (one or more seasons).
   - Player versus a given opponent in a season.
4. **Official-total rules:** box-score counts exclude two-point tries and include lateral yards, so they match NFL.com. Recheck the Stage 7 published values after the change.
5. **Routing:** when a claim names a stat the tool has, the router must ask for it. Report router declines on dev before and after.
6. **Not-found discipline:** say in the lab and DECISIONS how many not_found answers had no tool row and no gold chunk. Change no prompt unless dev shows it is the cause. If you do, record it as `rag_v3`.
7. **Checks:**
   - 10 published values for the new stats, verified on primary pages with URLs in DECISIONS.
   - Unit tests per lookup and phrasing family.
   - Dev rerun (Gemini and llama), with fixed and broken counts.
   - Report claims with no row as identical to Stage 7b.
   - Rescore holdout v2.1, labeled "seen".
8. **Commit Part 1 and record its hash as the frozen tool for holdout v3.**

## Part 2: holdout v3 (fresh, double-checked)
1. **Source:** `sports_analytics_tiktok/src/videos/*/SCRIPT.md` files changed after 2026-12-19, NFL only, skipping slugs used in v1 and v2. Read only; never edit that repo. If fewer than 30 checkable claims exist, stop after Part 1 and report how many there are.
2. **Two independent checks, as in 7b:** a proposer, and a blind checker that never sees the proposals. Both apply the labeling rule in D20. Settle disagreements in DECISIONS. Use `label_method` "claude_double".
3. **Self-check before freezing:** every number in a supported label must match the official total exactly, or within the claim's stated rounding.
4. Build `data/evals/script_holdout_v3.jsonl` and record its sha256 in DECISIONS before any model run.

## Part 3: runs
- On holdout v3, Gemini and llama, with the 5b arm and `hybrid_page_stat`. Report:
  - Macro F1 and accuracy next to the always-majority baseline.
  - Per-label recall and precision.
  - Contradicted recall.
  - Each miss by cause: coverage, routing, reasoning or label.
- Judge (judge_v1) on the stat-arm Gemini answers that cite something.
- Gate: re-baseline only if dev answers changed, reason "Stage 8 coverage".
- **Do not change Part 1 after seeing v3.** Log misses for Stage 9.

## Part 4: fine-tune lab (learning, dev only, local and free)
- Fine-tune `bge-base-en-v1.5` on train-split claim and gold-chunk pairs, then compare dev recall@5 and MRR with the current model. Run it in the background and keep it under 1 hour on CPU, or use a subsample and say so.
- Optional, if time allows: a small verdict classifier (claim plus top passages or stat row, then label) trained on train. Compare it on dev against prompted llama.
- Adopt nothing into the default pipeline unless dev improves by a margin larger than one claim, and holdout v3 is untouched by the choice.

## Lab
- `notebooks/08_coverage_round2.ipynb`, about 20 cells.
- **Predict:** how many v3 claims will need a stat the tool did not have in 7b?
- An EPA per carry computed by hand from play-by-play rows, then by the tool.
- The passer-to-receiver lookup.
- The v3 result chart with the majority-baseline line.
- The fine-tune before/after recall curve.
- **Check yourself:** why v2.1 gains do not count as held out.
- Dark charts, outputs cleared when committed.

## Records and done
- D21 in DECISIONS, the ROADMAP row, and passing tests plus `-m regression`.
- Every D21 number reproduces from saved files.
- Final report under 400 words: dev, holdout v3 versus the baseline, the miss list, the fine-tune result, and what you did not do.
