# Decisions

- D1 lives in cowork_OS/sports_rag, own repo, Joseph pushes.
- D2 Joseph approves every stage; build sessions follow only their brief.
- D3 NFL first; `sport` field in every record.
- D4 model calls go through one provider layer (Ollama + free hosted tier).
- D5 no secrets, raw data or corpus text in git; local data paths come from .env.
- D6 fine-tuning only after baseline numbers exist.
- D7 NFL corpus scope (Stage 2). Wikipedia: season pages 1920-2026, team-season, franchise, Hall of
  Fame, All-Pro / Pro Bowl and record / leader pages, plus players sampled from roster and draft
  links (seed 20261209, configs/corpus.yaml). Caps: 10k articles, 6k players (1.5k per era bin:
  pre-1980, 1980-1999, 2000-2014, 2015+), at most 1.5k of them from honors lists. Text comes from
  rendered HTML (the plain-text API drops tables). fame_tier = terciles of 12-month pageviews
  (2025-12 to 2026-11) within players. It is correlated with era, so compare within era.
  2026 is a partial season. data/manifest.json freezes the corpus (corpus_version).
- D8 nflverse tables: nflverse-data is licensed CC BY 4.0 (attribution required; checked on GitHub
  2026-12-09). FTN charting data is CC BY-SA 4.0 and is not used. NFLVERSE_DIR is read-only and
  supplies 1999-2025 schedules; 2026 schedules and season-level player stats come from nflreadpy
  into data/raw/nflverse/. Known defects (cowork_OS/workspace/DATA_DEFECTS.md), stats: D6 (no row
  without a counted stat), D84 (position is the latest one), D112 (TFL and QB hits read 0 in some
  2003-2011 seasons), D118 (fantasy_points can omit lost fumbles), D123 (2006-2008 targets
  missing). Schedules: D25 (17 vs 18 weeks), D26 (2022 cancelled game), D27 (spread_line is
  home-relative closing), D28 (temp / wind observed).
- D9 corpus fixes (Stage 3). Size is 8,659 articles, not ~10k, and it is not padded. Greg Joelson
  (page 84945056) still has no pageviews on re-check (404), so fame_tier = low by override in
  configs/corpus.yaml; terciles unchanged. Random sample of 30 player pages (seed 20261209):
  0 CFL-only, college-only or other-league; 3 (10%) roster-only (signed by an NFL team, no game),
  kept as NFL players' pages. Nothing dropped. fame_tier is confounded with era, so every result
  from Stage 3 on is reported by fame_tier and era.
- D10 claim set (Stage 3), frozen 2026-12-10. Labels: supported, contradicted, not_found, plus
  needs_joseph (script claims still unlabelled; train and dev only, not scored). Sources: stat
  (season tables by template, including 60 team-score game claims from schedules), text (article
  sentence, model-written, code-mutated, reworded, blind-checked; NFL career only), not_found (half
  worded like stat claims for pre-1999 seasons), script (Joseph's video scripts). Splits are by
  page, 60/20/20, seed 20261209, so no page crosses splits. Counts train / dev / test: stat 360 /
  120 / 120, text 360 / 120 / 120 (both half supported), not_found 120 / 40 / 40, script 15+30 /
  5+10 / 2+0 (auto-labelled supported + needs_joseph); total 885 / 295 / 282. Rules: no sack claims
  before 1982; charted stats (pressures, broken or missed tackles, drops and the like) only from
  2006 (assumed cut-off); not_found is rejected when a career total on the page rules the number out
  or the number is over half of it; team names are those of the season. Agreement: 61/63, with 63
  of 100 rows labelled, measured before the last fixes (both misses were not_found); Joseph's labels
  are applied to the 53 labelled claims that survived. Known limits: pre-1999 stat-style claims are
  always not_found; test has only 2 script claims. test.jsonl sha256:
  b5c8305e5283e3fd886a809815c8a5520d3655a6007a18b652b4c1a32c5c03e1
- D11 closed-book baseline (Stage 3). Prompt configs/prompts/closed_book_v1.txt, temperature 0,
  seed 20261209, no documents, DEV only (285 scored claims). llama3.2:3b accuracy 0.333, macro F1
  0.268; gemini-3.5-flash-lite 0.565 / 0.569; no unreadable replies. Always "supported" scores
  0.439. llama never answers contradicted. Fame by era cells are small and show no clear fame
  effect. Gemini wrote the text claims it is graded on.
- D12 Stage 3 close-out (2026-12-11), uncommitted until Joseph's labels arrive. (1) Self-grading: Gemini wrote
  the text claims it is graded on, so every score is reported by source_type; stat claims (code-made) are
  the unbiased comparison. (2) Script claims: all 62 moved out of train and dev into
  data/evals/script_holdout.jsonl (40 needs_joseph, 22 auto-supported), scored separately. test.jsonl stays
  byte-frozen, so its 2 script claims stay in test and are also copied into the holdout. Sheet for his labels:
  joseph_script_label.csv (40 rows, gitignored). (3) Wording leak: pre-1999 stat-style claims were all
  not_found. Added 60+60 (train) and 21+19 (dev) supported/contradicted pre-1999 claims from the season
  tables on players' Wikipedia pages (evidence type page_row, same templates). Leak check, TF-IDF + logistic
  regression on train text, scored on dev, macro F1: all claims 0.614 -> 0.558; stat-style 0.619 -> 0.488.
  Test still has the leak (pre-1999 stat-style claims all not_found; same classifier scores 0.616 all /
  0.607 stat-style on test); not edited. Do not re-run `run build`: it would put scripts back and rewrite
  test; use `python -m src.evals.revise apply`. (4) Joseph agreement: 10 of the 63 labelled rows were
  replaced claims (joseph_relabel.csv, blank labels, gitignored); on the 53 rows still valid agreement is
  53/53. (5) Leaderboard rerun with the same config_hash replaces its rows (test added). (6) Macro F1 is
  primary; per-label recall is in metrics, the leaderboard and the notebook. (7) Dev is now 320 claims;
  llama3.2:3b macro F1 0.256 / accuracy 0.319 (recall supported 0.53, contradicted 0.00, not_found 0.68).
  Gemini rerun hit its daily quota (17 dev claims and most of the holdout unanswered); finish with
  `python -m src.evals.run baseline` and re-run the notebook. Earlier dev rows on the leaderboard (n=285)
  belong to the old dev set.
- D13 Stage 3 close-out, labels (2026-12-11; D12 stays as written). Joseph opted not to review the 50 proposed
  labels (40 script claims + 10 replaced-claim rows). They are final labels with label_method "claude_proposed",
  never "joseph", and are reported separately from his labels. Rule for compound claims: all parts verified =
  supported, any part wrong = contradicted, otherwise not_found. A single tier-3 source (e.g. Wikipedia)
  cannot by itself contradict a claim (c149dac9c0a47, Cam Ward 43 yards, set to not_found). Counts: 36
  not_found, 10 supported, 4 contradicted across the 50; the 40 script claims in script_holdout.jsonl are 28
  not_found, 10 supported, 2 contradicted. The 10 relabel-sheet claims no longer exist in any claim file, so
  nothing was folded for them. Joseph agreement stays 53/53 on rows he actually labelled. Gemini closed-book
  run is partial (303/320 dev) pending quota reset. Test set still carries the old wording leak (0.616) and is
  kept frozen for now. Sheets gain a final_label column; joseph_label stays blank.
- D14 Test rebuilt as v2 (2026-12-11), owner approved; nothing had been scored on test. Why: test still had the
  D12 wording leak (pre-1999 stat-style claims all not_found). Same fix as train/dev, test pages only
  (`python -m src.evals.revise test_v2`): added 40 supported/contradicted pre-1999 claims (20+20, evidence type
  page_row, same templates) from season tables on test players' pages, and removed the 2 script claims (they stay
  in script_holdout.jsonl). Rows 282 -> 320. Label mix supported/contradicted/not_found 122/120/40 -> 140/140/40
  (stat 60+60 -> 80+80, text 60+60, not_found 40). No page crosses splits; train, dev and script_holdout
  untouched. Leak check (TF-IDF + logistic regression on train text, macro F1) on test, all claims
  0.616 -> 0.563 (dev 0.558); stat-style 0.607 -> 0.537 (dev 0.488). Old test sha256
  b5c8305e5283e3fd886a809815c8a5520d3655a6007a18b652b4c1a32c5c03e1 (D10, superseded). New test.jsonl sha256:
  ee0604ea1f402a532eb3dca7ed9805bafa35bd8a47f9411c2557b0f61e4b8f79. Frozen again; the hash test now reads D14.
