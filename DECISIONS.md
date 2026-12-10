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
