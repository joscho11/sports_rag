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
