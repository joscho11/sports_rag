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
- D15 Stage 4 baseline RAG (2026-12-11), dev only; test.jsonl untouched. Step 0 first: the Gemini closed-book run
  finished (dev macro F1 0.564 / accuracy 0.566; holdout 0.376), 03_evals.ipynb re-run, so the D13 "partial run"
  note is closed. Config: 8,659 Wikipedia articles cut into 162,634 chunks (200-word windows, 40-word overlap,
  text prefixed "<title> > <section>: ", chunk_cfg_hash 154f53317fb6); embeddings BAAI/bge-small-en-v1.5 on CPU
  (query instruction prefix, 512-token limit, 0.0% of chunks truncated); Chroma store, cosine; top 20 retrieved,
  top 5 shown to the model; prompt configs/prompts/rag_v1.txt run once and not tuned on dev (weak spots are
  Stage 5 targets). Trust rule (Joseph chose the scoped version): a single Wikipedia chunk may contradict a
  claim only when it directly states a different value for the same player, stat and season (or the same fact);
  absence or an indirect hint gives not_found. Compound claims follow D13 (all parts verified = supported, any
  part wrong = contradicted, otherwise not_found). Reason: 90 of the 139 dev contradicted claims have a single
  Wikipedia sentence or table row as their only possible evidence.
  Amendment (Stage 5): disclosure, the scoped trust rule was motivated by counts taken from dev labels (the 90 of
  139 contradicted claims above), so dev results for it are not independent of that choice.
  Retrieval counts 186 of 320 dev claims (146
  sentence gold, 40 page_row gold); the 40 not_found and the 94 stat_only claims (nflverse or schedules only)
  have no Wikipedia gold, so they are excluded and the counts are reported (small deviation: the brief names
  only not_found). Verdict metrics use all 320. Hit = the gold text sits whole inside a returned chunk of the
  gold page; all 186 gold texts fit whole inside some chunk, so the ceiling is 100%. Retrieval results:
  recall@1 0.414, @5 0.651, @20 0.710, MRR 0.510 (sentence 0.445/0.630/0.685; table row 0.300/0.725/0.800).
  Amendment (Stage 5): the 146 "sentence gold" claims include 26 compound claims (a sentence reference plus a
  stat reference), now their own group: recall@1/5/20 0.231/0.577/0.615, MRR 0.334 (n=26). A hit there covers
  only the sentence half. Sentence-only (n=120): 0.492/0.642/0.700, MRR 0.556. Table row (n=40) is unchanged.
  Verdicts, dev n=320, macro F1 / accuracy, closed-book to RAG: gemini-3.5-flash-lite 0.564/0.566 to
  0.706/0.731 (recall supported 0.70, contradicted 0.68, not_found 1.00); llama3.2:3b 0.256/0.319 to
  0.467/0.528 (recall 0.82, 0.24, 0.53). Leaderboard config hashes: gemini b9d984100975, ollama 96ed7cd4d1ca.
  Failure pattern: Gemini was right 97.5% (118/121) when the gold chunk was in the top 5 and 37% (24/65) when
  not; 85 of its 86 errors are "not_found" on a supported or contradicted claim (it said not_found 125 times for
  40 true cases, so its 1.00 not_found recall is partly caution).
  Amendment (Stage 5): the 97.5% (118/121) is among the 186 claims that have Wikipedia evidence, not all 320.
  Gemini not_found precision is 0.32 (40 of 125 not_found answers right); llama's is 0.28.
  Llama is right 67% (81/121) even with the gold
  chunk shown, and called 70 contradicted claims supported. Stat-only claims: Gemini 55%, llama 46% (weak spot
  stated, not fixed; Stage 7 stat tool). Stage 5 first target: the 29% of claims whose evidence is not in the
  top 20 (keyword plus embedding search, narrowing to the named player's article; hypotheses, not results).
  Caveats: Gemini wrote the text claims it is scored on (text 76%, stat 64%). Local model fix: Ollama's default
  context cut prompts to about 2,048 tokens (a 4,544-token probe reported 2,050 read), so configs/models.yaml
  gained ollama_num_ctx 8192, sent in the request options only; the closed-book cache key is unchanged. Largest
  RAG prompt was 2,209 tokens (llama) and 2,809 (gemini, its own count). Cost: embedding took 5,452 s (29.8
  chunks/s, one pass); caches in cache/ (git-ignored): embeddings 242 MiB, vector store 1,504 MiB, model files
  129 MiB; one config exists, nothing pruned. New dependencies pinned in requirements.txt: torch 2.15.0,
  sentence-transformers 6.3.0, chromadb 1.5.9, numpy 2.4.6.
- D16 Stage 5 retrieval (2026-12-16; Amended 2026-12-16), dev only; test.jsonl untouched; rag_v1.txt unchanged. Same 162,634 chunks
  and top 20 retrieved / top 5 shown as D15. Arms: bm25 (bm25s), hybrid (reciprocal rank fusion, k=60, top 50 of
  each list), hybrid_page (chunks of the page whose title the claim names go first), hybrid_rerank
  (BAAI/bge-reranker-base over hybrid_page, the best of arms 1-3 by recall@5), then hybrid_page with
  BAAI/bge-base-en-v1.5 in place of bge-small. Recall@1/5/20 and MRR on the 186 evidence claims; macro F1 on 320.
  | arm                   | r@1  | r@5  | r@20 | MRR  | gemini F1 | llama F1 |
  | dense (D15)           | .414 | .651 | .710 | .510 | .706      | .467     |
  | bm25                  | .624 | .828 | .925 | .719 | .705      |          |
  | hybrid                | .473 | .737 | .952 | .595 | .719      |          |
  | hybrid_page           | .581 | .909 | .995 | .721 | .780      | .484     |
  | hybrid_rerank         | .608 | .930 |1.000 | .740 | .792      | .463     |
  | hybrid_page, bge-base | .618 | .941 | .995 | .762 | .796      | .543     |
  Winner and new default: hybrid_page with bge-base (Gemini accuracy 0.831; against dense 52 claims fixed, 20
  broken, sign test p=0.0002). Rule set before any number: highest Gemini macro F1, gaps under about 0.02 are
  noise, then higher recall@5, then lower latency. Its 0.796 is within noise of hybrid_rerank (0.792) and
  bge-small hybrid_page (0.780, 13 fixed, 8 broken), and it has the highest recall@5 at about 0.04 s per claim
  against 12 s for the reranker. bge-base passed its 3-point recall@5 bar (.909 to .941) before Gemini was run.
  Rejected: bm25 alone (no Gemini gain over dense; table rows recall@5 .35), hybrid (beats bm25 on table-row gold,
  recall@5 .55 vs .35, but drops on sentence gold, .983 to .80, because fusing in the weaker dense list dilutes
  bm25's sentence hits), hybrid_rerank (12 s per claim, no gain beyond noise, lower llama score), bge-small (lower recall@5).
  Not-found check: with the gold chunk in the top 5, Gemini said not_found on 2 of 175 claims (1.1%, bar 10%),
  so no rag_v2 prompt. Not done: the optional 120/20 and 300/60 chunking sweep.
  Caveats: the arm and embedding model were chosen on dev, so dev numbers are optimistic; bge-base was tried
  only on hybrid_page; dev claims nearly always name the player, which flatters the page boost (detected on
  320/320, gold page matched 186/186). That does not carry over to real scripts. On 20 dev evidence claims
  rewritten to a last name only, a misspelled name, or "the player", detection fell to 3/20 and gold-page match
  to 0/20 (the 3 detections were wrong pages). On script_holdout.jsonl (62 AI-written script claims, text only,
  TitleMatcher run on the claim text with no gold fields) 33 detected a page: 16 a player page, 17 a franchise
  page only; 29 found nothing. Many current players (Jayden Daniels, Malik Nabers, Bijan Robinson, Ladd
  McConkey) have no page in the 8,659-page corpus. A wrong-page boost is possible: it puts the wrong page's
  chunks first. The dev gain from hybrid_page therefore overstates what scripts will see. Notebook 05's cell on
  page-boost generalization should cite these numbers; it will be updated after the owner's local notebook work
  is committed. Latency: arms were timed in separate runs under different load, and hybrid_page reuses cached
  hybrid work, so it can look faster than hybrid in the latency chart.
  Cost: Gemini calls bm25 319, hybrid 295, hybrid_page 319, hybrid_rerank 318, bge-base 294 (about 2.7M tokens across the
  five Gemini runs, 2,677,923 from the leaderboard; the owner approved the Gemini paid tier for Stage 5 after
  the free quota ran out); llama local. BM25 index 37.7 s to build, 111 MB. bge-base embedding
  14,175 s (11.5 chunks/s), 502 MB, searched from the shards with numpy (no second Chroma store). Reranker about
  12 s per claim. Nothing pruned: the reranker model (1.1 GB) is still in cache/huggingface. Kept: the bge-small vector store and
  shards (baseline, chunk text), both embedding models, bm25, rerank scores. Predictions files are not committed
  (replies quote article text). Code change outside retrieval: Ollama requests cap num_predict at 1024 after one
  llama answer looped past the 300 s timeout. New dependency: bm25s==0.3.17.
- D17 Stage 5b library gap (2026-12-17), dev and script_holdout only; test.jsonl untouched (sha256 ee0604ea1f402a532eb3dca7ed9805bafa35bd8a47f9411c2557b0f61e4b8f79). Corpus v2 adds pages, drops none (all 8,659 v1 page ids kept; v1 manifest copied to data/manifest_v1.json, SPORTS_RAG_CORPUS=v1 selects it, notebooks 00 and 05 are unedited and need that variable if re-run).
  Sources and as-of: English Wikipedia live revisions pulled 2026-12-17 04:19 to 05:38 UTC (as-of 2026-12-17; every record keeps revision_id and pulled_at). Names: nflverse rosters 2025 and 2026 plus draft picks 2024 to 2026 (3,836 unique players). Resolution: exact title, "(American football)" and position titles, then search; a candidate needs a football category, a birth year within one year of nflverse (nflverse is off by one year for some players, tagged birth_year_off_by_one), and an infobox NFL team or position. Search hits must also pass a name check (same last name and first letter); the first pull skipped it and matched the wrong person for 100+ names, so the pull was redone. Result: 717 matched v1 pages, 2,789 new pages resolved, 330 unresolved (280 name mismatch, 50 birth year mismatch; listed with reasons in data/corpus_v2_resolution.csv, names and ids only). 30 resolved rows were eyeballed; the 8 rows whose title differs from the roster name are redirects (nicknames). Context pages: 2024 NFL draft plus 2 list pages added; the 2025 and 2026 team-season, season and other probes were already in v1 or do not exist (4 missing, logged in complete_v2.json).
  Counts v1 to v2: pages 8,659 to 11,446 (new 2,787); players 6,000 to 8,784, list 266 to 269; era 2015+ 1,919 to 4,697 (others +3 to +6); fame high 2,000 to 4,131, mid 2,000 to 2,602, low 2,000 to 2,051. New players are tagged with the v1 tercile cut points (12 month views >= 8,122 high, >= 1,500 mid, no data low), so v1 tiers did not move; the new players skew high because they are current, so compare within era. Words 20.96M to 24.17M. nflverse refreshed 2026-12-17 through week 14 (was 13); 1999 to 2025 rows differ only in EPA, share, 2001-02 defensive columns and two 2001 team labels, and no claim cell changed.
  Indexes: chunker unchanged (D15 config 154f53317fb6), 162,634 to 192,880 chunks. Embedding cache is keyed by sha256 of model name plus chunk text (cache/embeddings/by_hash, 607 MB, v1 vectors imported); the v2 run reused 163,580 chunks and encoded 29,300 in 1,699 s (17.3 chunks/s) after earlier partial runs, against about 16,800 s for a full pass at the v1 rate (11.5 chunks/s), so about 4 hours saved. BM25 rebuilt (127 MB). bge-small vectors and the Chroma store stay at v1 (no longer the default); asking for them under v2 raises an error.
  Matcher v2 (src/rag/names.py; hybrid.TitleMatcher stays as the frozen v1): aliases = full title, title without disambiguator, Jr/III variants kept distinct, initials, quoted nicknames from the infobox or first sentence (single-word ones only if not a given name, last name, common word or franchise word); last name alone = capitalized token, matched only if exactly one active (2025 or 2026 roster) player has it and no season or team cue contradicts, or if team, position and season cues leave exactly one player; fuzzy = rapidfuzz 3.14.7 ratio over 2 to 3 word windows, cutoff 86, same first letter, length >= 8, margin >= 6 over the next page, never on initial-only windows. Thresholds were set before any eval. After the first variant run two bugs were fixed (a quoted given name such as "Randy" acted as a nickname for every Randy; one-letter initials were fuzzy matched), so the variant numbers below are from the fixed code and are slightly optimistic. The matcher reads claim text only (_check_text; tests include a gold-field guard).
  Detection, v1 matcher on v1 corpus to v2 matcher on v2 corpus. Variant set data/evals/name_variants_dev.jsonl (60 dev claims x 3 variants, code-made, seed 20261209, sha256 08a4f6260fca830c3a4eafccc83d0488b41a5f565cb95eff556018f22bc2b9af). script_holdout gold pages are hand-listed in data/evals/script_holdout_name_gold.csv from claim text (59 claims name a page). dev: detected 320 to 320, gold page 186/186 both, wrong page 0 both. Variants (n=180): detected 48 (27%) to 148 (82%), gold page 0 to 127 (71%), detected without the gold page 48 (all franchise pages) to 21 (19 franchise or context pages only, 2 wrong players). By type for v2: last name 35/60 gold, misspelling 58/60, nickname or initial 34/60; the rest return no match by design. script_holdout (n=62): detected 33 to 59, gold page 33/33 to 59/59, wrong page 0 to 0. The 2 x 2 split (matcher x corpus) is in runs/05b_library_gap/artifacts/name_detection.csv: the library alone lifts holdout detection 33 to 59 with the v1 matcher; the new matcher alone lifts variants 48 to 148 but on the v1 corpus adds 3 wrong holdout pages that vanish once the players exist.
  Retrieval (hybrid_page, bge-base, v2 corpus, 186 evidence claims): dev recall@1/5/20 0.618/0.935/0.995, MRR 0.760 (D16 0.618/0.941/0.995/0.762; recall@5 down 0.006, inside the 0.01 bar; the v1 and v2 matchers give identical dev numbers because dev names are exact). Name variants (n=180) recall@1/5/20, MRR: v2 matcher 0.494/0.761/0.878/0.615, v1 matcher 0.306/0.506/0.706/0.409, plain hybrid (no page boost) 0.506/0.761/0.944/0.629. So the new matcher fixes the v1 boost but on variants it only ties plain hybrid at recall@5 and is worse at recall@20, because franchise-only detections push team chunks ahead of the player; not tuned here.
  Not-found recheck (read-only, data/evals/not_found_recheck_v2.csv): 4 flags. train c0e59c53eb257 and c9945ed019a63 and test cebbf222b4491 are coincidental number matches against season rows (the claims name a game week or a tackle stat nflverse does not hold); labels unchanged. script_holdout c073f6d43ac03 (Keenan Allen signed with the Colts on August 19, 2026) is stated on his new page, so its not_found label is stale; script_holdout is not edited and Gemini answered supported. test flag recorded only, test.jsonl unedited. No train or dev label changed.
  Gemini (gemini-3.5-flash-lite, hybrid_page bge-base v2, arm hybrid_page_bge-base_v2): dev n=320 macro F1 0.799 (D16 0.796), accuracy 0.834 (0.831), recall supported/contradicted/not_found 0.816/0.806/1.00, precision 0.975/1.00/0.444; 79 fresh calls, 527,098 tokens in the leaderboard row. script_holdout n=62 macro F1 0.498, accuracy 0.726 against the Stage 3 closed-book 0.376; recall 0.594/0.000/0.929, precision 0.905/0.000/0.667 (only 2 contradicted claims); 62 fresh calls, 107,603 tokens; excluding the stale Allen claim macro F1 0.506. No v1-corpus RAG run exists for script_holdout, so that row is compared with closed-book only. No llama run.
  Caveats: dev is also where the arm and variants come from, so dev numbers are optimistic; script_holdout labels are mostly claude_proposed (D13); 330 roster names have no page (mostly practice squad and rookies without articles), so some current players are still missing; the hand-made holdout name gold has one annotator (Haiku, spot-checked by me).
- D17 amendment, Amended 2026-12-17 (Stage 5b close-out; test.jsonl and script_holdout files untouched, test sha256 unchanged). Fixes: (1) hybrid_page boosts player pages only; a claim whose matches are all franchise, team-season, season or list pages gets the plain hybrid order (records keep matched_page_ids and add boosted_page_ids). The "duplicated fused line" in the brief did not exist in hybrid_page. (2) Pages that share an exact name or nickname alias resolve to one page: pages whose team, position or season fits the claim (a missing profile is not a veto, a positive fit ranks higher), then the higher fame tier, then the v1 page, else no match; fuzzy matching treats same-name pages (suffix ignored) as one candidate for the margin test, so "Justin Jeffersen" now finds the receiver. 105 alias keys point at several player pages (103 distinct page groups; 38 mix v1 and new pages, 6 are new-only, 61 are v1-only; the brief expected 25, which I could not reproduce). With no claim context they resolve 60 by fame, 17 by v1 page, 28 to none (for example Byron Young LB and DL, both new, both high; Marvin Harrison and Jr., both v1 and high). The full list is runs/05b_library_gap/artifacts/homonym_collisions.csv. (3) Last-name-only matches skip LAST_NAME_STOP (the common words already excluded plus hall, fame, field, house, rice, strong and a few more), so "Pro Football Hall of Fame" no longer reaches John Hall; a full name still matches. (4) Eval builders pass active_ids and v1 ids. New set data/evals/name_variants_current_dev.jsonl: 40 last-name-only variants of dev claims about 2015+ players, seed 20261209, sha256 493ee3142b6b8cdf7ad752b582d9765ddada0a67155aba630f238501219bfa4e. Gold chooses which claims to rewrite and never reaches the matcher. (5) Recheck number rule: the claim's season is not required in the sentence and the page's own name words are not counted among the claim's words; matching stays scoped to pages the matcher names. (6) Per-claim variant retrieval ranks are saved as name_variant_ranks_*.csv and name_variant_current_ranks_*.csv in runs/05b_library_gap/artifacts. MATCHER_VERSION 3; leaderboard arm hybrid_page_bge-base_v2b.
  New numbers, v2 matcher on v2 corpus (before in brackets). Detection: dev 320/320, wrong 0; script_holdout detected 59/62, gold 59/59, wrong 0; variants (n=180) detected 144 (148), gold page 125 (127), wrong page 19 (21), all 19 franchise or context pages (2 wrong players before, 0 now); current-player last names (n=40) detected 32, gold page 22 (55%), wrong page 10 (31% of detected: 8 team only, 2 wrong players), v1 matcher 18 detected and 0 gold. Retrieval, hybrid_page bge-base v2: dev recall@1/5/20 0.618/0.935/0.995, MRR 0.760 (same as before the fixes; recall@5 0.006 under D16, inside the 0.01 bar). Variants recall@1/5/20, MRR: fixed boost 0.589/0.872/0.983/0.715 (before fixes 0.494/0.761/0.878/0.615), plain hybrid 0.506/0.761/0.944/0.629, v1 boost 0.306/0.506/0.706/0.409, so the fixed boost now beats plain hybrid at every k (the team-only fix is what moved it; the earlier "only ties plain" no longer holds). Current-player last names (n=40): fixed boost 0.625/0.875/0.925/0.732, plain 0.625/0.900/0.925/0.741, v1 boost 0.250/0.450/0.475/0.336: even with plain (one claim at recall@5), not a gain. Gemini (gemini-3.5-flash-lite, arm hybrid_page_bge-base_v2b): top 5 changed for 57 dev claims and 14 script_holdout claims, so only those were asked afresh (57 and 14 calls, the rest cached). Dev n=320 macro F1 0.808 (0.799 before the fixes, D16 0.796), accuracy 0.844, 516,886 tokens in the leaderboard row (about 92k of them fresh); script_holdout n=62 macro F1 0.498, accuracy 0.726, unchanged, 104,407 tokens (about 24k fresh). Token split is the row total scaled by the fresh share, not a billing figure.
  Not-found recheck rerun (all four splits, read-only): 5 flags. The 4 earlier ones stand (train c0e59c53eb257 and c9945ed019a63, test cebbf222b4491 are coincidental number matches; script_holdout c073f6d43ac03 Allen is real) and the looser rule adds script_holdout c03be33596b98 (Bijan Robinson, 2,298 scrimmage yards, 12th most all time, stated on his page with no season in the sentence). Stale script_holdout labels: Allen c073f6d43ac03 and Bijan c03be33596b98 are both labeled not_found and are supported by new pages; Gemini said supported on both. Headline holdout numbers are reported with and without them: macro F1 0.498 (n=62) and 0.515 with accuracy 0.750 (n=60, both excluded); the earlier 0.506 excluded Allen only. No label file was edited.
  Embedding time saved: cache/embeddings/.../stats.json for the v2 index records encode_seconds 1,699 for 29,300 new chunks (17.26 chunks/s, measured) and reused_estimated_seconds_saved 9,479 s, about 2.6 h. That figure is 163,580 reused chunks divided by the measured v2 encode rate, an estimate of the work skipped, not a timed run. The "about 4 hours" above applied the slower v1 rate (11.5 chunks/s) to a whole 192,880-chunk pass (16,800 s); the v1 rate was lower, so that overstated the saving. Use 2.6 h.
  Unresolved roster rows with a same-name page in the corpus: 16 of the 330, listed as possible birth-year or spelling false negatives and not fixed: Mike Williams WR LAC (the corpus holds only an OL and a 1957 end), Tony Brown DB CLE, Michael Jackson DB CAR, Mitchell Fraboni LS DEN, Zach Thomas OL TEN, Mike Morris DL SEA, Chris Smith DL TEN, Mike Edwards OL BUF, Ron Stone Jr. LB DEN, John Williams OL GB, Marshall Lang TE MIN, Kayron Lynch-Adams RB CAR (page Kay'Ron Lynch-Adams), Gavin Gerhardt OL HOU, Devonta Smith DB CAR, Jack Velling TE ATL, Joshua Pitsenberger RB HOU. Mike Williams (the Chargers WR, gsis 00-0033536) has no page in the corpus: the resolver rejected the same-name candidates on birth year, and no Wikipedia fetch was made here.
- D18 (2026-12-17) Stage 6: harness, citation metrics, judge, gate. **Harness** `python -m src.harness run --config configs/harness/default.yaml --split dev|script_holdout|name_variants_dev`, cache-only by default (`--allow-fresh` to call a model), run folder `runs/harness/<split>-<config_hash>/` (ids only), leaderboard stage `06_harness`. Reproduces the 5b default from cache with 0 fresh calls: dev n=320 macro F1 0.8078, accuracy 0.8438, recall@1/5/20 0.6183/0.9355/0.9946, MRR 0.7603; script_holdout n=62 macro F1 0.4977. **Llama deviation:** llama had no replies on the v2b top-5 (198 of 320 cached, 0 of 62 holdout), so Joseph approved 122 local Ollama calls (178,887 tokens, 307 s, no API cost); llama dev macro F1 0.5575, accuracy 0.6156 (leaderboard hash df77437d8ad2). **Citation metrics, dev, 186 claims with Wikipedia gold** (a tolerant parser also splits llama's `[a] [b]`; `pipeline.parse_cites` is unchanged): Gemini validity 1.00, precision 0.680 (250 cites), recall 0.960, right for the right reason 0.887 vs accuracy 0.936 on the same claims, uncited verdicts 0. Llama validity 0.984, precision 0.376, recall 0.868, right for the right reason 0.624 vs accuracy 0.731, uncited 1. script_holdout has no Wikipedia gold, so no citation precision there. **Judge:** `configs/prompts/judge_v1.txt` (never revised), judge model `gemini-3.1-pro-preview` (picked from the key's model list as stronger than flash-lite; not the model being judged), llama3.2:3b as the comparison judge. Calibration `data/evals/judge_calibration_dev.jsonl`, 150 items (75 positives, 25 wrong verdict with gold cited, 25 cites without gold, 25 same-page swaps), sha256 87522c98da206789efe01735bdd38e785ffc1170fd66e1627245b61135791280, chunk ids only. **Result: bar MISSED.** Gemini judge on 149 of 150 items (the daily quota ran out before the last one): kappa 0.745 (bar 0.6 ok), precision on justified 0.798 (bar 0.9 missed), recall on justified 1.00, not_justified precision 1.00 and recall 0.743, unclear rate 0, confusion [[75,0,0],[19,55,0]]; all 19 errors are unjustified items called justified (10 cites-without-gold, 9 swaps). Llama judge says justified for every item (kappa 0, after a parser fix for its bare-label replies). Many of the 19 look like the cited non-gold chunk states the fact in other words, so the strict truth (gold-sentence containment) is part of the miss. **Not run:** the script_holdout spot check (judge failed the bar, so it is not used), the Gemini-judge self-preference run (160 calls blocked by the daily quota), any prompt revision. Llama-judge self-preference on 80 paired claims is uninformative because it always says justified (100% vs code truth 95% for Gemini answers, 71% for llama answers). **Gate:** `pytest -m regression` on a frozen 60-claim dev subset (`configs/harness/regression_dev60.json`, seed 20261209; 42 with gold): a retrieval test (live local retrieval, recall@5) and a cached-reply test (macro F1, citation precision, skips if any reply is missing, never calls an API). Baseline `configs/harness/baseline.json`: macro F1 0.868, recall@5 0.929, citation precision 0.691; tolerances 0.03, 0.03, 0.05 (about two claim flips at n=60). Update with `python -m src.harness baseline --update --reason TEXT` plus a DECISIONS line. **CI:** `.github/workflows/tests.yml` runs unit tests only (`-m "not slow and not regression"`); the gate needs the gitignored corpus and replies (D5), so it runs locally. Not pushed; one existing test (`test_team_names_follow_the_season`) now skips when the pages are absent. **Tokens:** Gemini judge about 150 calls, roughly 0.35M tokens (3 calls measured at 6,840 tokens), 0 fresh Gemini answer calls. **Caveats:** calibration comes from dev predictions plus constructed negatives, so it is not real-world agreement; truth is a proxy that undercounts valid cites; the negatives lean on llama answers (41 of 150 items are llama, 109 Gemini).
