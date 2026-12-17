# Stage 5b brief: close the library gap (corpus v2 + name matching)

You are the build session for Stage 5b of `sports_rag`. The project lead, another Claude session, reviews your work, and Joseph signs off. Joseph learns by running a guided-lab notebook himself, so build it as a lab.

## Why
The fact-checker's real job is checking Joseph's AI-written TikTok scripts, which are mostly about **current** players. The Stage 5 review found two problems:
- **The library is missing them.** On the 62 claims in `script_holdout.jsonl`, page detection hit a player page for only 16. Another 17 hit a franchise page only, and 29 found nothing. Jayden Daniels, Malik Nabers, Bijan Robinson and Ladd McConkey have no page among the 8,659.
- **Name matching is brittle.** On dev claims rewritten to use a last name only, a misspelling or "the player", detection fell to 3 of 20, and the gold page was found 0 of 20 times. The 3 detections were the wrong pages.

## Ground rules
- Repo: `C:\Users\josep\Desktop\random_stuff\cowork_OS\sports_rag`. Read `README.md`, `DECISIONS.md` (D1-D16), `src/corpus/wikipedia.py`, `configs/corpus.yaml`, `src/rag/hybrid.py` (`TitleMatcher`, `Retriever`) and `src/rag/embed.py` first.
- Always use `.venv/Scripts/python`. Never push; commit locally once tests pass.
- Follow the AGENTS.md rules: code comments explain why only, no em or en dashes, notebook cells take under 8 minutes, and long jobs run as resumable background scripts. Put scratch in `%TEMP%\cowork_OS\sports_rag\`.
- Use skills `cowork-debugging-playbook` and `cowork-failure-archaeology`. Use Sonnet subagents for corpus and matching logic and Haiku for routine scripting.
- Never commit raw pages, article text, caches, `.env` or the contact email. The Wikipedia User-Agent keeps reading `WIKI_CONTACT` from `.env`, and the existing `Client` keeps its rate limit (`min_interval_s`).
- **Do not edit** `data/evals/test.jsonl` (sha256 `ee0604ea1f402a532eb3dca7ed9805bafa35bd8a47f9411c2557b0f61e4b8f79`). Don't touch `notebooks/00_lab_foundations.ipynb` or `notebooks/05_retrieval.ipynb`, because Joseph has local work in them.
- The default pipeline stays `hybrid_page` with bge-base (D16), and `rag_v1.txt` stays unchanged.
- Gemini paid tier is approved. Keep runs to the ones listed below.

## Part 1: corpus v2 (add pages, never drop v1 pages)
1. **Active players:** every player on a 2025 or 2026 nflverse roster (`nflreadpy` rosters) who has an English Wikipedia page. Resolve names to pages via search plus a check that the infobox shows an NFL team or position. Log every name that fails to resolve, with its reason, in a committed CSV (names and ids only, no text).
2. **Recent rookies:** draft classes 2024-2026, through the draft pages already in the corpus or nflverse draft picks, resolved the same way.
3. **Current context pages:** 2025 and 2026 team-season pages for all 32 teams if any are missing, plus the 2025 and 2026 NFL season, draft and free-agency or transaction list pages where they exist.
4. **Tagging:** reuse the v1 rules (`article_type`, era, `source_tier` 3). Fame tier: tag new players with v1's pageview cut points, so v1 pages keep their tiers. Record that in the decision log.
5. **Pages as of one date:** every new page records its `revision_id` and fetch time. Pick one as-of date and record it.
6. **Manifest:** a new `corpus_version`, with `data/manifest.json` updated. Report v1 vs v2 counts by type, era and fame.
7. **Stats:** refresh nflverse through the latest completed week (`src/corpus/nflverse.py`), and record the week.

## Part 2: indexes, updated without redoing everything
- **Embedding cache:** today the cache is keyed per `corpus_version`, so a new version would force a full re-embed (about 4 hours for bge-base). Change it so a chunk whose text is unchanged reuses its stored vector, keyed by a hash of the chunk text plus the model name. Only new or changed chunks get embedded. Add a test proving that reuse works.
- **Indexes:** re-chunk with the D15 config and embed only the new chunks with **bge-base**, in the background. Rebuild BM25, which takes under a minute. bge-small and Chroma don't need updating, since they're no longer the default. Say so in the decision log.

## Part 3: name matching that survives real scripts
Upgrade `TitleMatcher` (or add `src/rag/names.py` that it calls) to:
- **Aliases:** full title; the title minus disambiguators like "(American football)"; "Jr." and "III" variants; initials (already handled); and common nicknames taken from the page's infobox or its first sentence (for example "T. J.", or "Megatron" when the text gives it).
- **Last name alone:** count it as a match only when it's unique among active players, or when a team, position or season in the claim narrows it to one player. Otherwise return no match. A wrong-page boost is worse than none.
- **Misspellings:** fuzzy matching with `rapidfuzz` (pinned version) at a strict threshold. Accept a fuzzy match only when the best score beats the second-best by a clear margin.
- **Output:** the matched page ids, plus which rule matched each one, for diagnostics.
- **Guard:** the matcher reads claim text only. Keep the `_check_text` guard and add a test that it never reads gold fields.

## Part 4: evaluation (dev and script_holdout only; never score test)
1. **Name-variant set** `data/evals/name_variants_dev.jsonl`: generate this from dev evidence claims by code, not by an LLM. Make 3 variants of each of 60 claims: last name only, one-letter misspelling, and nickname or initials where one exists. Gold stays the same. Commit it, and record its sha256.
2. **Detection metrics,** v1 matcher vs v2 matcher:
   - detection rate and gold-page match on dev, the name-variant set and script_holdout
   - the wrong-page rate (a page was detected but it isn't the gold page)
3. **Retrieval:** recall@1/5/20 and MRR for `hybrid_page` bge-base on the v2 corpus, for dev and the name-variant set. Dev must not drop more than 0.01 below D16 (recall@5 .941). If it does, find out why before going on.
4. **Not-found recheck:** adding pages can make an old not_found claim findable. Check every not_found claim in train, dev, script_holdout **and test** against v2 pages with an exact-fact check (string, number or stat match), and do it read-only. List the claims flagged. Fix train and dev labels only, and record each change. For test, record the flags in the decision log and **don't edit the file**. The lead and Joseph will decide what to do about test.
5. **Gemini runs (paid tier OK):** run `hybrid_page` bge-base on the v2 corpus once on dev and once on script_holdout. Report macro F1, accuracy and per-label recall and precision next to D16 and the Stage 3 closed-book script_holdout row (0.376). Don't run llama.
6. **Leaderboard:** add rows with `arm` set to `hybrid_page_bge-base_v2`.

## Notebook `notebooks/05b_library_gap.ipynb`: a guided lab, in the style of 00 and 05
- **Speed:** heavy work is precomputed, and the notebook runs in under 3 minutes.
- **Sections:**
  1. why the gap matters, using the 16/62 numbers
  2. what was added (v1 vs v2 counts chart)
  3. how a name becomes a page: aliases, the last-name rule and fuzzy matching, walked through by hand on 3 claims
  4. 🔮 Predict: will a misspelled "Ja'Marr Chase" match?
  5. 🧪 Try it: type any name or claim and see the matcher's answer and the rule it used
  6. results: detection before vs after on the three sets, with a wrong-page rate chart
  7. retrieval and Gemini results
  8. the not-found recheck
  9. a "so what" for Joseph's scripts
- **Extras:** a code tour of the changed files; Check-yourself questions after each section.
- **Public repo:** if any cell prints article text, commit with outputs cleared and add a top note saying so. Execute a copy in scratch, and open every chart PNG to confirm it's readable.

## Records and tests
- **D17:** sources and as-of date, v2 counts, unresolved names, cache reuse savings, matcher rules and thresholds, all metrics, not-found flags (including test), Gemini tokens, and caveats.
- **Tests:**
  - alias generation
  - the ambiguous last name returning no match
  - the fuzzy margin rule
  - the gold-field guard
  - embedding reuse by chunk hash
  - name-variant generation being deterministic
  - the test hash check still passing
- **Dependencies:** pin any new ones in `requirements.txt`.
- **Commits:** one per part, or a single commit: `Stage 5b: corpus v2, name matching, name-variant eval`.

## Report back (under 400 words)
- v1 vs v2 page counts
- unresolved names
- embed time saved
- detection before and after on all three sets, with wrong-page rates
- dev recall@5 against .941
- Gemini dev and script_holdout results
- not-found flags (train/dev fixed, test flagged)
- runtimes and cache sizes
- commit shas
- anything skipped or unverified
