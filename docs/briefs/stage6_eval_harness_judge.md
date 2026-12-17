# Stage 6 brief: eval harness, citation checks, and an LLM judge

You are the build session for Stage 6 of `sports_rag`. The project lead, another Claude session, reviews your work, and Joseph signs off. Joseph learns by running a guided-lab notebook, so build it as a lab.

## Why
Up to now, each stage scored itself with its own scripts. That has three gaps:
1. **No single, repeatable scorecard.** Every stage wrote its own run code. A change to the prompt, matcher or index can't be checked against the last known-good result with one command.
2. **"Right answer" is not "right reason".** We score the verdict label only. A correct verdict can cite the wrong passage, or none. For a fact-checker that shows you its sources, the citation is half the product.
3. **No way to label new claims at scale.** Joseph doesn't hand-label. New real script claims arrive every week, so we need an automatic grader (an "LLM judge") whose agreement with known labels has been measured before we trust it.

## Ground rules
- Repo: `C:\Users\josep\Desktop\random_stuff\cowork_OS\sports_rag`. Read `README.md`, `DECISIONS.md` (D1-D17), `src/rag/run.py`, `src/evals/run.py`, `src/runs.py`, `src/rag/metrics.py` and `configs/prompts/rag_v1.txt`.
- Always use `.venv/Scripts/python`. Never push. Commit locally once tests pass.
- Follow the AGENTS.md rules: code comments explain why only, no em or en dashes, notebook cells take under 8 minutes, and heavy work is precomputed. Put scratch in `%TEMP%\cowork_OS\sports_rag\`.
- Use skills `cowork-change-control` (a regression gate is change control), `cowork-debugging-playbook` and `cowork-failure-archaeology`. Use Sonnet subagents for harness and judge logic and Haiku for routine scripting.
- **Never score or read `data/evals/test.jsonl`** (sha256 `ee0604ea1f402a532eb3dca7ed9805bafa35bd8a47f9411c2557b0f61e4b8f79`). It's scored once, at the end of Phase 1.
- Don't change the default pipeline (`hybrid_page` bge-base on the v2 corpus, with the 5b fixes) or `rag_v1.txt`. This stage measures; it doesn't tune.
- Gemini paid tier is approved, but keep calls to what's listed. Reuse cached replies wherever the cache key matches.
- Don't touch notebooks 00, 05 or 05b.

## Part 1: one harness, one command
- **CLI:** `python -m src.harness run --config configs/harness/default.yaml --split {dev,script_holdout,name_variants...}`. The config names the corpus version, retriever arm, embed model, k values, prompt file, provider and model, and which metric groups to compute.
- **Reuse, don't rewrite:** wrap the existing retrieval, verdict and metric code (`src/rag/run.py`, `src/rag/metrics.py`, `src/evals/run.py`, `src/runs.py`). Delete nothing that older notebooks need.
- **Outputs:**
  - one leaderboard row (with `arm` and `config_hash`)
  - one `runs/harness/<run_id>/` folder holding the metrics JSON and per-claim records (ids, labels, ranks, cited ids; no article text)
  - a short markdown scorecard
- **Reproducible:** reproduce the current default's dev numbers from the 5b close-out (Gemini macro F1 0.808, recall@5 0.935) out of the cache, with zero fresh calls. That proves the harness is faithful.

## Part 2: citation metrics, no LLM needed
For each RAG prediction, using the `CITES:` line the model already returns:
- **Citation validity:** cited ids exist among the 5 shown chunks.
- **Citation precision:** the share of cited chunks that contain gold evidence, for claims that have Wikipedia gold.
- **Citation recall:** the share of claims with gold evidence in the top 5 where at least one cited chunk contains it.
- **Right for the right reason:** the verdict is correct and a cited chunk contains the gold. Report it next to plain accuracy.
- **Uncited verdicts:** a supported or contradicted verdict with `CITES: none`. Count them, since this should be near zero.

Report all of these for Gemini and llama on dev from the cached Stage 5b replies; don't make new calls. This is the first time we measure whether the sources a user would see are the right ones.

## Part 3: LLM judge
**What it judges:** given a claim, the 5 chunks shown, and a model's verdict, cites and reason, does the cited text actually justify the verdict? The judge returns `justified | not_justified | unclear`, plus one sentence of reasoning. Write the prompt in `configs/prompts/judge_v1.txt`.

**Calibrate before trusting it.** Build a calibration set by code from dev predictions, where we already know the answer:
- **Positives:** the verdict is correct and a cited chunk contains the gold sentence.
- **Negatives:**
  - the verdict is wrong while the gold is in the cited chunks
  - the cites point to chunks without the gold on a verdict that needs evidence
  - **synthetic swaps:** keep the verdict and reason, but replace the cited chunk with a same-page chunk that lacks the gold
- **Size:** about 150 items, balanced, sampled with a fixed seed, saved to `data/evals/judge_calibration_dev.jsonl` (no article text; chunk ids only), with its sha256 recorded.

**Judge model:** it must not be the model being judged, so as not to reward its own style.
- List the Gemini models available to the key, and pick a stronger one than `gemini-3.5-flash-lite` as the judge. Record the exact model id.
- Also run llama as a judge, for comparison.

**Report:**
- agreement with the calibration labels, Cohen's kappa, and a confusion matrix
- per-class precision and recall
- **self-preference check:** judge Gemini's answers and llama's answers on the same claims, and compare how often each is called justified against the calibration truth
- the `unclear` rate

**Bar:** kappa of 0.6 or more and precision on `justified` of 0.9 or more before the judge is used anywhere. If it misses, report it plainly and stop there. Don't tune the judge prompt more than once on calibration data, and if you do, record both versions.

**Spot check:** apply the judge to the 62 script_holdout predictions, where we have only claude-proposed labels. Show where the judge and the label disagree. Report this only, and change no labels.

## Part 4: regression gate (CI-ready, runs offline)
- **`pytest -m regression`:** replays a frozen 60-claim dev subset (fixed seed, mixed labels and source types) through the harness, using **cached replies only** (no network). It fails if macro F1, recall@5 or citation precision drops more than a stated tolerance below the recorded baseline in `configs/harness/baseline.json`.
- **No cache, no run:** if any cached reply is missing, the test is skipped with a clear message. It must never call an API.
- **Updating the baseline:** this is a deliberate, recorded step (`python -m src.harness baseline --update`, plus a line in DECISIONS). Write a GitHub Actions workflow file (`.github/workflows/tests.yml`) that runs the unit tests plus the regression gate, if the cache can be shipped small. Otherwise document why it's unit tests only. Don't push it; Joseph pushes.

## Notebook `notebooks/06_harness_judge.ipynb`: a guided lab
- **Speed:** precomputed, under 3 minutes.
- **Sections:**
  1. why one harness, then run the scorecard for the current default from the cache
  2. citations: 🔮 Predict how often Gemini cites the right passage when it's right, then check
  3. "right for the right reason" vs accuracy, with one example claim where the verdict is right but the cite is wrong (show ids and titles only)
  4. what an LLM judge is, and why it needs calibrating: walk through 3 calibration items by hand
  5. kappa explained with a 2x2 example worked by hand
  6. judge results and self-preference
  7. 🧪 Try it: break something on purpose (swap the prompt file to a stub, or drop k to 1) and watch the regression gate fail using cached-only replies, or a clearly marked simulated degradation
  8. "so what" for weekly script checking
- **Extras:** a code tour of the new files; Check-yourself questions per section.
- **Public repo:** commit with outputs cleared if any cell prints chunk or article text. Execute a copy in scratch and look at every chart PNG for readability.

## Records and tests
- **D18:** the harness design, citation metrics for both models, judge model id, calibration set hash, kappa and the confusion matrix, self-preference results, the gate tolerances and baseline, the CI decision, Gemini calls and tokens, and caveats (calibration comes from dev and constructed negatives, so it's not real-world agreement).
- **Tests:**
  - harness reproduces the cached dev numbers
  - citation metrics on hand-made cases
  - kappa against sklearn
  - calibration set generation is deterministic
  - the regression gate skips with no cache and fails on a simulated drop
  - the test hash check
- **Commit:** `Stage 6: eval harness, citation metrics, calibrated LLM judge, regression gate` (or one commit per part).

## Report back (under 400 words)
- harness reproduction (numbers, fresh calls = 0)
- citation metrics for both models
- judge model, kappa, precision on justified, and self-preference
- whether the judge passed the bar
- disagreements on script_holdout
- gate tolerances and the CI decision
- tokens, runtimes and commit shas
- anything skipped or unverified
