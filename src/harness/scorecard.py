"""The short markdown scorecard for one run."""

from src.evals.core import LABELS


def _fmt(value):
    return "n/a" if value in (None, "") else f"{value:.4f}" if isinstance(value, float) else str(value)


def _table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in rows]


def render(result):
    """Markdown for a result dict (the same one written to metrics.json). Ids and numbers only."""
    cfg = result["config"]
    lines = [f"# Scorecard: {result['split']} ({result['config_hash']})", "",
             f"- arm: {result['arm']}, retrieval source: {result['retrieval_source']}, corpus {cfg['corpus']}",
             f"- model: {result['provider']} / {result['model'] or 'retrieval only'}, claims: {result['n']}",
             f"- fresh model calls: {result['fresh_calls']}, fresh tokens: {result['fresh_tokens']}", ""]
    if result.get("classification"):
        overall = result["classification"]["overall"]
        lines += ["## Headline", ""]
        lines += _table(["n", "macro F1", "accuracy", *(f"recall {label}" for label in LABELS)],
                        [[overall["n"], overall["macro_f1"], overall["accuracy"],
                          *(overall[f"recall_{label}"] for label in LABELS)]])
        lines.append("")
    if result.get("retrieval"):
        lines += ["## Retrieval (eligible claims)", ""]
        lines += _table(["group", "value", "n", "recall@1", "recall@5", "recall@20", "MRR"],
                        [row for row in result["retrieval"] if row[0] in ("overall", "source_type")])
        lines.append("")
    if result.get("citations"):
        lines += ["## Citations", ""]
        keys = ["n_claims", "validity_claim", "validity_cite", "n_eligible", "precision", "recall",
                "right_for_right_reason", "accuracy_eligible", "accuracy_all", "uncited_verdicts"]
        lines += _table(["group", *keys], [[group, *(found[k] for k in keys)]
                                           for group, found in result["citations"].items()])
        lines.append("")
        if "precision_v2" in result["citations"]["overall"]:
            keys_v2 = ["precision_v2", "recall_v2", "right_for_right_reason_v2"]
            lines += ["Evidence rule v2 (a cited chunk counts when it states the fact in any wording):", ""]
            lines += _table(["group", *keys_v2], [[group, *(found.get(k) for k in keys_v2)]
                                                  for group, found in result["citations"].items()])
            lines.append("")
        overall = result["citations"]["overall"]
        lines.append(f"Cites parsed: {overall['n_cites']} tolerant, {overall['n_cites_strict']} by the pipeline parser.")
    if result.get("stat"):
        lines += ["", "## Stat tool", ""]
        lines += _table(["measure", "value"], [[key, value] for key, value in result["stat"].items()])
    return "\n".join(lines) + "\n"
