"""Judge scores: agreement with the code truth, the pass bar, self-preference and holdout disagreements.

Plain functions on lists of strings. "unclear" and a judgment that could not be read both count as
not_justified when the judgment is collapsed to a binary call.
"""

from sklearn.metrics import cohen_kappa_score

JUDGMENTS = ("justified", "not_justified", "unclear")
TRUTHS = ("justified", "not_justified")
KAPPA_BAR = 0.6
PRECISION_BAR = 0.9


def _call(judgment):
    return judgment if judgment in JUDGMENTS else "unclear"


def _binary(values):
    return [int(v == "justified") for v in values]


def kappa(truth, judgments):
    """Cohen's kappa on the binary collapse (unclear counts as not_justified)."""
    return float(cohen_kappa_score(_binary(truth), _binary(judgments), labels=[0, 1]))


def confusion(truth, judgments):
    """2x3 counts: rows are truth justified, not_justified; columns are justified, not_justified, unclear."""
    table = [[0] * len(JUDGMENTS) for _ in TRUTHS]
    for t, j in zip(truth, judgments, strict=True):
        table[TRUTHS.index(t)][JUDGMENTS.index(_call(j))] += 1
    return table


def _ratio(part, whole):
    return part / whole if whole else None


def class_scores(table):
    """Precision and recall for each truth class, from a confusion() table.

    Precision of a class is its share of all judgments of that class; unclear is never a hit for either class.
    """
    out = {}
    for row, name in enumerate(TRUTHS):
        called = sum(line[row] for line in table)
        out[name] = {"precision": _ratio(table[row][row], called),
                     "recall": _ratio(table[row][row], sum(table[row]))}
    return out


def summary(truth, judgments):
    """Every calibration number in one dict."""
    table = confusion(truth, judgments)
    n = len(truth)
    classes = class_scores(table)
    agree = sum(t == _call(j) for t, j in zip(truth, judgments, strict=True))
    found = {"n": n, "kappa": kappa(truth, judgments), "confusion": table, "classes": classes,
             "unclear_rate": _ratio(sum(line[2] for line in table), n), "agreement": _ratio(agree, n)}
    found["bar"] = bar_check(found["kappa"], classes["justified"]["precision"])
    return found


def bar_check(kappa_value, precision_justified):
    """The judge passes when kappa >= 0.6 and precision on justified >= 0.9."""
    kappa_ok = kappa_value == kappa_value and kappa_value >= KAPPA_BAR
    precision_ok = precision_justified is not None and precision_justified >= PRECISION_BAR
    return {"kappa_ok": bool(kappa_ok), "precision_ok": bool(precision_ok), "passes": bool(kappa_ok and precision_ok)}


def self_preference(rows):
    """Per answer model: how often the judge calls its answers justified against how often code does.

    rows have answer_provider, truth and judgment. gap is judge rate minus code rate, so a positive gap
    means the judge is kinder to that model's answers than the evidence check is.
    """
    out = []
    for name in sorted({r["answer_provider"] for r in rows}):
        mine = [r for r in rows if r["answer_provider"] == name]
        judge = sum(r["judgment"] == "justified" for r in mine) / len(mine)
        code = sum(r["truth"] == "justified" for r in mine) / len(mine)
        out.append({"answer_provider": name, "n": len(mine), "judge_justified_rate": judge,
                    "code_justified_rate": code, "gap": judge - code})
    return out


def holdout_disagreements(rows):
    """Holdout rows where the judge and the reference label disagree about whether the verdict was right.

    rows have claim_id, label, verdict and judgment. A verdict that matches the label should be called
    justified; a mismatch should not. Ids, label, verdict and judgment only.
    """
    out = []
    for r in rows:
        if (r["verdict"] == r["label"]) != (r["judgment"] == "justified"):
            out.append({k: r[k] for k in ("claim_id", "label", "verdict", "judgment")})
    return sorted(out, key=lambda r: r["claim_id"])


def by_source(rows):
    """Agreement with the truth for each answer provider's items: n, agreement, and the justified-class scores.

    rows have answer_provider, truth and judgment.
    """
    out = []
    for name in sorted({r["answer_provider"] for r in rows}):
        mine = [r for r in rows if r["answer_provider"] == name]
        table = confusion([r["truth"] for r in mine], [r["judgment"] for r in mine])
        classes = class_scores(table)
        agree = sum(r["truth"] == _call(r["judgment"]) for r in mine)
        out.append({"answer_provider": name, "n": len(mine), "agreement": agree / len(mine), "confusion": table,
                    "justified_precision": classes["justified"]["precision"],
                    "justified_recall": classes["justified"]["recall"],
                    "not_justified_precision": classes["not_justified"]["precision"],
                    "not_justified_recall": classes["not_justified"]["recall"]})
    return out
