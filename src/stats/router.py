"""Decide whether a claim can be checked against the stat tables, and if so which tool call checks it.

A rules prefilter drops claims with nothing numeric in them, then one JSON model call names the tool and
its args. The reply is validated here; an invalid one is retried once with the error in the prompt.
"""

import json
import re
from pathlib import Path

from src import llm
from src.stats.tool import MAX_CONNECTION_SEASONS, MAX_SEASONS, TOOLS

PROMPT = llm.ROOT / "configs" / "prompts" / "router_v3.txt"
NUMERIC = re.compile(
    r"\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
    r"sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
    r"dozen|once|twice|half|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|"
    r"led|leads?|leading|leaders?|most|fewest|least|best|worst|top|bottom|rank\w*|highest|lowest|record)\b", re.I)
COMPARISONS = ("equals", "more_than", "less_than", "rank", "leader")

PARTIAL_SEASON = re.compile(r"\bweeks?\b|\bthrough\b|\bstart\b|\bso far\b|\bto date\b|"
                            r"\b(?:first|opening) (?:\w+ )?games?\b", re.I)
# llama3.2:3b sends season claims to player_game and team_record, and puts a stat's number in "week"
ONE_GAME = re.compile(
    r"\bweeks?\s+\w+|\b(?:against|versus|vs|facing|faced|opener|opening|debut|finale|night|thanksgiving|win|won|"
    r"loss|lost|victory|defeat\w*|beat\w*)\b|(?<!per )\bgame\b", re.I)
RECORD_CLAIM = re.compile(r"\b(?:win\w*|won|los\w+|record|tie[ds]?|undefeated|winless)\b|\b\d{1,2}\s*[-\u2013]\s*\d{1,2}\b",
                          re.I)
PLAYOFF_GAME = re.compile(
    r"\b(?:[AN]FC Championship|Super Bowl|wild[- ]card|divisional (?:round|playoff)|(?:playoff|postseason) game)\b",
    re.I)
OPENER = re.compile(r"\bopener\b|\bopening (?:game|day|night|week)\b|\bweek one\b", re.I)
TEXT_ARGS = ("player", "team", "stat", "opponent", "passer", "receiver")
WINDOW_ARGS = ("through_week", "weeks")
SEASON_LISTS = {"player_season": MAX_SEASONS, "connection": MAX_CONNECTION_SEASONS}
# llama3.2:3b writes these for an optional arg it does not need
BLANKS = ("", "null", "none")


class Invalid(ValueError):
    """A reply that does not follow the schema. The message goes back to the model."""


def prefilter(claim_text):
    """True when the claim has a number, ordinal or rank word, so it is worth a routing call."""
    return bool(NUMERIC.search(claim_text))


def build_prompt(claim_text, error=None, prompt_path=None):
    prompt = Path(prompt_path or PROMPT).read_text(encoding="utf-8").replace("{claim}", claim_text)
    if error:
        prompt += f"\nYour previous reply was invalid: {error}. Reply with one corrected JSON object.\n"
    return prompt


def _whole(name, value):
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise Invalid(f"args.{name} must be a whole number")
    return value


def _arg(tool, name, value):
    if name in TEXT_ARGS:
        if not isinstance(value, str) or not value.strip():
            raise Invalid(f"args.{name} must be a non-empty string")
        return value.strip()
    if name == "weeks":
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise Invalid("args.weeks must be [first week, last week]")
        first, last = _whole(name, value[0]), _whole(name, value[1])
        if not 1 <= first <= last:
            raise Invalid("args.weeks must be [first week, last week] with first not after last")
        return [first, last]
    if name == "season" and isinstance(value, list):
        if tool not in SEASON_LISTS or not 1 <= len(value) <= SEASON_LISTS[tool]:
            raise Invalid("args.season may be a list of years for player_season (up to 3) or connection only")
        return [_whole(name, v) for v in value]
    return _whole(name, value)


def _claimed_week(week, claim):
    if re.search(rf"\bweeks?\s+{re.escape(str(week))}\b", claim, re.I):
        return True
    return str(week) == "1" and bool(OPENER.search(claim))


def _fit_to_claim(tool, args, claim):
    """(tool, args) kept to the games the claim speaks of. tool is None when the claim cannot use the lookup."""
    if tool == "team_record" and not RECORD_CLAIM.search(claim):
        return None, None
    # the tables hold the regular season, so its meeting with the same opponent is a different game
    if tool in ("player_game", "game") and PLAYOFF_GAME.search(claim) and not re.search(r"\bweeks?\s+\d", claim, re.I):
        return None, None
    if tool != "player_game":
        return tool, args
    opponent = args.get("opponent")
    named = isinstance(opponent, str) and opponent.split() and opponent.split()[-1].lower() in claim.lower()
    if not ONE_GAME.search(claim) and not named:
        return "player_season", {k: v for k, v in args.items() if k in ("player", "season", "stat")}
    if "week" in args and not _claimed_week(args["week"], claim):
        args = {k: v for k, v in args.items() if k != "week"}
    return tool, args


def validate(reply_text, windows=True, claim=None):
    """The reply as {"stat_checkable", "tool", "args", "value", "comparison"}. Raises Invalid.

    windows is False when the claim names no partial season, so any window arg is dropped unread.
    With the claim text, a single game or record lookup the claim does not speak of is corrected or declined.
    """
    text = re.sub(r"^\s*```(?:json)?|```\s*$", "", reply_text.strip())
    try:
        found = json.loads(text)
    except json.JSONDecodeError:
        raise Invalid("the reply is not a JSON object") from None
    if not isinstance(found, dict) or not isinstance(found.get("stat_checkable"), bool):
        raise Invalid('the reply needs a boolean "stat_checkable"')
    value, comparison = found.get("value"), found.get("comparison")
    out = {"stat_checkable": found["stat_checkable"], "tool": None, "args": None,
           "value": value if isinstance(value, (int, float, str)) else None,
           "comparison": comparison if comparison in COMPARISONS else None}
    if not found["stat_checkable"]:
        return out
    tool, args = found.get("tool"), found.get("args")
    if not isinstance(tool, str) or tool not in TOOLS:
        raise Invalid(f"tool must be one of {', '.join(TOOLS)}")
    if not isinstance(args, dict):
        raise Invalid("args must be an object")
    required, optional = TOOLS[tool]
    args = {k: v for k, v in args.items()
            if v is not None and not (isinstance(v, str) and v.strip().lower() in BLANKS)
            and (windows or k not in WINDOW_ARGS)}
    if claim is not None:
        tool, args = _fit_to_claim(tool, args, claim)
        if tool is None:
            return out | {"stat_checkable": False}
        required, optional = TOOLS[tool]
    missing = [k for k in required if k not in args]
    unknown = [k for k in args if k not in required + optional]
    if missing or unknown:
        raise Invalid(f"{tool} args: missing {missing}, unknown {unknown}")
    if tool == "player_game" and "week" not in args and "opponent" not in args:
        raise Invalid("player_game needs week or opponent")
    return out | {"tool": tool, "args": {k: _arg(tool, k, v) for k, v in args.items()}}


def route(claim_text, provider, model=None, complete=None, prompt_path=None):
    """The routing decision for one claim, plus "prefiltered", "error", "calls" and token count.

    complete has the signature of llm.complete_cached, so tests can pass a fake.
    A second invalid reply leaves the claim not stat-checkable, with the reason in "error".
    """
    found = {"stat_checkable": False, "tool": None, "args": None, "value": None, "comparison": None,
             "prefiltered": not prefilter(claim_text), "error": None, "calls": 0, "tokens": 0}
    if found["prefiltered"]:
        return found
    complete = complete or llm.complete_cached
    error = None
    for _ in range(2):
        reply = complete(build_prompt(claim_text, error, prompt_path), provider, model=model, json_mode=True)
        found["calls"] += 1
        found["tokens"] += (reply.get("input_tokens") or 0) + (reply.get("output_tokens") or 0)
        try:
            # llama3.2:3b adds through_week to full season claims, which would fetch a partial total.
            decided = validate(reply["text"], windows=bool(PARTIAL_SEASON.search(claim_text)), claim=claim_text)
            if decided["args"] and "through_week" in decided["args"] and "weeks" in decided["args"]:
                raise Invalid("send through_week or weeks, not both")
            return found | decided | {"error": None}
        except Invalid as problem:
            error = found["error"] = str(problem)
    return found
