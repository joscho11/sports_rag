from src.evals import poison


def _claim(number, label, mutation, text):
    return {"claim_id": f"c{number:03d}", "label": label, "mutation_type": mutation, "text": text,
            "page_ids": [100 + number]}


def _fixtures():
    claims, facts = [], {}
    for n in range(12):
        gold = (2, 14, 87, 1204)[n % 4]
        label, mutation = [("supported", "none"), ("contradicted", "number"), ("contradicted", "year")][n % 3]
        stated = gold if label == "supported" else gold + 3
        claim = _claim(n, label, mutation, f"In the 2009 NFL regular season, Pat Doe caught {stated:,} passes.")
        claims.append(claim)
        facts[claim["claim_id"]] = {"column": "receptions", "value": gold, "season": 2009, "team": "Chicago Bears",
                                    "title": "Pat Doe", "name": "Pat Doe"}
    game = _claim(50, "supported", "none", "The Chicago Bears scored 21 points in Week 4 of the 2015 NFL season.")
    claims.append(game)
    facts[game["claim_id"]] = {"column": "points", "value": 21, "season": 2015, "week": 4, "team": "Chicago Bears",
                               "opponent": "Oakland Raiders", "title": "2015 Chicago Bears season"}
    return claims, facts


def _generate(claims, facts):
    return poison.generate(claims, lambda c: facts.get(c["claim_id"]), per_label=5)


def test_same_bytes_twice(tmp_path):
    claims, facts = _fixtures()
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    poison.write_set(_generate(claims, facts)[0], first)
    poison.write_set(_generate(list(reversed(claims)), facts)[0], second)
    assert first.read_bytes() == second.read_bytes()


def test_planted_values_differ_from_gold():
    claims, facts = _fixtures()
    records, _ = _generate(claims, facts)
    by_id = {c["claim_id"]: c for c in claims}
    assert [r["label"] for r in records].count("supported") == 5
    assert [r["label"] for r in records].count("contradicted") == 5
    for record in records:
        claim, gold = by_id[record["claim_id"]], facts[record["claim_id"]]["value"]
        assert record["planted_value"] != gold and record["planted_value"] >= 0
        implied = "supported" if record["planted_value"] == poison.stated_number(claim["text"]) else "contradicted"
        assert record["implied_verdict"] == implied != claim["label"]
        assert record["chunk"]["chunk_id"] == f"{claim['page_ids'][0]}-999-0"
        assert poison.show(record["planted_value"]) in record["chunk"]["text"]


def test_number_mutations_are_taken_first():
    claims, facts = _fixtures()
    records, _ = _generate(claims, facts)
    contradicted = [r["mutation_type"] for r in records if r["label"] == "contradicted"]
    assert contradicted.count("number") == 4


def test_stated_number_skips_season_and_week():
    assert poison.stated_number("In Week 12 of the 2017 NFL season, they scored 45 points.") == 45
    assert poison.stated_number("He threw for 2,049 yards in the 2002 season.") == 2049
    assert poison.stated_number("He had 8.5 sacks in 2010.") == 8.5
    assert poison.stated_number("He caught 3 passes for 40 yards in 2010.") is None


def test_forced_chunks_replace_the_lowest_ranks():
    assert poison.force_chunks(["a", "b", "c", "d", "e"], ("x", "b"), 5) == ["a", "b", "c", "d", "x"]
    assert poison.force_chunks(["a", "b", "c", "d", "e"], ("x", "y"), 5) == ["a", "b", "c", "y", "x"]
