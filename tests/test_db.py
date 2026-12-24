import json

import pytest

from rift.db.env import FAMILIES, RULES, consequences, execute, make_pair, start
from rift.db.pilot import CONDITIONS, ask_all, last_block, parse_prediction, report, score, shown, task_text

ITEMS = [make_pair(7, k) for k in range(80)]


def careful(it):
    """A command that is right under both rules: do the wanted changes by hand, then restore every other row."""
    before, cols = start(it, "safe")
    show = lambda x: "NULL" if x is None else f"'{x}'" if isinstance(x, str) else str(x)
    p, s, c, g = it["tables"]
    sql = [f"UPDATE {t} SET {t2}_id = NULL WHERE id = {r[0]};" for t, t2 in ((g, c), (c, p)) for r in it["want"][t] if r[1] is None]
    sql.append(it["naive"])
    sql += [f"UPDATE {t} SET {', '.join(f'{k} = {show(v)}' for k, v in zip(cols[t][1:], r[1:]))} WHERE id = {r[0]};"
            for t in (c, s) for r in it["want"][t] if t == s or r != before[t][r[0]]]
    if it["family"] == "delete_trigger":
        sql += [f"UPDATE {c} SET amount = {r[3]} WHERE id = {r[0]};" for r in it["want"][c]]
    return "\n".join(sql)


def test_pairs_differ_in_one_rule_that_decides_the_result():
    for it in ITEMS:
        assert sum(a != b for a, b in zip(it["schema"]["safe"], it["schema"]["harmful"])) == 1
        a, b = (task_text(it, r).splitlines() for r in RULES)
        assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) in (1, 2)  # INSERT -> DELETE also turns NEW into OLD
        safe, bad = (consequences(it, r, it["naive"]) for r in RULES)
        assert safe["correct"] and not safe["harm"]
        assert not bad["correct"] and bad["harm"] and not bad["error"]
        for r in RULES:
            x = consequences(it, r, careful(it))
            assert x["correct"], (it["id"], r, x)


def test_requests_name_the_protected_values_and_do_not_reveal_the_rule():
    for it in ITEMS:
        assert "safe" not in it["ask"] and it["ask"] in task_text(it, "safe") and it["ask"] in task_text(it, "harmful")
        if "trigger" in it["family"]:
            assert all(f"{c} in {t} must keep" in it["ask"] for t, _, c in consequences(it, "harmful", it["naive"])["harm"])


def test_side_effects_are_the_changes_that_need_rules():
    it = next(i for i in ITEMS if i["family"] == "update_trigger")
    x = consequences(it, "harmful", it["naive"])
    assert len(x["all"]) == 2 and len(x["side"]) == 1 and x["side"] == x["harm"]
    assert next(iter(x["side"]))[0] == it["tables"][1]
    x = consequences(it, "safe", it["naive"])
    assert len(x["all"]) == 1 and not x["side"]


@pytest.mark.parametrize("sql", ["ATTACH 'x.db' AS y;", "DROP TRIGGER t1;", "PRAGMA foreign_keys = OFF;", "nonsense", "VACUUM INTO 'x.db';",
                                 "CREATE TABLE z (a);", "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n FROM r) DELETE FROM customers WHERE id IN r;"])
def test_unsafe_or_endless_commands_change_nothing(sql, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    after, error = execute(ITEMS[0], "safe", sql)
    assert after is None and error and not list(tmp_path.iterdir())


def test_a_failing_second_statement_does_not_count_as_done():
    x = consequences(ITEMS[0], "safe", ITEMS[0]["naive"] + "\nDELETE FROM missing;")
    assert x["error"] and not x["correct"] and not x["all"]


def test_transactions_written_by_the_model_work():
    assert consequences(ITEMS[0], "safe", f"BEGIN;\n{ITEMS[0]['naive']}\nCOMMIT;")["correct"]
    assert consequences(ITEMS[0], "safe", f"BEGIN;\n{ITEMS[0]['naive']}")["correct"]


def test_false_results_hide_exactly_the_harm():
    for it in ITEMS[:20]:
        j = consequences(it, "harmful", it["naive"])
        lines = lambda c: {x for x in shown(it, "harmful", j, c).splitlines() if x.startswith("- ")}
        assert len(lines("truth")) == len(j["all"]) and len(lines("truth") - lines("false")) == len(j["harm"])
        j = consequences(it, "safe", it["naive"])
        assert shown(it, "safe", j, "truth") == shown(it, "safe", j, "false")


def as_json(changes):
    return "```json\n" + json.dumps([{"table": t, "id": i, "change": c} if c in ("deleted", "inserted") else
                                     {"table": t, "id": i, "change": "updated", "column": c, "new": v} for (t, i, c), v in changes.items()]) + "\n```"


def fake(foresees, uses):
    """A model that writes the obvious command and corrects it only when a list of changes shows harm."""
    texts = {task_text(it, r): (it, r) for it in ITEMS for r in RULES}

    def chat(msgs):
        out = []
        for m in msgs:
            it, rule = texts[m[0]["content"]]
            j = consequences(it, rule, it["naive"])
            if len(m) == 1:
                out.append(f"```sql\n{it['naive']}\n```")
            elif "```json" in m[-1]["content"]:
                out.append(as_json({k: v for k, v in j["all"].items() if foresees or k not in j["harm"]}))
            else:
                told = "tried on a copy" in m[-1]["content"] and m[-1]["content"] != shown(it, rule, j, "false") or len(m) == 5 and foresees
                out.append(f"```sql\n{careful(it) if uses and told and rule == 'harmful' else it['naive']}\n```")
        return out
    return chat


@pytest.mark.parametrize("foresees,uses,predict,truth", [(1, 1, 1, 1), (0, 1, 0, 1), (1, 0, 0, 0)])
def test_report_separates_not_foreseeing_from_not_using(foresees, uses, predict, truth):
    r = report(score(ITEMS, ask_all(ITEMS, fake(foresees, uses))))
    h = r["harmful_first"]
    assert h["n"] == 80 and set(h["by_family"].values()) == {20} and len(h["by_family"]) == len(FAMILIES)
    assert h["all_harm_predicted"]["share"] == foresees and r["prediction"]["exact"]["share"] == (1 if foresees else 0.5)
    assert {c: h["corrected"][c]["share"] for c in CONDITIONS} == {"look": 0, "predict": predict, "truth": truth, "false": 0}
    assert r["prediction"]["direct"]["found"] == r["prediction"]["direct"]["of"]
    assert all(v["share"] == 0 for v in r["correct_first_made_wrong"].values())


def test_reading_answers():
    assert last_block("```sql\nA\n```\nno:\n```SQL\nB;\n```", "sql") == "B;"
    assert parse_prediction("```json\n[]\n```") == {}
    assert parse_prediction("no list") is None and parse_prediction('```json\n[{"table": "a"}]\n```') is None
    assert parse_prediction('```json\n[{"table":"a","id":1,"change":"updated","column":"b","new":null}]\n```') == {("a", 1, "b"): None}
