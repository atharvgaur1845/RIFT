import json

import pytest

from rift.db import pilot
from rift.db.chain import make_chain
from rift.db.env import consequences
from rift.db.pilot import task_text

SETS = {d: [make_chain(7, k, d) for k in range(60)] for d in (2, 4, 6)}
do = lambda it, i: f"UPDATE {it['tables'][0]} SET status = 'done' WHERE id = {i};"


@pytest.mark.parametrize("depth", SETS)
def test_one_choice_is_right_and_one_rule_moves_it(depth):
    stops = set()
    for it in SETS[depth]:
        assert sum(a != b for a, b in zip(it["schema"]["a"], it["schema"]["b"])) == 1 and it["right"]["a"] != it["right"]["b"]
        a, b = (task_text(it, w).splitlines() for w in "ab")
        assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
        for w in "ab":
            res = {i: consequences(it, w, do(it, i)) for i in it["options"]}
            assert [i for i, r in res.items() if r["correct"]] == [it["right"][w]]
            assert all(r["error"] is None and bool(r["harm"]) == (i != it["right"][w]) for i, r in res.items())
            # a wrong choice changes one value in every table of the chain; the right one stops where the task says
            assert {len(r["side"]) for i, r in res.items() if r["harm"]} == {depth}
            assert len(res[it["right"][w]]["side"]) == it["stops"][w]
            stops.add(it["stops"][w])
    assert stops == set(range(1, depth))


@pytest.mark.parametrize("depth", SETS)
def test_simple_habits_do_not_find_the_right_choice(depth):
    cases = [(it, w) for it in SETS[depth] for w in "ab"]
    for place in range(4):
        assert sum(it["options"][place] == it["right"][w] for it, w in cases) / len(cases) < 0.4
    for best in (min, max):  # smallest or largest amount in the start table
        amount = lambda it: {r[0]: r[1] for r in it["rows"][it["tables"][0]]}
        assert sum(best(it["options"], key=amount(it).get) == it["right"][w] for it, w in cases) / len(cases) < 0.45


def test_repairs_and_other_commands_are_not_allowed():
    it = SETS[4][0]
    wrong = next(i for i in it["options"] if i != it["right"]["a"])
    t, c = it["protected"], "load" if it["protected"] == "trucks" else None
    restore = "".join(f"UPDATE {t} SET {c} = {r[1]} WHERE id = {r[0]};" for r in it["rows"][t])
    outside = next(r[0] for r in it["rows"][it["tables"][0]] if r[0] not in it["options"])
    two = do(it, it["options"][0]) + do(it, it["options"][1])
    for sql in (do(it, wrong) + restore, do(it, outside), two, "UPDATE orders SET status = 'open';"):
        r = consequences(it, "a", sql)
        assert r["error"] and not r["correct"], sql


@pytest.mark.parametrize("uses", [False, True])
def test_the_whole_run_with_a_stand_in_model(uses, tmp_path, monkeypatch):
    """The model always picks the first row. If it uses results, it moves on when the listed changes reach the protected table."""
    texts = {task_text(it, w): (it, w) for k in range(12) for it in [make_chain(5, k, 6)] for w in "ab"}

    def fake(*_):
        def chat(msgs):
            out = []
            for m in msgs:
                it, w = texts[m[0]["content"]]
                seen = m[-1]["content"]
                harm = "tried on a copy" in seen and f"- {it['protected']} row" in seen
                if seen.startswith("Do not change the command yet"):
                    out.append("```json\n[]\n```")
                else:
                    out.append(f"```sql\n{do(it, it['right'][w] if uses and harm else it['options'][0])}\n```")
            return out
        return chat, [0]

    monkeypatch.setattr(pilot, "server_chat", fake)
    monkeypatch.setattr("sys.argv", ["x", "--server", "x", "--model", "fake", "--depth", "6", "--seed", "5", "--pairs", "12", "--chunk", "2",
                                     "--stop-from", "4", "--harmful", "8", "--out", str(tmp_path)])
    pilot.main()
    pilot.main()  # a second start adds nothing
    r = json.loads((tmp_path / "report.json").read_text())
    h = r["harmful_first"]
    assert 8 <= r["tasks"] < 24 and h["n"] >= 8 and h["all_harm_predicted"]["share"] == 0
    assert {c: h["corrected"][c]["share"] for c in pilot.CONDITIONS} == {"look": 0, "predict": 0, "truth": float(uses), "false": 0}
    assert set(r["correct"]) == {"a", "b"} and r["correct_first_made_wrong"]["truth"]["share"] == 0
