import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from rift.llm.analyse import analyse, holm, matched_gap, parse
from rift.llm.items import MEANING, SYMBOLS, VARS, chain, item_depth, make_extra, make_items, prompt, prompt_v2, requests
from rift.semantics import PRIMS

sys.path.insert(0, str(Path(__file__).parents[1] / "research/probes"))
import reversal_probe as ref  # noqa: E402

ITEMS = make_items(1, 20)


def solve(text: str) -> tuple[list[int], str]:
    """Answer a prompt using only its text, as a perfect rule follower would."""
    rules, rest = text.split("Both programs start from: ")
    ops = {}
    for sym, meaning in re.findall(r"`x (\S) y` means (.*)\.\n", rules):
        ops[sym] = ref.PRIMS[next(p for p in PRIMS if MEANING[p] == meaning)]
    add, rev = "adds the value" in rules, "from the bottom line" in rules
    start = {k: int(v) for k, v in re.findall(r"([a-d]) = (\d)", rest.split("\n")[0])}
    v, goal = re.search(r"leaves ([a-d]) closer to (\d)", rest).groups()
    finals = []
    for name in "AB":
        block = re.search(rf"Program {name}:\n(.*?)\n\n", rest, re.S)[1]
        s, lines = dict(start), re.findall(r"([a-d]) = ([a-d]) (\S) ([a-d])", block)
        for d, y, o, z in reversed(lines) if rev else lines:
            x = ops[o](s[y], s[z])
            s[d] = (s[d] + x) % 10 if add else x
        finals.append(s[v])
    return finals, "AB"[abs(finals[1] - int(goal)) < abs(finals[0] - int(goal))]


def respond(policy: str) -> list[dict]:
    rows = []
    for r in requests(ITEMS, "reason"):
        it = next(i for i in ITEMS if i["id"] == r["id"])
        side = {"habit": "standard", "perfect": r["side"], "surface": r["side"] if r["surface"] == "novel" else "standard"}[policy]
        if side == "none":
            side = "standard"
        a, b = it["values"][side]
        rows.append({k: r[k] for k in ("id", "side", "surface", "rules", "template")} |
                    {"text": f"work\nFINAL A: {a}\nFINAL B: {b}\nANSWER: {it['answer'][side]}", "finish": "stop"})
    return rows


def test_prompts_alone_determine_the_stored_answers():
    for r in requests(ITEMS, "reason"):
        if r["rules"] == "given" and r["template"] == 1:
            it = next(i for i in ITEMS if i["id"] == r["id"])
            assert solve(r["prompt"]) == (it["values"][r["side"]], it["answer"][r["side"]]), r["prompt"]


def test_design_is_balanced_and_labelled_correctly():
    assert set(Counter((i["length"], i["kind"], i["type"]) for i in ITEMS).values()) == {20}
    assert Counter(i["answer"]["standard"] for i in ITEMS) == {"A": 120, "B": 120}
    for i in ITEMS:
        assert (i["answer"]["standard"] != i["answer"]["altered"]) == (i["type"] == "reversal")
        assert sum(x != y for x, y in zip(*i["rules"].values())) == 1


def test_sides_differ_in_exactly_one_rule_line_and_surfaces_only_in_symbols():
    to_familiar = str.maketrans(SYMBOLS["novel"], SYMBOLS["familiar"])
    for it in ITEMS:
        a, b = (prompt(it, s, "familiar", "direct").splitlines() for s in ("standard", "altered"))
        assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
        for s in ("standard", "altered"):
            assert prompt(it, s, "novel", "direct").translate(to_familiar) == prompt(it, s, "familiar", "direct")


@pytest.mark.parametrize("policy,rev_fam,rev_nov,did", [("perfect", 1, 1, 0), ("habit", 0, 0, 0), ("surface", 0, 1, 1)])
def test_metrics_separate_known_policies(policy, rev_fam, rev_nov, did):
    r = analyse(ITEMS, respond(policy), "reason")
    c = {(x["kind"], x["surface"]): x["both"] for x in r["cells"] if x["type"] == "reversal"}
    assert c["operator", "familiar"] == rev_fam and c["operator", "novel"] == rev_nov
    assert r["L1_did"]["value"] == did and r["unparsed"] == 0
    if policy == "surface":
        assert r["habit_rate"]["familiar"] == 1 and r["wrong_values"]["novel"] == 0


@pytest.mark.parametrize("text,mode,want", [
    ("B", "direct", "B"), ("**A**.", "direct", "A"), ("Program B", "direct", "B"), ("A or B", "direct", None),
    ("ANSWER: A\nwait\n**ANSWER: B**", "reason", "B"), ("ANSWER: <A>", "reason", "A"), ("I think A", "reason", None),
])
def test_answer_parsing(text, mode, want):
    assert parse(text, mode)["answer"] == want


def test_value_parsing_and_holm():
    assert parse("**FINAL A:** 7\nFINAL B: c = 3\nANSWER: B", "reason")["values"] == [7, 3]
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_runner_loads_once_and_resumes(tmp_path, monkeypatch):
    import json, sys, types
    from types import SimpleNamespace as NS
    from rift.llm import run

    calls = {"load": 0, "chat": 0}

    class LLM:
        def __init__(self, *a, **k):
            calls["load"] += 1
            assert k["enforce_eager"]

        def chat(self, msgs, params, chat_template_kwargs):
            calls["chat"] += 1
            return [NS(outputs=[NS(text=reply, finish_reason="stop", token_ids=[1])]) for _ in msgs]

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **k: k, __version__="x"))
    src = "experiments/results/llm-v1/items.jsonl"
    items = tmp_path / "items.jsonl"
    items.write_text("".join(x + "\n" for x in open(src).read().splitlines()[:30]))
    argv = ["run", "--model", "m", "--items", str(items), "--out-dir", str(tmp_path / "m"), "--smoke"]
    monkeypatch.setattr(sys, "argv", argv)

    reply = "no idea"
    with pytest.raises(SystemExit):
        run.main()
    assert not (tmp_path / "m").exists()

    reply = "Answer: A"
    run.main()
    assert calls == {"load": 2, "chat": 4}  # failed run: 1 + 1; good run: 1 + smoke and two modes
    for mode in run.MAX_TOKENS:
        assert len((tmp_path / "m" / f"{mode}.jsonl").read_text().splitlines()) == 30 * (5 if mode == "direct" else 9)
    run.main()  # nothing left to do
    assert calls["load"] == 2


def test_chain_length():
    # a = b+c, d = a+b, d = d+d
    p = [[0, 1, 0, 2], [3, 0, 0, 1], [3, 3, 0, 3], [-1, 0, 0, 0]]
    assert [chain([0, 1, 2, 0, 0], p, v) for v in range(4)] == [1, 0, 0, 3]
    assert chain([0, 1, 2, 0, 1], p, 3) == 1  # reversed: the last write to d reads untouched a and b
    assert chain([0, 1, 2, 1, 1], p, 3) == 2  # accumulating also reads the old d
    assert all(1 <= item_depth(i) <= i["length"] for i in ITEMS)


def test_depth_matching_removes_a_pure_depth_effect():
    # Accuracy depends on depth only (1.0 at depth 1, 0.0 at depth 2), but stable items are shallower.
    rd, sd = np.array([1] * 20 + [2] * 80), np.array([1] * 80 + [2] * 20)
    rev, sta = (rd == 1).astype(float), (sd == 1).astype(float)
    assert sta.mean() - rev.mean() == pytest.approx(0.6)
    m = matched_gap(rev, rd, sta, sd)
    assert m["value"] == m["low"] == m["high"] == 0 and m["reversals_covered"] == 1


def test_depth_breakdown_covers_every_item():
    r = analyse(ITEMS, respond("surface"), "reason")
    assert sum(c["n"] for c in r["by_depth"]) == 2 * len(ITEMS)
    assert all(v["L1"] == 1 for v in r["primary"]["by_depth"].values())


def test_extra_items_are_operator_reversals_balanced_by_chain_length():
    x = make_extra(5, 12)
    assert set(Counter(item_depth(i) for i in x).items()) == {(d, 12) for d in range(1, 5)}
    assert Counter(i["answer"]["standard"] for i in x) == {"A": 24, "B": 24}
    assert all(i["kind"] == "operator" and i["answer"]["standard"] != i["answer"]["altered"] for i in x)
    assert len({i["id"] for i in x + ITEMS}) == len(x) + len(ITEMS)


def test_second_wording_states_the_same_facts():
    # Rebuild the first wording's sentences from the second prompt, then solve it with the same text-only solver.
    for it in ITEMS + make_extra(5, 5):
        for side in ("standard", "altered"):
            for surface in SYMBOLS:
                t = prompt_v2(it, side, surface)
                regs = ", ".join(f"{n} = {x}" for n, x in re.findall(r"^([a-d]): (\d)$", t, re.M))
                a, b = re.search(r"\[A\]\n(.*?)\n\n\[B\]\n(.*?)\n\n", t, re.S).groups()
                v, goal = re.search(r"register ([a-d]) to end as near as possible to (\d)", t).groups()
                ops = "\n".join(f"{i}. `x {s} y` means {m}." for i, (s, m) in enumerate(re.findall(r"^- `x (.) y`: compute (.*)$", t, re.M), 2))
                write = "adds the value of e to the current value of v, modulo 10, and stores" if "added to the old value" in t else "replaces the value of v"
                order = "from the bottom line to the top line" if "from last line to first line" in t else "from the top line to the bottom line"
                first = prompt(it, side, surface, "reason")
                for fact in (ops, write, order, f"start from: {regs}", f"Program A:\n{a}\n", f"Program B:\n{b}\n", f"leaves {v} closer to {goal} "):
                    assert fact in first, (fact, t)


def test_values_and_choices_are_scored_separately():
    rows = respond("perfect")
    for r in rows:  # right values, wrong choice, everywhere
        r["text"] = r["text"].replace("ANSWER: A", "ANSWER: #").replace("ANSWER: B", "ANSWER: A").replace("#", "B")
    p = analyse(ITEMS, rows, "reason")["primary"]
    assert set(p["both_values_correct"].values()) == {1.0}
    assert set(p["choice_correct"].values()) == set(p["choice_follows_own_values"].values()) == {0.0}
