import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import pytest

from rift.llm import checks, run
from rift.llm.analyse import analyse
from rift.llm.items import OPAQUE, SYMBOLS, is_primary, item_depth, make_items, opaque_symbols, prompt, requests, transformation
from rift.semantics import PRIMS

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "research/probes"))
import reversal_probe as ref  # noqa: E402

DATA = ROOT / "experiments/results/llm-v1"
ITEMS = checks.read(DATA / "items.jsonl")
PRIMARY = [it for it in ITEMS if is_primary(it)]

# Stands in for vLLM. The reply depends on the prompt and on its place in the batch, so regrouping would show.
FAKE = '''
import hashlib, os
from types import SimpleNamespace as NS
__version__ = "fake"
SamplingParams = lambda **k: NS(**k)
class LLM:
    def __init__(self, *a, enforce_eager, gpu_memory_utilization, **k):
        if os.environ.get("FAKE_BUSY"):
            raise ValueError("Free memory on device cuda:0 is less than desired")
        assert enforce_eager and gpu_memory_utilization == 0.5 and os.environ["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    def get_tokenizer(self):
        return NS(encode=lambda s, add_special_tokens: list(s.encode()))
    def chat(self, msgs, params, chat_template_kwargs):
        if os.environ.get("FAKE_UNREADABLE"):
            text = lambda i, h: "no idea"
        elif params.max_tokens == 8:
            text = lambda i, h: "AB"[h[0] % 2]
        else:
            text = lambda i, h: f"place {i} of {len(msgs)} \\u2297\\nFINAL A: {h[1] % 10}\\nFINAL B: {h[2] % 10}\\nANSWER: {'AB'[h[0] % 2]}"
        return [NS(prompt_token_ids=[0] * 5, outputs=[NS(text=text(i, hashlib.sha256(m[0]["content"].encode()).digest()),
                finish_reason="stop", token_ids=[1, 2])]) for i, m in enumerate(msgs)]
'''


@pytest.fixture
def bench(tmp_path):
    (tmp_path / "fake").mkdir()
    (tmp_path / "fake/vllm.py").write_text(FAKE)
    (tmp_path / "fake/torch.py").write_text("""from types import SimpleNamespace as NS
cuda = NS(get_device_properties=lambda i: NS(total_memory=128 * 2**30))""")
    model = tmp_path / "model"
    model.mkdir()
    (model / "w.safetensors").write_bytes(b"12345678")
    (model / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 8}, "weight_map": {"a": "w.safetensors"}}))
    data = tmp_path / "data"
    data.mkdir()
    (data / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in make_items(3, 2)))
    (data / "manifest.json").write_text(json.dumps(checks.build_manifest(data)))

    def start(out, *extra, **env):
        return subprocess.run([sys.executable, "-m", "rift.llm.run", "--model", str(model), "--items", str(data / "items.jsonl"),
                               "--out-dir", str(tmp_path / out), "--batch", "20", *extra], capture_output=True, text=True,
                              env=os.environ | {"PYTHONPATH": f"{tmp_path / 'fake'}:{ROOT / 'src'}"} | env)

    return tmp_path, start


def test_killed_runs_resume_to_exactly_the_uninterrupted_result(bench):
    tmp, start = bench
    assert start("straight").returncode == 0
    for k in (0, 2, 6):  # dies before any full batch, in direct mode, and in reason mode
        out = tmp / f"cut{k}"
        assert start(out.name, "--stop-after", str(k)).returncode == run.STOPPED
        part = max(out.glob("*.partial"), key=lambda p: p.stat().st_mtime_ns)
        assert len(part.read_text().splitlines()) % 20 == 10  # half a batch was left behind
        with part.open("a") as f:
            f.write('{"req": "half a li')
        r = start(out.name)
        assert r.returncode == 0, r.stderr
        for mode in run.MAX_TOKENS:
            assert (out / f"{mode}.jsonl").read_bytes() == (tmp / "straight" / f"{mode}.jsonl").read_bytes()
            meta = json.loads((out / f"{mode}.meta.json").read_text())
            assert meta["responses_sha256"] == hashlib.sha256((out / f"{mode}.jsonl").read_bytes()).hexdigest()
        assert not list(out.glob("*.partial"))
    rows = checks.read(tmp / "straight/reason.jsonl")
    assert len({r["req"] for r in rows}) == len(rows) == len(list(requests(checks.read(tmp / "data/items.jsonl"), "reason")))
    assert checks.compare(tmp / "cut2", tmp / "straight")["reason"]["different_texts"] == 0
    assert checks.format_report(tmp / "straight")["reason"]["unreadable"] == 0
    assert set(json.loads((tmp / "straight/symbol_tokens.json").read_text())) == {*SYMBOLS, *OPAQUE}
    assert "already done" in start("straight").stdout


def test_damaged_or_mismatched_checkpoints_are_refused(bench):
    tmp, start = bench
    assert start("a", "--stop-after", "6").returncode == run.STOPPED
    part = tmp / "a/reason.partial"
    lines = part.read_text().splitlines(keepends=True)
    part.write_text("".join([lines[0], *lines]))  # a duplicate
    r = start("a")
    assert r.returncode != 0 and "expected" in r.stderr
    part.write_text("".join(lines[1:]))  # a gap
    assert start("a").returncode != 0
    part.write_text("".join(lines))
    r = start("a", "--batch", "10")
    assert r.returncode != 0 and "settings changed" in r.stderr and "batch" in r.stderr
    assert part.read_text() == "".join(lines)  # nothing was lost by refusing
    assert start("a").returncode == 0


def test_unreadable_answers_stop_the_run_and_stay_stopped(bench):
    tmp, start = bench
    for _ in range(2):
        r = start("u", FAKE_UNREADABLE="1")
        assert r.returncode != 0 and "no readable answer" in r.stderr
        assert len((tmp / "u/reason.partial").read_text().splitlines()) == 20
    assert not (tmp / "u/reason.jsonl").exists()


def test_changed_items_and_incomplete_models_are_refused(bench):
    tmp, start = bench
    f = tmp / "data/items.jsonl"
    text = f.read_text()
    f.write_text(text.replace('"goal": ', '"goal":  ', 1))
    assert "does not match its manifest" in start("x").stderr
    f.write_text(text)
    (tmp / "model/w.safetensors").write_bytes(b"123")
    assert "incomplete" in start("x").stderr
    assert not (tmp / "x/direct.partial").exists()


@pytest.mark.parametrize("folder", ["llm-v1", "llm-smoke"])
def test_saved_items_match_their_manifest(folder):
    checks.verify_data(ROOT / "experiments/results" / folder)


def test_benchmark_counts_and_labels_against_an_independent_interpreter():
    assert len(ITEMS) == len({i["id"] for i in ITEMS}) == 1800 and len(PRIMARY) == 800
    assert Counter(item_depth(i) for i in ITEMS if i.get("set") == "extra") == {d: 150 for d in range(1, 5)}
    for it in ITEMS:
        for side, (a, b, c, w, o) in it["rules"].items():
            rule = ((PRIMS[a], PRIMS[b], PRIMS[c]), ref.WRITES[w], ref.ORDERS[o])
            v = [ref.run(rule, [s for s in p if s[0] >= 0], it["state"])[it["target"]] for p in it["programs"]]
            assert v == it["values"][side]
            assert it["answer"][side] == "AB"[abs(v[1] - it["goal"]) < abs(v[0] - it["goal"])]


def test_original_prompts_are_unchanged():
    want = {"direct": (8400, "b9ff9db91f65f02fa08967ad62cef1ab994a9fc508c1a9cfb387d4d7cb0af3f7"),
            "reason": (11600, "4cc2e6975b9ecb37fe83bf53da4ac738bb497af91c10d6946ddd143277e7a969")}  # taken before this change
    for mode, expect in want.items():
        rows = [r for r in requests(ITEMS, mode) if r["surface"] in SYMBOLS]
        h = hashlib.sha256()
        for r in rows:
            h.update(json.dumps([r[k] for k in ("id", "side", "surface", "rules", "template", "prompt")]).encode())
        assert (len(rows), h.hexdigest()) == expect


def test_prompts_do_not_depend_on_the_stored_answers():
    blank = [it | {"values": None, "answer": None} for it in ITEMS]
    for mode in run.MAX_TOKENS:
        assert all(a == b for a, b in zip(requests(ITEMS, mode), requests(blank, mode), strict=True))


def test_opaque_labels_are_balanced_and_change_only_the_symbols():
    chosen = opaque_symbols(ITEMS)
    assert set(chosen) == {i["id"] for i in PRIMARY}
    for name in OPAQUE:
        for key in (lambda i: 0, transformation, lambda i: (transformation(i), item_depth(i))):
            for g in {key(i) for i in PRIMARY}:
                n = Counter(chosen[i["id"]][name] for i in PRIMARY if key(i) == g)
                assert max(n.values()) - (min(n.values()) if len(n) == 6 else 0) <= 1
    for it in PRIMARY:
        for (name, sym), side in product(chosen[it["id"]].items(), ("standard", "altered")):
            text = prompt(it, side, sym, "reason")
            for label, plain in zip(sym, SYMBOLS["novel"]):
                text = text.replace(label, plain)
            assert text == prompt(it, side, "novel", "reason")


@pytest.mark.parametrize("follows_rules_on,want", [({"novel", "label", "word"}, (1, 1, 1)), ({"novel"}, (1, 0, 0)), ({"word"}, (0, 0, 1))])
def test_each_symbol_set_gets_its_own_contrast(follows_rules_on, want):
    items = make_items(1, 20)
    by_id, rows = {i["id"]: i for i in items}, []
    for r in requests(items, "reason"):
        it, side = by_id[r["id"]], r["side"] if r["surface"] in follows_rules_on else "standard"
        a, b = it["values"][side]
        rows.append(r | {"text": f"FINAL A: {a}\nFINAL B: {b}\nANSWER: {it['answer'][side]}", "finish": "stop"})
    r = analyse(items, rows, "reason")
    assert (r["L1_did"]["value"], *(r["opaque_labels"][k]["L1_did"]["value"] for k in OPAQUE)) == want
    for p in (r["primary"], *r["opaque_labels"].values()):
        c = p["L1_across_operator_changes"]
        assert c["cluster_bootstrap"]["value"] == c["random_effects"]["value"] == p["L1_did"]["value"]
        assert sum(x["n"] for x in c["by_operator_change"].values()) == p["n"] == 40


@pytest.fixture
def cluster(bench):
    """The real job script with stand-ins for the GPU, SLURM and vLLM."""
    tmp, _ = bench
    r = tmp / "scratch/rift"
    for d in ("envs/llm/bin", "envs/python", "results", "logs"):
        (r / d).mkdir(parents=True)
    (tmp / "vllm-0.23.0.dist-info").mkdir()
    (tmp / "vllm-0.23.0.dist-info/METADATA").write_text("Name: vllm\nVersion: 0.23.0\n")
    shutil.copytree(ROOT / "experiments/results/llm-smoke", r / "results/llm-smoke")
    shutil.copytree(tmp / "model", tmp / "scratch/models/Qwen2.5-7B-Instruct")
    bin_ = tmp / "bin"
    bin_.mkdir()
    for path, text in {
        r / "envs/llm/bin/python": f'PYTHONPATH="{tmp / "fake"}:{tmp}:$PYTHONPATH" exec {sys.executable} "$@"',
        bin_ / "nvidia-smi": "echo ${FAKE_USED:-0}", bin_ / "scontrol": f'echo "$@" >> {tmp / "requeued"}'}.items():
        path.write_text("#!/bin/bash\n" + text + "\n")
        path.chmod(0o755)

    def job(**env):
        return subprocess.run(["bash", str(ROOT / "scripts/slurm/llm_diagnostic.sbatch"), "smoke", "qwen2.5-7b"], capture_output=True, text=True,
                              env=os.environ | {"PATH": f"{bin_}:{os.environ['PATH']}", "SCRATCH": str(tmp / "scratch"), "RIFT_ROOT": str(ROOT),
                                                "SLURM_JOB_ID": "7", "SETTLE": "0"} | env)

    return tmp / "requeued", job


def test_smoke_job_runs_from_start_to_finish(cluster):
    requeued, job = cluster
    r = job()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL_DONE" in r.stdout and '"different_texts": 0' in r.stdout and not requeued.exists()


def test_job_requeues_only_when_someone_else_fills_the_gpu(cluster):
    requeued, job = cluster
    r = job(FAKE_BUSY="1", FAKE_USED="130000")
    assert r.returncode == 1 and "GPU_BUSY\nREQUEUED" in r.stdout and requeued.read_text() == "requeue 7\n"
    r = job(FAKE_BUSY="1", FAKE_USED="130000", SLURM_RESTART_COUNT="3")
    assert "NOT_REQUEUED" in r.stdout
    r = job(FAKE_BUSY="1", FAKE_USED="5")
    assert r.returncode == 1 and "GPU_BUSY" not in r.stdout
    assert requeued.read_text() == "requeue 7\n"
