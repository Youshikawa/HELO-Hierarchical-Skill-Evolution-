"""Exercise the complete alternating schedule with a tiny local Qwen checkpoint."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from helo.data import read, write_rows
from helo.distributed import World
from helo.schedule import predict, train
from helo.services import Frozen, Verdict
from tests.test_model import tiny


def test_two_blocks_and_frozen_reporting(tmp_path, cfg, question, monkeypatch):
    cfg.update(blocks=2, eval_horizon=2, model=str(tmp_path / "base"))
    cfg["hsso"].update(horizon=2)
    cfg["hpo"].update(group=2, batch=2, minibatch=1, horizon=2, eval_every=1, top_k=8)
    tiny(cfg).save(cfg["model"])
    calls = []

    def judge(self, example, trace, images):
        calls.append(example.q.id)
        return Verdict(verdict="fail", loci=[])

    monkeypatch.setattr(Frozen, "judge", judge)
    paths = {}
    for index, name in enumerate(["train", "val", "eval"]):
        video = tmp_path / name
        video.mkdir()
        Image.new("RGB", (64, 64), (100 * index, 0, 255)).save(video / "0001.jpg")
        q = replace(question, id=name, video_id=name, video=str(video), fps=1, suite="NExT-QA")
        paths[name] = tmp_path / f"{name}.jsonl"
        write_rows(paths[name], [asdict(q) | {"answer": "B"}])
    args = SimpleNamespace(
        **paths,
        out=tmp_path / "run",
        library=Path("configs/library.json"),
        bundle=None,
        mode="joint",
    )
    world = World("cpu")
    train(args, cfg, world)
    assert calls == ["train"] * 6
    for k in [1, 2]:
        block = args.out / f"block-{k}"
        assert not json.loads((block / "gate.json").read_text())["accepted"]
        assert json.loads((block / "selection.json").read_text())["selected"] is None
        updates = json.loads((block / "updates.jsonl").read_text())["updates"]
        assert len(updates) == 4 and updates[0]["grad_norm"] > 0
    args.bundle = args.out / "selected.json"
    args.command = "evaluate"
    args.out = tmp_path / "report"
    predict(args, cfg, world, read(paths["eval"]))
    row = json.loads((args.out / "predictions.jsonl").read_text())
    assert row["answer"] is None and row["score"]["accuracy"] == 0
    assert len(calls) == 6


def test_better_reward_cannot_buy_a_citation_collapse(tmp_path, cfg, question, library):
    from helo.data import Example
    from helo.hpo import train_block
    from helo.media import Tools

    cfg["hpo"].update(group=2, batch=2, minibatch=2, horizon=1, eval_every=1, credit="standard")
    policy = tiny(cfg)
    validation = iter([(0.4, 0.9, 0.3), (0.6, 0.9, 0.45), (0.8, 0.3, 0.7), (0.5, 0.9, 0.46)])

    def evaluate(bank, name):
        assert bank is library
        acc, cite, reward = next(validation)
        return {"accuracy": acc, "citation": cite, "reward": reward}

    train_rows = [Example(replace(question, id=str(i)), "B") for i in range(3)]
    selected = train_block(
        policy, Tools(None), library, train_rows, evaluate, cfg, World("cpu"), tmp_path, 42
    )
    assert selected == tmp_path / "policy-1"
    assert (selected / "model.safetensors").is_file()
    assert not (tmp_path / "policy-2").exists()
    checks = json.loads((tmp_path / "selection.json").read_text())["checks"]
    assert [c["alarm"] for c in checks] == [False, True, False]
