"""Only the two selected artifacts cross a block boundary."""

import json
from dataclasses import asdict
from hashlib import sha256

import torch

from . import hpo, hsso
from .benchmarks import supplemental_metrics
from .data import read, save, split_check, write_rows
from .media import Tools
from .policy import Policy
from .reward import aggregate, report, validation_row
from .runtime import rollout
from .services import Frozen


def shards(directory, prefix, world):
    for i in range(world.size):
        with (directory / f"{prefix}-{i}.jsonl").open() as f:
            for line in f:
                yield json.loads(line)


class Validation:
    def __init__(self, policy, tools, val, cfg, world, directory):
        self.policy, self.tools, self.val = policy, tools, val
        self.cfg, self.world, self.directory = cfg, world, directory

    def rows(self, library, name):
        def scores():
            for x in self.world.parts(self.val):
                result = rollout(
                    x.q, library, self.policy, self.tools, self.cfg, self.cfg["eval_horizon"]
                )
                yield validation_row(result.trace, x.answer, self.cfg["hpo"])

        write_rows(self.directory / f"{name}-{self.world.rank}.jsonl", scores())
        self.world.barrier()
        rows = list(shards(self.directory, name, self.world))
        if self.world.rank == 0:
            save(self.directory / f"{name}.json", report(rows))
        return rows

    def __call__(self, library, name):
        return aggregate(self.rows(library, name))


def library_block(policy, tools, library, train, validate, cfg, world, directory):
    params = cfg["hsso"]

    def experiences():
        for x in world.parts(train):
            for _ in range(params["rollouts"]):
                result = rollout(x.q, library, policy, tools, cfg, params["horizon"])
                yield hsso.experience(x, result, tools.frozen)

    write_rows(directory / f"traces-{world.rank}.jsonl", experiences())
    world.barrier()
    if world.rank == 0:
        edits, audit = hsso.propose(
            shards(directory, "traces", world), library, params, tools.frozen
        )
        save(directory / "edits.json", edits)
        write_rows(directory / "lessons.jsonl", audit)
    world.barrier()
    edits = json.loads((directory / "edits.json").read_text())
    promoted, gate = hsso.promote(library, edits, validate.rows, params)
    if world.rank == 0:
        save(directory / "gate.json", gate)
        print(
            f"{directory.name} HSSO gain {gate['gain']:.4f}, accepted {gate['accepted']}",
            flush=True,
        )
    return promoted


def start_pair(args, cfg):
    if args.bundle:
        pair = json.loads(args.bundle.read_text())
        folder = args.bundle.resolve().parent
        model = str(folder / pair["checkpoint"]) if pair["checkpoint"] else pair["base"]
        return model, json.loads((folder / pair["library"]).read_text())
    return cfg["model"], json.loads(args.library.read_text())


def train(args, cfg, world):
    train_rows, val, test = map(read, [args.train, args.val, args.eval])
    split_check(train_rows, val, test)
    out = args.out.resolve()
    model, library = start_pair(args, cfg)
    selected = None
    tools = Tools(Frozen(cfg["services"]))
    if world.rank == 0:
        out.mkdir(parents=True)
        save(out / "config.json", cfg)
        save(out / "initial-library.json", library)
        save(
            out / "inputs.json",
            {
                name: sha256(path.read_bytes()).hexdigest()
                for name, path in [("train", args.train), ("val", args.val), ("eval", args.eval)]
            },
        )
    world.barrier()
    for k in range(1, cfg["blocks"] + 1):
        seed = cfg["seed"] + k * world.size
        torch.manual_seed(seed + world.rank)
        directory = out / f"block-{k}"
        if world.rank == 0:
            directory.mkdir()
            print(f"Starting {args.mode} block {k}", flush=True)
        world.barrier()
        policy = Policy.load(selected if selected else model, cfg, world.device)
        validate = Validation(policy, tools, val, cfg, world, directory)
        if args.mode in {"joint", "hsso"}:
            library = library_block(
                policy, tools, library, train_rows, validate, cfg, world, directory
            )
        if world.rank == 0:
            save(directory / "library.json", library)
        if args.mode in {"joint", "hpo"}:
            checkpoint = hpo.train_block(
                policy, tools, library, train_rows, validate, cfg, world, directory, seed
            )
            if checkpoint is not None:
                selected = checkpoint
        del validate, policy
        if world.rank == 0:
            pair = {
                "block": k,
                "mode": args.mode,
                "base": model,
                "checkpoint": str(selected.relative_to(out)) if selected else None,
                "library": str((directory / "library.json").relative_to(out)),
            }
            save(out / f"block-{k}.json", pair)
            save(out / "selected.json", pair)
        world.barrier()


def predict(args, cfg, world, rows):
    model, library = start_pair(args, cfg)
    policy = Policy.load(model, cfg, world.device)
    tools = Tools(Frozen(cfg["services"]))

    def predictions():
        for example in world.parts(rows):
            t = rollout(example.q, library, policy, tools, cfg, cfg["eval_horizon"]).trace
            record = asdict(t)
            if args.command == "evaluate":
                if example.answer not in example.q.choices:
                    raise ValueError(f"Evaluation requires a reference letter for {example.q.id}")
                record["score"] = validation_row(t, example.answer, cfg["hpo"])["score"]
            yield record

    if args.command == "ask":
        print(json.dumps(next(predictions()), ensure_ascii=False, indent=2))
        return
    if world.rank == 0:
        args.out.mkdir(parents=True)
    world.barrier()
    write_rows(args.out / f"traces-{world.rank}.jsonl", predictions())
    world.barrier()
    if world.rank == 0:

        def summaries():
            for r in shards(args.out, "traces", world):
                yield {k: r[k] for k in ("id", "suite", "answer", "citations", "score") if k in r}

        by_id = {r["id"]: r for r in summaries()}
        ordered = [by_id[x.q.id] for x in rows]
        write_rows(args.out / "predictions.jsonl", ordered)
        if args.command == "evaluate":
            metrics = report(ordered) | supplemental_metrics(rows, ordered)
            save(args.out / "metrics.json", metrics)
            print(json.dumps(metrics, indent=2))
