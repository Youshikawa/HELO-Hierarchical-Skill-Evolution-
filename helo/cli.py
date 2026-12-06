"""Command-line interface for preparation, optimization and frozen reporting."""

import argparse
import json
import tomllib
from itertools import chain
from pathlib import Path

from .data import Example, Question, holdout, nextqa, read, star, write_rows


def parser():
    p = argparse.ArgumentParser(prog="helo", description="HELO long-video multiple-choice QA")
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="convert the two official training sources to JSONL")
    for name in ("nextqa", "next-videos", "star", "star-videos", "out"):
        prep.add_argument("--" + name, required=True, type=Path)

    split = sub.add_parser("split", help="reserve complete training videos for validation")
    for name in ("input", "train", "val"):
        split.add_argument("--" + name, type=Path, required=True)
    split.add_argument("--fraction", required=True, type=float)
    split.add_argument("--seed", type=int, default=42)

    for cmd, help_text in [
        ("ask", "run one local video question and print the evidence trace"),
        ("predict", "write predictions for an unlabeled manifest"),
        ("evaluate", "score a frozen model and library on a labeled manifest"),
        ("train", "run HSSO, HPO or the alternating schedule"),
    ]:
        s = sub.add_parser(cmd, help=help_text)
        s.add_argument("--config", type=Path, help="TOML override for a bundle or base model")
        pair = s.add_mutually_exclusive_group()
        pair.add_argument("--library", type=Path, default=Path("configs/library.json"))
        pair.add_argument("--bundle", type=Path, help="selected.json or block-N.json")
        s.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
        if cmd == "ask":
            s.add_argument("--video", required=True)
            s.add_argument("--question", required=True)
            s.add_argument("--options", nargs="+", required=True)
            s.add_argument("--suite", default="custom")
        else:
            s.add_argument("--out", required=True, type=Path)
        if cmd in {"predict", "evaluate"}:
            s.add_argument("--input", required=True, type=Path)
        if cmd == "train":
            for name in ("train", "val", "eval"):
                s.add_argument("--" + name, required=True, type=Path)
            s.add_argument("--mode", choices=["hsso", "hpo", "joint"], default="joint")
    return p


def main():
    args = parser().parse_args()
    if args.command == "prepare":
        write_rows(
            args.out,
            chain(nextqa(args.nextqa, args.next_videos), star(args.star, args.star_videos)),
        )
        return

    if args.command == "split":
        holdout(read(args.input), args.fraction, args.seed, args.train, args.val)
        return

    from .distributed import World
    from .schedule import predict, train

    if args.config:
        cfg = tomllib.loads(args.config.read_text())
    elif args.bundle:
        cfg = json.loads((args.bundle.parent / "config.json").read_text())
    else:
        cfg = tomllib.loads(Path("configs/paper.toml").read_text())
    world = World(args.device)
    if args.command == "train":
        train(args, cfg, world)
    elif args.command == "ask":
        question = Question("query", "video", args.suite, args.video, args.question, args.options)
        predict(args, cfg, world, [Example(question, None)])
    else:
        predict(args, cfg, world, read(args.input))
    world.close()


if __name__ == "__main__":
    main()
