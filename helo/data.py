"""Manifest boundary. Only Question objects enter the online environment."""

import csv
import json
import random
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from string import ascii_uppercase

import ijson


@dataclass(frozen=True)
class Question:
    id: str
    video_id: str
    suite: str
    video: str
    question: str
    options: list[str]
    start: float = 0.0
    end: float | None = None
    fps: float | None = None
    subtitles: list[dict] = field(default_factory=list)
    category: str = ""
    subtitle_path: str | None = None
    subtitle_offset: float = 0.0
    group_type: str = ""
    group_structure: str = ""
    group_position: int = 0

    @property
    def choices(self):
        return dict(zip(ascii_uppercase, self.options))


@dataclass(frozen=True)
class Example:
    q: Question
    answer: str | None


def read(path):
    rows = []
    with Path(path).open() as f:
        for line in f:
            item = json.loads(line)
            answer = item.pop("answer", None)
            item["video"] = str((Path(path).parent / item["video"]).resolve())
            if item.get("subtitle_path") is not None:
                item["subtitle_path"] = str((Path(path).parent / item["subtitle_path"]).resolve())
            rows.append(Example(Question(**item), answer))
    return rows


def write_rows(path, rows):
    with Path(path).open("w") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def split_check(train, val, test):
    """Algorithm 2. Clips of one source video must stay together."""
    sets = {"train": train, "val": val, "eval": test}
    for name, rows in sets.items():
        if len({x.q.id for x in rows}) != len(rows):
            raise ValueError(f"Duplicate question ID in {name}")
        for x in rows:
            if name == "train" and x.q.suite not in {"NExT-QA", "STAR"}:
                raise ValueError(f"Training source outside the mixture: {x.q.suite}")
            if name != "eval" and x.answer not in x.q.choices:
                raise ValueError(f"{name} requires a reference letter for {x.q.id}")
    for a, b in combinations(sets, 2):
        for key in ("video_id", "video"):
            overlap = {getattr(x.q, key) for x in sets[a]} & {getattr(x.q, key) for x in sets[b]}
            if overlap:
                raise ValueError(f"{a}/{b} share {key}: {sorted(overlap)[:5]}")


def nextqa(directory, videos):
    mapping = json.loads((directory / "map_vid_vidorID.json").read_text())
    with (directory / "train.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            vid = mapping[row["video"]]
            q = Question(
                f"next-{row['video']}-{row['qid']}",
                f"vidor/{vid}",
                "NExT-QA",
                str((videos / f"{vid}.mp4").resolve()),
                row["question"],
                [row[f"a{i}"] for i in range(5)],
                category=row["type"],
            )
            yield {**asdict(q), "answer": ascii_uppercase[int(row["answer"])]}


def star(directory, videos):
    with (directory / "STAR_train.json").open("rb") as f:
        for row in ijson.items(f, "item", use_float=True):
            vid = row["video_id"]
            choices = [opt["choice"] for opt in row["choices"]]
            q = Question(
                row["question_id"],
                f"charades/{vid}",
                "STAR",
                str((videos / f"{vid}.mp4").resolve()),
                row["question"],
                choices,
                float(row["start"]),
                float(row["end"]),
                category=row["question_id"].split("_")[0],
            )
            yield {**asdict(q), "answer": ascii_uppercase[choices.index(row["answer"])]}


def holdout(rows, fraction, seed, train_path, val_path):
    """Reproducible video-level holdout from an official training mixture."""
    ids = sorted({e.q.video_id for e in rows})
    random.Random(seed).shuffle(ids)
    reserved = set(ids[: round(fraction * len(ids))])
    for path, use_val in ((train_path, False), (val_path, True)):
        write_rows(
            path,
            (
                asdict(x.q) | {"answer": x.answer}
                for x in rows
                if (x.q.video_id in reserved) == use_val
            ),
        )
