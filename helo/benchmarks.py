"""Native multiple-choice annotation formats and timed text tracks."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from string import ascii_uppercase
from urllib.parse import parse_qs, urlparse

from .data import write_rows


def seconds(s):
    hh, mm, ss = s.split(":")
    return 3600 * int(hh) + 60 * int(mm) + float(ss)


def read_track(q):
    path = Path(q.subtitle_path)
    if q.suite == "Video-MME":
        import srt

        return [
            {
                "start": sub.start.total_seconds(),
                "end": sub.end.total_seconds(),
                "text": sub.content,
            }
            for sub in srt.parse(path.read_text(encoding="utf-8-sig"))
        ]
    if q.suite == "Video-MME-v2":
        with path.open() as f:
            return [
                {"start": r["start_time"], "end": r["end_time"], "text": r["text"]}
                for r in map(json.loads, f)
            ]
    # LongVideoBench distributes both timestamped ASR and authored subtitle lines.
    track = []
    for sub in json.loads(path.read_text()):
        if "timestamp" in sub:
            a, b = sub["timestamp"]
            if b is None:
                b = q.end + q.subtitle_offset
            text = sub["text"]
        else:
            a, b, text = seconds(sub["start"]), seconds(sub["end"]), sub["line"]
        track.append({"start": a - q.subtitle_offset, "end": b - q.subtitle_offset, "text": text})
    return track


def multiple_choice(args):
    # Each task's annotations have their own media directory and potentially a frame rate.
    for i, r in enumerate(json.loads(args.annotations.read_text())):
        video = args.videos / r["video"]
        yield {
            "id": f"{args.suite}/{args.annotations.stem}/{i}",
            "video_id": f"{args.suite}/{video.stem}",
            "video": str(video.resolve()),
            "question": r["question"],
            "options": r["candidates"],
            "answer": ascii_uppercase[r["candidates"].index(r["answer"])],
            "start": float(r["start"]) if "start" in r else 0.0,
            "end": float(r["end"]) if "end" in r else None,
            "fps": args.fps,
            "category": args.annotations.stem,
        }


def egoschema(args):
    answers = json.loads(args.answers.read_text()) if args.answers else None
    for r in json.loads(args.annotations.read_text()):
        key = r["q_uid"]
        if answers is not None and key not in answers:
            continue
        yield {
            "id": f"ego/{key}",
            "video_id": f"ego/{key}",
            "video": str((args.videos / f"{key}.mp4").resolve()),
            "question": r["question"],
            "options": [r[f"option {i}"] for i in range(5)],
            "answer": ascii_uppercase[answers[key]] if answers is not None else None,
        }


def video_mme(args):
    import pyarrow.parquet as pq

    for r in pq.read_table(args.annotations).to_pylist():
        if args.suite == "Video-MME":
            vid, key, ext = r["videoID"], r["videoID"], "srt"
            options = [re.sub(r"^[A-Z]\.\s*", "", x) for x in r["options"]]
            meta = {"category": r["task_type"]}
        else:
            vid, ext = r["video_id"], "jsonl"
            key = parse_qs(urlparse(r["url"]).query)["v"][0]
            options = [s.strip() for s in re.split(r"(?:^|\s)[A-H]\.\s+", r["options"])[1:]]
            meta = {
                "group_type": r["group_type"],
                "group_structure": r["group_structure"],
                "group_position": int(r["question_id"].split("-")[-1]),
                "category": r["third_head"],
            }
        yield {
            "id": f"{args.suite}/{r['question_id']}",
            "video_id": f"youtube/{key}",
            "video": str((args.videos / f"{vid}.mp4").resolve()),
            "question": r["question"],
            "options": options,
            "answer": r["answer"],
            "subtitle_path": str((args.subtitles / f"{vid}.{ext}").resolve())
            if args.subtitles
            else None,
            **meta,
        }


def longvideo(args):
    for r in json.loads(args.annotations.read_text()):
        yield {
            "id": f"long/{r['id']}",
            "video_id": f"long/{r['video_id']}",
            "video": str((args.videos / r["video_path"]).resolve()),
            "question": r["question"],
            "options": r["candidates"],
            "end": float(r["duration"]),
            "answer": ascii_uppercase[r["correct_choice"]] if "correct_choice" in r else None,
            "subtitle_path": str((args.subtitles / r["subtitle_path"]).resolve())
            if args.subtitles
            else None,
            "subtitle_offset": r["starting_timestamp_for_subtitles"],
        }


def lvbench(args):
    with args.annotations.open() as f:
        for video in map(json.loads, f):
            key = video["key"]
            for r in video["qa"]:
                prompt, *options = re.split(r"\n\([A-Z]\)\s*", r["question"])
                yield {
                    "id": f"lv/{key}/{r['uid']}",
                    "video_id": f"youtube/{key}",
                    "video": str((args.videos / f"{key}.mp4").resolve()),
                    "question": prompt,
                    "options": options,
                    "answer": r["answer"],
                    "category": ",".join(r["question_type"]),
                }


CONVERTERS = {
    "MVBench": multiple_choice,
    "MLVU": multiple_choice,
    "EgoSchema": egoschema,
    "Video-MME": video_mme,
    "Video-MME-v2": video_mme,
    "LongVideoBench": longvideo,
    "LVBench": lvbench,
}


def group_score(kind, structure, correct):
    """Video-MME-v2 credit for one four-question video, in [0, 1]."""
    if kind == "relevance":
        return (sum(correct) / 4) ** 2
    tiers = json.loads(structure)
    earned = 0
    for tier in tiers:
        positions = [tier] if isinstance(tier, int) else tier
        hits = sum(correct[i - 1] for i in positions)
        earned += hits
        if hits != len(positions):
            break
    weights = {
        (1, 1, 1, 1): (0, 1, 4, 9, 16),
        (1, 2, 1): (0, 1, 4, 7, 12),
        (2, 1, 1): (0, 1, 2, 5, 10),
    }
    curve = weights[tuple(1 if isinstance(t, int) else len(t) for t in tiers)]
    return curve[earned] / curve[-1]


def supplemental_metrics(examples, rows):
    groups, tasks = defaultdict(dict), defaultdict(list)
    for x, row in zip(examples, rows):
        q = x.q
        em = int(row["score"]["accuracy"])
        if q.suite == "Video-MME-v2" and q.group_type:
            groups[q.video_id, q.group_type, q.group_structure][q.group_position] = em
        if q.suite == "MLVU" and q.category:
            tasks[q.category].append(em)
    metrics = {}
    if groups:
        metrics["video_mme_v2_group_score"] = mean(
            group_score(kind, structure, [values[i] for i in range(1, 5)])
            for (_, kind, structure), values in groups.items()
        )
    if tasks:
        metrics["mlvu_task_accuracy"] = {name: mean(values) for name, values in tasks.items()}
        metrics["mlvu_m_avg"] = mean(metrics["mlvu_task_accuracy"].values())
    return metrics


def main():
    p = argparse.ArgumentParser(description="Convert one benchmark annotation file to HELO JSONL")
    p.add_argument("suite", choices=CONVERTERS)
    for name in ("annotations", "videos", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--subtitles", type=Path, help="directory of subtitle sidecars")
    p.add_argument("--fps", type=float, help="rate for a directory of numbered JPEGs")
    p.add_argument("--answers", type=Path, help="EgoSchema subset answer key")
    args = p.parse_args()
    rows = CONVERTERS[args.suite](args)
    write_rows(args.out, (r | {"suite": args.suite} for r in rows))


if __name__ == "__main__":
    main()
