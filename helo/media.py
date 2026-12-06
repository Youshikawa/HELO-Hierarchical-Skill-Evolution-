"""Time-local observations. All public times are seconds from the clip origin."""

import subprocess
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import av
import numpy as np
from PIL import Image

from .services import Grounding, Interval, Reading


@dataclass
class Observation:
    tool: str
    modality: str
    span: tuple[float, float]
    timestamps: list[float]
    content: str
    confidence: float | None = None
    region: list[int] | None = None

    def entry(self, key):
        return {"id": key, **asdict(self)}


class Source:
    def __init__(self, q, side):
        self.q, self.side = q, side
        if q.fps is not None:
            self.paths = sorted(Path(q.video).glob("*.jpg"))
            duration = len(self.paths) / q.fps
            self.has_audio = False
            self.rate = q.fps
        else:
            self.container = av.open(q.video)
            self.stream = self.container.streams.video[0]
            self.has_audio = bool(self.container.streams.audio)
            self.rate = float(self.stream.average_rate)
            duration = self.container.duration / av.time_base
        self.duration = (duration if q.end is None else q.end) - q.start

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.q.fps is None:
            self.container.close()

    def frame(self, t, region=None):
        absolute = t + self.q.start
        if self.q.fps is not None:
            index = int(absolute * self.q.fps)
            with Image.open(self.paths[index]) as im:
                image = im.convert("RGB")
            timestamp = index / self.q.fps
        else:
            stream = self.stream
            offset = int(absolute / stream.time_base) + stream.start_time
            self.container.seek(offset, stream=stream, backward=True)
            frames = self.container.decode(stream)
            frame = next(frames)
            for following in frames:
                if following.pts > offset:
                    break
                frame = following
            timestamp = float((frame.pts - stream.start_time) * stream.time_base)
            image = frame.to_image()
        if region is not None:
            w, h = image.size
            image = image.crop(tuple(round(x * n / 1000) for x, n in zip(region, (w, h, w, h))))
        image.thumbnail((self.side, self.side))
        return round(timestamp - self.q.start, 4), image

    @cached_property
    def subtitles(self):
        if self.q.subtitle_path is None:
            return self.q.subtitles
        from .benchmarks import read_track

        return read_track(self.q)

    def audio(self, a, b):
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-ss",
                str(self.q.start + a),
                "-i",
                self.q.video,
                "-t",
                str(b - a),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
        return np.frombuffer(raw, dtype="<f4").copy()


def centers(a, b, k):
    return [a + (i + 0.5) * (b - a) / k for i in range(k)]


def sample(source, a, b, k, strategy, box=None):
    """Spend part of k on a coarse grid and the remainder on high-change windows."""
    if strategy == "uniform" or k < 4:
        return [source.frame(t, box) for t in centers(a, b, k)]
    n = (k + 1) // 2 if strategy == "hierarchical" else (2 * k + 2) // 3
    grid = centers(a, b, n)
    items = [source.frame(t) for t in grid]
    small = np.stack([np.asarray(im.resize((32, 32)), dtype=float) for _, im in items])
    delta = np.abs(np.diff(small, axis=0))
    if strategy == "uniform_scene":
        change = np.abs(np.diff(small.mean(axis=(1, 2)), axis=0)).mean(axis=1)
    else:
        change = delta.mean(axis=(1, 2, 3))
    order = np.argsort(-change, kind="stable")
    # The hierarchical pass refines the most active third of the coarse intervals.
    if strategy == "hierarchical":
        order = order[: (n + 2) // 3]
    for rank, i in enumerate(order):
        count = len(range(rank, k - n, len(order)))
        items.extend(source.frame(t) for t in centers(grid[i], grid[i + 1], count))
    return sorted(items, key=lambda p: p[0])


class Tools:
    def __init__(self, frozen):
        self.frozen = frozen

    @cached_property
    def recognizer(self):
        from transformers import pipeline

        cfg = self.frozen.settings
        return pipeline(
            "automatic-speech-recognition",
            model=cfg["asr"],
            device=cfg["asr_device"],
            chunk_length_s=30,
        )

    def run(self, source, mode, tool, a, b, k, focus, box):
        span = (a, b)
        if tool == "subtitles":
            lines = [s["text"] for s in source.subtitles if s["start"] < b and s["end"] > a]
            return Observation(tool, "text", span, [], "\n".join(lines)), []
        if tool == "asr":
            text = self.recognizer(source.audio(a, b))["text"]
            return Observation(tool, "speech", span, [], text), []

        strategy = mode if tool == "survey" else "uniform"
        if tool == "clip":
            # Center a run of k successive frame periods inside the requested interval.
            width = min(b - a, k / source.rate)
            mid = (a + b) / 2
            a, b = mid - width / 2, mid + width / 2
            span = (a, b)
        pairs = sample(source, a, b, k, strategy, box)
        times, images = map(list, zip(*pairs))
        payload = {"focus": focus, "frame_times_seconds": times}
        if tool == "ocr" or strategy == "event_ocr":
            r = self.frozen.ask(
                "Transcribe only visible text, prefixed with frame times. Give an empty string "
                "if no text is visible. Estimate transcription confidence.",
                payload,
                Reading,
                images,
            )
            return Observation(tool, "text", span, times, r.text, r.confidence), images
        if tool in {"event", "tvg"}:
            query = {
                "event": "Identify a salient action boundary relevant to the focus.",
                "tvg": "Locate the interval that best matches the given description.",
            }[tool]
            r = self.frozen.ask(
                query + " Use inclusive zero-based first_frame and last_frame indices in the grid. "
                "Describe what is visible without answering the QA task. Return confidence 0 "
                "and empty text for no match.",
                payload,
                Interval,
                images,
            )
            return Observation(
                tool,
                "event",
                (times[r.first_frame], times[r.last_frame]),
                times,
                r.text,
                r.confidence,
            ), images
        if tool == "vg":
            r = self.frozen.ask(
                "Ground the focus in one frame. Return its zero-based frame index, xyxy "
                "box in 0..1000, a visible description, and confidence. Return confidence 0 "
                "and empty text for no match.",
                payload,
                Grounding,
                images,
            )
            t = times[r.frame]
            return Observation(
                tool, "region", (t, t), times, r.text, r.confidence, list(r.box)
            ), images
        modality = "region" if tool == "crop" else "visual"
        return Observation(tool, modality, span, times, "RGB sequence", region=box), images
