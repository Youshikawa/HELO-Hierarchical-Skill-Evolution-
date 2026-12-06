from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image

from helo.media import Source, Tools, sample
from helo.runtime import Episode, rollout, route
from helo.services import Grounding, Interval, Reading


def test_video_and_decisions(question, library, cfg):
    actions = iter(
        [
            "OPEN detail compare",
            "LOOK frames 0 4 2 | check both ends",
            "THINK clear e1 | The final square is blue.",
            "ANSWER B e1",
        ]
    )

    class Actor:
        def generate(self, messages, sample):
            assert "reference" not in str(messages)
            assert question.video not in str(messages)
            if len(messages) == 6:
                media = messages[-1]["content"][1:]
                assert len(media) == 2
                assert media[0]["image"].getpixel((110, 80))[0] > 240
                assert media[1]["image"].getpixel((210, 80))[2] > 240
            return SimpleNamespace(text=next(actions), n_input=10, n_output=5)

    t = rollout(question, library, Actor(), Tools(None), cfg, 6).trace
    assert t.answer == "B" and t.citations == ["e1"]
    assert t.frames == 2 and t.tools == 1 and t.inputs == 40 and t.outputs == 20
    assert t.ledger["e1"]["timestamps"] == [1.0, 3.0]


def test_protocol_never_invents_an_answer(question, library):
    with Source(question, 384) as video:
        env = Episode(question, video, library, Tools(None), (4, "uniform_event"))
        for action in [
            "ANSWER A e1",
            "OPEN unknown timeline",
            "OPEN detail compare",
            "LOOK frames 0 4 5 | all",
            "LOOK frames 0 4 2 | compare",
            "LOOK frames 0 4 2 | repeated request",
            "THINK clear e9 | guess",
            "THINK conflict e1 | unclear",
            "ANSWER B e1",
            "THINK clear e1 | guess",
        ]:
            env.act(action)
        assert env.trace.answer is None
        assert env.trace.violations == [
            "unsupported_answer",
            "invalid_skill",
            "outside_video_or_budget",
            "duplicate_call",
            "unregistered_evidence",
            "unsupported_answer",
            "unregistered_evidence",
        ]
        env.act("LOOK crop 2 4 1 | 250 250 750 750")
        env.act("THINK clear e2 | blue at the end")
        env.act("ANSWER B e1")
        assert env.trace.answer is None
        env.act("ANSWER B e2")
        assert env.trace.answer == "B"


def test_verbal_obligation(question, library):
    q = replace(
        question, question="What did she say?", subtitles=[{"start": 0, "end": 2, "text": "red"}]
    )
    assert route(q, library) == "verbal"
    with Source(q, 384) as video:
        env = Episode(q, video, library, Tools(None), (8, "uniform_scene"))
        env.act("OPEN language align")
        assert "asr" not in env.available
        env.act("LOOK frames 0 2 2 | speaker")
        result, _ = env.act("THINK clear e1 | red")
        assert "unresolved" in result
        env.act("LOOK subtitles 0 2 0 | speaker")
        env.act("THINK clear e2 | red")
        env.act("ANSWER A e2")
        assert env.trace.answer == "A"


@pytest.mark.parametrize("mode", ["uniform_event", "uniform_scene", "hierarchical", "event_ocr"])
def test_frame_budget_and_clips(question, mode):
    with Source(replace(question, start=1, end=3), 384) as video:
        assert video.duration == 2
        for n in range(1, 15):
            frames = sample(video, 0, 2, n, mode)
            assert len(frames) == n
            assert all(0 <= t < 2 for t, im in frames)
        clip, _ = Tools(None).run(video, mode, "clip", 0, 2, 4, "movement", None)
        assert clip.timestamps == [0.8, 0.9, 1.0, 1.1]


def test_frame_directory_and_regions(question, tmp_path):
    for i in range(4):
        Image.new("RGB", (160, 80), "orange").save(tmp_path / f"{i}.jpg")
    with Source(replace(question, video=str(tmp_path), fps=2), 384) as source:
        t, image = source.frame(1.3, [0, 0, 500, 500])
        assert t == 1 and image.size == (80, 40)


def test_tool_normalization(question):
    class Reader:
        def ask(self, instruction, payload, schema, images):
            assert len(images) == 2
            return {
                Reading: Reading(text="sign", confidence=0.9),
                Interval: Interval(text="move", first_frame=0, last_frame=1, confidence=1),
                Grounding: Grounding(text="square", frame=1, box=(2, 4, 60, 80), confidence=0.8),
            }[schema]

    with Source(question, 384) as source:
        tools = Tools(Reader())
        for tool in ("vg", "tvg", "event", "ocr"):
            obs, images = tools.run(source, "uniform", tool, 0, 4, 2, "square", None)
            assert len(images) == 2 and obs.confidence > 0
            if tool == "vg":
                assert obs.span == (3, 3) and obs.region == [2, 4, 60, 80]
            if tool in {"tvg", "event"}:
                assert obs.span == (1, 3)
