import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from helo.benchmarks import CONVERTERS, group_score, read_track, supplemental_metrics
from helo.data import read, write_rows


def convert(root, suite, path, **kwargs):
    args = SimpleNamespace(annotations=path, videos=root, suite=suite, **kwargs)
    rows = [row | {"suite": suite} for row in CONVERTERS[suite](args)]
    write_rows(root / "manifest.jsonl", rows)
    return read(root / "manifest.jsonl")


@pytest.mark.parametrize("suite", ["MVBench", "MLVU"])
def test_task_json(tmp_path, suite):
    path = tmp_path / "task.json"
    path.write_text(
        json.dumps(
            [
                {
                    "video": "test.mp4",
                    "question": "When?",
                    "candidates": ["now", "later"],
                    "answer": "later",
                    "start": 1,
                    "end": 3,
                }
            ]
        )
    )
    (x,) = convert(tmp_path, suite, path, fps=None)
    assert x.answer == "B" and x.q.end == 3
    if suite == "MLVU":
        assert supplemental_metrics([x], [{"score": {"accuracy": 1}}])["mlvu_m_avg"] == 1


def test_unlabeled_ego_and_answer_subset(tmp_path):
    path, answers = tmp_path / "questions.json", tmp_path / "answers.json"
    path.write_text(
        json.dumps(
            [
                {"q_uid": key, "question": "Who?", **{f"option {i}": str(i) for i in range(5)}}
                for key in ["abc", "def"]
            ]
        )
    )
    answers.write_text('{"abc":3}')
    unlabeled = convert(tmp_path, "EgoSchema", path, answers=None)
    assert len(unlabeled) == 2 and unlabeled[1].answer is None
    (x,) = convert(tmp_path, "EgoSchema", path, answers=answers)
    assert x.answer == "D"


def test_long_form_options_and_subtitles(tmp_path):
    path = tmp_path / "lv.jsonl"
    write_rows(
        path,
        [
            {
                "key": "v",
                "qa": [
                    {
                        "uid": "1",
                        "question": "Who?\n(A) One\n(B) Two",
                        "answer": "B",
                        "question_type": ["people"],
                    }
                ],
            }
        ],
    )
    (x,) = convert(tmp_path, "LVBench", path)
    assert x.q.options == ["One", "Two"] and x.answer == "B"
    path = tmp_path / "long.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "a",
                    "video_id": "v",
                    "video_path": "v.mp4",
                    "question": "Who?",
                    "candidates": ["x", "y"],
                    "duration": 4,
                    "subtitle_path": "sub.json",
                    "starting_timestamp_for_subtitles": 5,
                    "correct_choice": 0,
                }
            ]
        )
    )
    (tmp_path / "sub.json").write_text(
        json.dumps(
            [
                {"timestamp": [6, 7], "text": "One"},
                {"start": "00:00:07.0", "end": "00:00:08.0", "line": "Two"},
            ]
        )
    )
    (y,) = convert(tmp_path, "LongVideoBench", path, subtitles=tmp_path)
    assert y.answer == "A" and [s["start"] for s in read_track(y.q)] == [1, 2]


def test_mme_files_and_grouped_scores(tmp_path):
    path = tmp_path / "test.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "videoID": "abc",
                    "task_type": "motion",
                    "question_id": "1",
                    "question": "How?",
                    "options": ["A. Left", "B. Right"],
                    "answer": "A",
                }
            ]
        ),
        path,
    )
    (tmp_path / "abc.srt").write_text("1\n00:00:00,500 --> 00:00:01,000\nLeft\n\n")
    (x,) = convert(tmp_path, "Video-MME", path, subtitles=tmp_path)
    assert x.q.options == ["Left", "Right"] and read_track(x.q)[0]["start"] == 0.5
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "video_id": "001",
                    "url": "https://www.youtube.com/watch?v=abc",
                    "question_id": f"001-{i}",
                    "question": "What?",
                    "options": "A. First\nB. Second",
                    "answer": "B",
                    "group_type": "logic",
                    "group_structure": "[1,[2,3],4]",
                    "third_head": "motion",
                }
                for i in range(1, 5)
            ]
        ),
        path,
    )
    write_rows(tmp_path / "001.jsonl", [{"text": "Two", "start_time": 1, "end_time": 2}])
    rows = convert(tmp_path, "Video-MME-v2", path, subtitles=tmp_path)
    assert read_track(rows[0].q)[0]["text"] == "Two" and rows[0].q.video_id == x.q.video_id
    results = supplemental_metrics(rows, [{"score": {"accuracy": s}} for s in [1, 0, 1, 1]])
    assert results["video_mme_v2_group_score"] == pytest.approx(4 / 12)
    assert group_score("relevance", "", [1, 0, 1, 1]) == 9 / 16
    assert group_score("logic", "[[1,2],3,4]", [0, 1, 1, 1]) == 0.1
    assert group_score("logic", "[1,2,3,4]", [1, 1, 0, 1]) == 0.25
