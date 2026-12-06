import json
from dataclasses import replace

import pytest

from helo.data import Example, nextqa, read, split_check, star, write_rows


def test_sources_and_leakage(tmp_path):
    (tmp_path / "map_vid_vidorID.json").write_text('{"12":"0101/320"}')
    (tmp_path / "train.csv").write_text(
        "video,qid,question,answer,type,a0,a1,a2,a3,a4\n12,3,What?,2,DC,a,b,c,d,e\n"
    )
    (tmp_path / "STAR_train.json").write_text(
        json.dumps(
            [
                {
                    "question_id": "Interaction_1",
                    "video_id": "X1",
                    "start": 1.5,
                    "end": 4,
                    "question": "Why?",
                    "choices": [{"choice": "open"}, {"choice": "close"}],
                    "answer": "open",
                }
            ]
        )
    )
    out = tmp_path / "train.jsonl"
    write_rows(out, [*nextqa(tmp_path, tmp_path), *star(tmp_path, tmp_path)])
    a, b = read(out)
    assert a.answer == "C" and a.q.video.endswith("/0101/320.mp4")
    assert b.answer == "A" and b.q.start == 1.5 and b.q.end == 4
    c = Example(replace(a.q, video="/different", video_id="independent", suite="custom"), None)
    split_check([a], [b], [c])
    with pytest.raises(ValueError, match="video_id"):
        split_check([a], [b], [Example(replace(c.q, video_id=b.q.video_id), None)])
    with pytest.raises(ValueError, match="share video"):
        split_check([a], [b], [Example(replace(c.q, video=a.q.video), None)])
