import json
import subprocess
from dataclasses import replace

import httpx
import numpy as np
import pytest
from PIL import Image

from helo.media import Source
from helo.services import Frozen, Reading


def test_frozen_vision_request_and_http_errors(cfg):
    calls = []

    def serve(request):
        payload = json.loads(request.content)
        calls.append(payload)
        if len(calls) == 2:
            return httpx.Response(503)
        result = json.dumps({"text": "title", "confidence": 0.9})
        return httpx.Response(200, json={"choices": [{"message": {"content": result}}]})

    teacher = Frozen(cfg["services"])
    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        teacher.http = client
        reading = teacher.ask("Read", {"focus": "title"}, Reading, [Image.new("RGB", (32, 32))])
        assert reading.text == "title"
        assert calls[0]["temperature"] == 0
        assert calls[0]["structured_outputs"]["json"]["title"] == "Reading"
        assert calls[0]["messages"][1]["content"][1]["image_url"]["url"].startswith(
            "data:image/jpeg"
        )
        with pytest.raises(httpx.HTTPStatusError):
            teacher.ask("Read", {}, Reading)
    assert len(calls) == 2


def test_ffmpeg_audio_window(question, tmp_path):
    path = tmp_path / "audio.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            question.video,
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )
    with Source(replace(question, video=str(path), start=1, end=3), 384) as src:
        assert src.has_audio
        signal = src.audio(0.25, 0.75)
        assert signal.shape == (8000,)
        assert np.argmax(np.abs(np.fft.rfft(signal))) * 2 == 440
