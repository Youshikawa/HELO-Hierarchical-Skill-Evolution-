"""Create a local four-second video and a labeled question without downloading data."""

from pathlib import Path

import av
from PIL import Image, ImageDraw

from helo.data import write_rows


def make_clip(path):
    with av.open(str(path), "w") as video:
        stream = video.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 320, 192, "yuv420p"
        for i in range(40):
            image = Image.new("RGB", (320, 192), "white")
            color = "red" if i < 20 else "blue"
            x = 20 + i * 5
            ImageDraw.Draw(image).rectangle((x, 55, x + 80, 135), fill=color)
            video.mux(stream.encode(av.VideoFrame.from_image(image)))
        video.mux(stream.encode())


if __name__ == "__main__":
    root = Path("data/demo")
    root.mkdir(parents=True, exist_ok=True)
    make_clip(root / "square.mp4")
    write_rows(
        root / "qa.jsonl",
        [
            {
                "id": "square-color",
                "video_id": "demo/square",
                "suite": "custom",
                "video": "square.mp4",
                "question": "What color is the square at the end?",
                "options": ["Red", "Blue", "Green", "Yellow"],
                "answer": "B",
            }
        ],
    )
