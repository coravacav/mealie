"""Generates short test videos with ffmpeg, so that none have to be bundled."""

import functools
import random
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageDraw, ImageFont

requires_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg is not installed"
)

SIZE = (288, 512)
FPS = 10


def text_mask(text: str, position: tuple[int, int] = (24, 200)) -> Image.Image:
    mask = Image.new("L", SIZE, 0)
    ImageDraw.Draw(mask).text(position, text, fill=255, font=ImageFont.load_default(24))
    return mask


def with_text(frame: Image.Image, *masks: Image.Image) -> Image.Image:
    for mask in masks:
        frame = Image.composite(Image.new("RGB", frame.size, "white"), frame, mask)
    return frame


def shows_text(frame: Path, mask: Image.Image) -> bool:
    """Whether the frame is white wherever the text is, and is not simply white around it too."""

    with Image.open(frame) as image:
        gray = image.convert("L")

    def brightness(area: Image.Image) -> float:
        histogram = gray.histogram(area)
        return sum(value * count for value, count in enumerate(histogram)) / sum(histogram)

    strokes = mask.point([255 if value > 200 else 0 for value in range(256)])
    around = ImageChops.invert(mask.point([255 if value else 0 for value in range(256)]))
    return brightness(strokes) > 190 and brightness(around) < 170


@functools.cache
def _texture() -> Image.Image:
    noise = random.Random(0).randbytes(36 * 64)
    return Image.frombytes("L", (36, 64), noise).resize(SIZE, Image.Resampling.BICUBIC)


def moving_background(index: int) -> Image.Image:
    """A detailed picture that slides past, as footage from a moving camera does."""

    shifted = ImageChops.offset(_texture(), index * 5, index * 3)
    return Image.merge("RGB", [shifted.point([int(v * tint) for v in range(256)]) for tint in (0.8, 0.5, 0.3)])


def write_video(path: Path, frames: list[Image.Image], audio: str | None = None) -> Path:
    """Encodes frames at `FPS`, with the output of an ffmpeg audio source (e.g. `sine`) if one is given."""

    width, height = frames[0].size
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{width}x{height}", "-r", str(FPS), "-i", "-"]
    if audio:
        command += ["-f", "lavfi", "-i", audio, "-shortest"]
    command += ["-pix_fmt", "yuv420p", str(path)]

    subprocess.run(command, input=b"".join(frame.tobytes() for frame in frames), check=True, capture_output=True)
    return path
