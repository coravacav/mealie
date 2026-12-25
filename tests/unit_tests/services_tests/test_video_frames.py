from pathlib import Path

import pytest
from PIL import Image

from mealie.services.openai import video_frames
from mealie.services.openai.video_frames import select_frames
from tests.utils.video import (
    FPS,
    SIZE,
    moving_background,
    requires_ffmpeg,
    shows_text,
    text_mask,
    with_text,
    write_video,
)

pytestmark = requires_ffmpeg

INGREDIENTS = ["2 cups flour", "1 tsp salt", "250 g butter"]


@pytest.mark.parametrize("offset", [0, 0.3, 0.7], ids=lambda offset: f"offset-{offset}")
def test_finds_text_that_shows_for_one_second_over_moving_footage(tmp_path: Path, offset: float):
    masks = [text_mask(text) for text in INGREDIENTS]
    starts = [2 + offset, 5 + offset, 9 + offset]

    def frame(index: int) -> Image.Image:
        shown = [mask for mask, start in zip(masks, starts, strict=True) if start <= index / FPS < start + 1]
        return with_text(moving_background(index), *shown)

    video = write_video(tmp_path / "video.mp4", [frame(index) for index in range(12 * FPS)])
    frames = select_frames(video, tmp_path)

    for mask in masks:
        assert any(shows_text(path, mask) for path in frames)


def test_text_in_consecutive_seconds_is_found(tmp_path: Path):
    masks = [text_mask(text) for text in INGREDIENTS]
    frames = [with_text(moving_background(index), masks[index // FPS]) for index in range(3 * FPS)]
    chosen = select_frames(write_video(tmp_path / "video.mp4", frames), tmp_path)

    for mask in masks:
        assert any(shows_text(path, mask) for path in chosen)


def test_list_that_builds_up_is_sent_once_complete(tmp_path: Path):
    masks = [text_mask(text, (24, 100 + 60 * line)) for line, text in enumerate(INGREDIENTS)]
    background = Image.new("RGB", SIZE, (70, 45, 30))
    frames = [with_text(background, *masks[: 1 + index // (2 * FPS)]) for index in range(6 * FPS)]
    chosen = select_frames(write_video(tmp_path / "video.mp4", frames), tmp_path)

    assert len(chosen) == 1
    assert all(shows_text(chosen[0], mask) for mask in masks)


def test_still_picture_is_sent_once(tmp_path: Path):
    video = write_video(tmp_path / "video.mp4", [moving_background(0)] * (5 * FPS))
    assert len(select_frames(video, tmp_path)) == 1


def test_number_of_frames_is_limited(tmp_path: Path):
    # a different text every second, for longer than the limit
    seconds = video_frames.MAX_FRAMES + 6
    masks = [text_mask(chr(ord("A") + second % 26) * 8, (24, 40 + 14 * second)) for second in range(seconds)]
    background = Image.new("RGB", SIZE, (70, 45, 30))
    frames = [with_text(background, masks[index // FPS]) for index in range(seconds * FPS)]
    chosen = select_frames(write_video(tmp_path / "video.mp4", frames), tmp_path)

    assert len(chosen) == video_frames.MAX_FRAMES


@pytest.mark.parametrize(("size", "expected"), [((288, 512), (288, 512)), ((1080, 1920), (576, 1024))])
def test_large_frames_are_scaled_down(tmp_path: Path, size: tuple[int, int], expected: tuple[int, int]):
    video = write_video(tmp_path / "video.mp4", [moving_background(0).resize(size)] * FPS)
    (frame,) = select_frames(video, tmp_path)

    with Image.open(frame) as image:
        assert image.size == expected


def test_file_without_picture_has_no_frames(tmp_path: Path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video")
    assert select_frames(path, tmp_path) == []


def test_blank_video_has_no_frames(tmp_path: Path):
    video = write_video(tmp_path / "video.mp4", [Image.new("RGB", SIZE, "brown")] * FPS)
    assert select_frames(video, tmp_path) == []
