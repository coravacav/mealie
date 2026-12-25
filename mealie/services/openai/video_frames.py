"""Chooses the still frames of a video that are worth sending to an image provider."""

import subprocess
from pathlib import Path

from PIL import Image, ImageChops, ImageFilter

MAX_FRAMES = 24
"""Upper bound on the frames sent to the image provider, which charges for each one"""

MAX_FRAME_DIMENSION = 1024
"""Longest side of a frame. Overlay text stays readable at this size, and providers downscale larger images."""

MAX_SECONDS = 15 * 60
"""Only this much of a video is searched for frames"""

SAMPLES_PER_SECOND = 2
"""Also the minimum spacing of the chosen frames. Text that shows for one second is in two samples."""

OUTLINE_SIZE = 384
"""Samples are compared as squares of this size. All are distorted alike, so that does not matter."""

OUTLINE_CONTRAST = 80
"""Brightness step between two pixels that counts as an outline. Overlay text exceeds it, most food does not."""

MIN_NEW_OUTLINE = OUTLINE_SIZE**2 // 1000
"""A frame with this many new outline pixels is worth sending"""

MIN_NEW_SHARE = 0.2
"""
So is one with fewer, if they are this share of its outlines: "1 tsp salt" adds few pixels when it
replaces "2 cups flour" in the same place. A quarter of `MIN_NEW_OUTLINE` is always needed.
"""

FFMPEG_SECONDS = 300


def _to_bits(image: Image.Image) -> int:
    return int.from_bytes(image.convert("1", dither=Image.Dither.NONE).tobytes())


def _sample_outlines(video: Path) -> tuple[list[int], list[int]]:
    """
    Returns the steady outlines in each sample as a bitmap, and all of its outlines thickened by a
    pixel, so that compression noise and slight movement still match.

    Steady outlines are those that stay in place until a neighboring sample. Overlay text does,
    while the food and hands behind it move.
    """

    command = ["ffmpeg", "-v", "error", "-nostdin", "-timelimit", str(FFMPEG_SECONDS), "-t", str(MAX_SECONDS)]
    command += ["-i", str(video), "-an", "-sn"]
    command += ["-vf", f"fps={SAMPLES_PER_SECOND},scale={OUTLINE_SIZE}:{OUTLINE_SIZE},format=gray"]
    command += ["-f", "rawvideo", "-"]

    size = (OUTLINE_SIZE, OUTLINE_SIZE)
    outlines: list[int] = []
    thickened: list[int] = []

    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        assert process.stdout
        while len(pixels := process.stdout.read(OUTLINE_SIZE**2)) == OUTLINE_SIZE**2:
            sample = Image.frombytes("L", size, pixels)
            contrast = ImageChops.lighter(
                ImageChops.difference(sample, ImageChops.offset(sample, 1, 0)),
                ImageChops.difference(sample, ImageChops.offset(sample, 0, 1)),
            )
            outline = contrast.point([255 if value >= OUTLINE_CONTRAST else 0 for value in range(256)])
            outlines.append(_to_bits(outline))
            thickened.append(_to_bits(outline.filter(ImageFilter.MaxFilter(3))))

    # in place, since a long video has over 1,000 bitmaps
    for index in range(len(outlines)):
        before = thickened[index - 1] if index > 0 else 0
        after = thickened[index + 1] if index + 1 < len(thickened) else 0
        outlines[index] &= before | after

    return outlines, thickened


def _choose_samples(outlines: list[int], thickened: list[int]) -> list[int]:
    """
    Repeatedly picks the sample that differs the most from every sample picked so far.

    Text that builds up line by line is picked once it is complete, because the earlier samples
    then add nothing new.
    """

    totals = [outline.bit_count() for outline in outlines]
    needed = [min(MIN_NEW_OUTLINE, max(MIN_NEW_OUTLINE // 4, total * MIN_NEW_SHARE)) for total in totals]
    new = list(totals)

    chosen: list[int] = []
    while len(chosen) < MAX_FRAMES:
        candidates = [index for index in range(len(outlines)) if new[index] >= needed[index]]
        if not candidates:
            break

        best = max(candidates, key=new.__getitem__)
        chosen.append(best)
        new = [
            min(pixels, (outline & ~thickened[best]).bit_count()) for pixels, outline in zip(new, outlines, strict=True)
        ]

    return sorted(chosen)


def select_frames(video: Path, dest: Path) -> list[Path]:
    """
    Writes the most distinct frames of a video to `dest`, favoring those with on-screen text, and
    returns them in order. Returns an empty list if the file has no picture, or a blank one.
    """

    chosen = _choose_samples(*_sample_outlines(video))
    if not chosen:
        return []

    picks = "+".join(f"eq(n,{index})" for index in chosen)
    limit = MAX_FRAME_DIMENSION
    scale = f"scale='min({limit},iw)':'min({limit},ih)':force_original_aspect_ratio=decrease"

    command = ["ffmpeg", "-v", "error", "-nostdin", "-t", str(MAX_SECONDS), "-i", str(video), "-an", "-sn"]
    command += ["-vf", f"fps={SAMPLES_PER_SECOND},select='{picks}',{scale}", "-fps_mode", "vfr"]
    command += ["-frames:v", str(len(chosen)), "-q:v", "3", str(dest / "frame-%02d.jpg")]
    subprocess.run(command, check=True, capture_output=True, timeout=FFMPEG_SECONDS)

    return sorted(dest.glob("frame-*.jpg"))
