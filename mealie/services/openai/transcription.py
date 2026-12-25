import asyncio
import functools
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from mealie.core import exceptions
from mealie.core.config import get_app_settings
from mealie.core.root_logger import get_logger
from mealie.schema.openai.general import OpenAIText

from .openai import OpenAILocalImage, OpenAIService
from .video_frames import select_frames

SUBTITLE_LANGS = ["en", "fr", "es", "de", "it"]

FRAMES_PER_REQUEST = 4
"""Keeps a request within the image limits and context sizes of local models and stricter providers"""

MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024

AUDIO_FORMAT = "worst[vcodec!=none][acodec!=none]/bestaudio/best"

VIDEO_FORMAT = "/".join(
    [
        # the smallest video in which overlay text is readable
        "worst[vcodec!=none][acodec!=none][width>=?480][height>=?480]",
        "worstvideo[width>=480][height>=480]+bestaudio",
        # nothing is that large, so take the largest
        "best[vcodec!=none][acodec!=none]",
        "bestvideo+bestaudio",
        # no audio at all
        "worstvideo[width>=480][height>=480]",
        AUDIO_FORMAT,
    ]
)
"""
Selects a file that has a picture. Like `AUDIO_FORMAT`, it only takes separate audio if there is no
combined format, because TikTok's separate audio is the post's background track.
"""

logger = get_logger()


class TranscribedAudio(TypedDict):
    audio: Path
    subtitle: Path | None
    title: str
    description: str
    thumbnail_url: str | None
    transcription: str
    video: NotRequired[Path | None]


@dataclass
class VideoContent:
    """Everything that was read from a video, as one text document."""

    title: str
    text: str
    has_transcript: bool
    thumbnail_url: str | None


@functools.cache
def get_yt_dlp_extractors() -> list:
    """Build and cache the yt-dlp extractor list once per process lifetime."""
    import yt_dlp
    from yt_dlp.extractor.generic import GenericIE

    return [ie for ie in yt_dlp.extractor.gen_extractors() if ie.working() and not isinstance(ie, GenericIE)]


def is_video_url(url: str) -> bool:
    """Whether yt-dlp recognizes the URL as something it can download."""

    if not url:
        return False

    return any(ie.suitable(url) for ie in get_yt_dlp_extractors())


def parse_subtitle_content(subtitle_content: str) -> str:
    # TODO: is there a better way to parse subtitles that's more efficient?

    lines = []
    for line in subtitle_content.split("\n"):
        if line.strip() and not line.startswith("WEBVTT") and "-->" not in line and not line.isdigit():
            lines.append(line.strip())

    raw_content = " ".join(lines)
    content = re.sub(r"<[^>]+>", "", raw_content)
    return content


def _limit_download_size(progress: dict[str, Any]) -> None:
    if (progress.get("downloaded_bytes") or 0) > MAX_DOWNLOAD_BYTES:
        from yt_dlp.utils import DownloadCancelled

        raise DownloadCancelled(f"The video is larger than {MAX_DOWNLOAD_BYTES} bytes")


def download_video(
    url: str, temp_path: Path, *, with_audio: bool = True, with_picture: bool = False
) -> TranscribedAudio:
    """
    Downloads a video's subtitles, its audio, and optionally its picture. Without either of the
    latter, nothing but the subtitles is downloaded.

    The `audio` path does not exist if the video has no audio track.
    """

    import yt_dlp

    output_template = temp_path / "mealie"  # No extension here

    needs_media = with_audio or with_picture
    ydl_opts = {
        "format": VIDEO_FORMAT if with_picture else AUDIO_FORMAT,
        "outtmpl": str(output_template) + ".%(ext)s",
        "quiet": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": SUBTITLE_LANGS,
        "skip_download": not needs_media,
        # a link that was shared from within a playlist means that one video
        "noplaylist": True,
        "match_filter": yt_dlp.utils.match_filter_func("!is_live"),
        "progress_hooks": [_limit_download_size],
        "keepvideo": with_picture,
        "ignoreerrors": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "32",
            }
        ],
        "postprocessor_args": ["-ac", "1"],
    }

    settings = get_app_settings()
    if settings.YTDLP_COOKIEFILE:
        ydl_opts["cookiefile"] = settings.YTDLP_COOKIEFILE

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

            if info is None:
                raise exceptions.VideoDownloadError(
                    "Failed to extract video information. The video may be unavailable or the URL is invalid."
                )

            sub_path = None
            for lang in SUBTITLE_LANGS:
                potential_path = output_template.with_suffix(f".{lang}.vtt")
                if potential_path.exists():
                    sub_path = potential_path
                    break

            # yt-dlp only logs a failed download, which must not pass for a video without audio
            media = [path for path in temp_path.iterdir() if path.suffix not in (".vtt", ".part", ".ytdl")]
            if needs_media and not media and not sub_path:
                raise exceptions.VideoDownloadError("Failed to download the video file.")

            audio_path = output_template.with_suffix(".mp3")
            pictures = [path for path in media if path != audio_path] if with_picture else []

            return {
                "audio": audio_path,
                # separate video and audio files are kept beside the larger file they were merged into
                "video": max(pictures, key=lambda path: path.stat().st_size, default=None),
                "subtitle": sub_path,
                "title": info.get("title", ""),
                "description": info.get("description", ""),
                "thumbnail_url": info.get("thumbnail") or None,
                "transcription": "",
            }
    except exceptions.VideoDownloadError:
        raise
    except Exception as e:
        raise exceptions.VideoDownloadError(f"Failed to download video: {e}") from e


def read_subtitles(video_data: TranscribedAudio) -> str:
    """Reads the downloaded subtitle file, if there is one. Returns an empty string on failure."""

    subtitle_path = video_data["subtitle"]
    if not subtitle_path:
        return ""

    try:
        with open(subtitle_path, encoding="utf-8") as f:
            subtitle_content = f.read()

        logger.info("Using subtitles from video instead of transcription")
        return parse_subtitle_content(subtitle_content)
    except Exception:
        logger.exception("Failed to read subtitles, falling back to transcription")
        return ""


async def resolve_transcription(
    video_data: TranscribedAudio,
    openai_service: OpenAIService,
    before_transcribe: Callable[[], Awaitable[None]] | None = None,
) -> str:
    """
    Resolves a video's transcript, preferring one that's already known, then its subtitles,
    and falling back to transcribing the audio with AI. `before_transcribe` is awaited only
    if that fallback is needed.

    Returns an empty string if there is no speech to transcribe, or no audio provider to do it.
    """

    if video_data["transcription"]:
        return video_data["transcription"]

    if subtitles := read_subtitles(video_data):
        return subtitles

    if not openai_service.audio_provider:
        return ""

    if not video_data["audio"].exists():
        logger.info("The video has no audio track to transcribe")
        return ""

    if before_transcribe:
        await before_transcribe()

    try:
        transcript = await openai_service.transcribe_audio(video_data["audio"])
    except exceptions.RateLimitError:
        raise
    except Exception as e:
        raise exceptions.OpenAIServiceError(f"Failed to transcribe audio: {e}") from e

    return (transcript or "").strip()


async def resolve_screen_text(
    video_data: TranscribedAudio,
    openai_service: OpenAIService,
    before_read: Callable[[], Awaitable[None]] | None = None,
) -> str:
    """
    Reads a video's on-screen text with the image provider. Returns an empty string if there is none,
    or no image provider. `before_read` is awaited only if there are frames to read.
    """

    import openai

    video_path = video_data.get("video")
    if not (video_path and openai_service.image_provider):
        return ""

    try:
        frames = await asyncio.to_thread(select_frames, video_path, video_path.parent)
    except Exception:
        logger.exception("Failed to select frames from the video, continuing without them")
        return ""

    if frames and before_read:
        await before_read()

    prompt = openai_service.get_prompt("system.read-video-frames")
    batch_size = FRAMES_PER_REQUEST
    texts: list[str] = []
    while frames:
        batch = frames[:batch_size]
        try:
            response = await openai_service.get_response(
                prompt,
                f"Attached: {len(batch)} frame(s) of a cooking video, in order.",
                response_schema=OpenAIText,
                attachments=[OpenAILocalImage(filename=frame.name, path=frame) for frame in batch],
            )
        except exceptions.RateLimitError:
            raise
        except Exception as e:
            if len(batch) > 1 and isinstance(e.__cause__, openai.APIStatusError):
                # some providers accept only one image per request
                logger.warning(f"Failed to read {len(batch)} frames at once, reading them one by one ({e})")
                batch_size = 1
                continue

            # A provider that can't be reached may be back later, so fail instead of saving an incomplete recipe
            has_other_source = video_data["transcription"] or video_data["description"]
            if isinstance(e.__cause__, openai.APIConnectionError) or not has_other_source:
                raise exceptions.OpenAIServiceError(f"Failed to read video frames: {e}") from e

            logger.exception("Failed to read the remaining video frames, continuing without them")
            break

        frames = frames[batch_size:]
        if response and (text := response.text.strip()):
            texts.append(text)

    return "\n".join(texts)


async def read_video(
    url: str, openai_service: OpenAIService, report_progress: Callable[[str], Awaitable[None]]
) -> VideoContent | None:
    """
    Downloads a video and reads its description, transcript, and on-screen text, as far as the
    group's providers allow. `report_progress` is passed a translation key.

    Returns None if there is nothing besides a title.
    """

    from mealie.core.dependencies.dependencies import get_temporary_path

    with get_temporary_path() as temp_path:
        video_data = await asyncio.to_thread(
            download_video,
            url,
            temp_path,
            with_audio=bool(openai_service.audio_provider),
            with_picture=bool(openai_service.image_provider),
        )
        video_data["transcription"] = await resolve_transcription(
            video_data,
            openai_service,
            before_transcribe=lambda: report_progress("recipe.create-progress.transcribing-audio-with-ai"),
        )
        screen_text = await resolve_screen_text(
            video_data,
            openai_service,
            before_read=lambda: report_progress("recipe.create-progress.reading-images-with-ai"),
        )

    sections = [
        ("Video description", video_data["description"]),
        ("On-screen text", screen_text),
        ("Video transcript", video_data["transcription"]),
    ]
    parts = [f"## {heading}\n\n{text}" for heading, text in sections if text]
    if not parts:
        logger.error("Could not read anything from the video (no description, on-screen text, or speech)")
        return None

    title = video_data["title"]
    return VideoContent(
        title=title,
        text="\n\n".join([f"# {title}", *parts] if title else parts),
        has_transcript=bool(video_data["transcription"]),
        thumbnail_url=video_data["thumbnail_url"],
    )
