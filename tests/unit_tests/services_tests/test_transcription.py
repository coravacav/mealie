import functools
import threading
from collections.abc import Generator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import openai
import pytest
import yt_dlp
from PIL import Image

import mealie.services.openai.transcription as transcription_module
from mealie.core import exceptions
from mealie.core.dependencies import dependencies
from mealie.schema.openai.general import OpenAIText
from mealie.services.openai import transcription
from mealie.services.recipe.import_workflow.compilers.transcription import TranscriptionCompiler
from tests.utils.video import FPS, SIZE, requires_ffmpeg, shows_text, text_mask, with_text, write_video


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", True),
        ("https://www.facebook.com/reel/1433866715330175/", True),
        ("https://www.facebook.com/share/r/1DWziuVHRi/", False),
        ("https://example.com/recipe", False),
        ("", False),
    ],
)
def test_is_video_url(url: str, expected: bool):
    """
    yt-dlp's Facebook extractor matches /reel/ but not /share/r/ share links.
    Those are handled by following redirects in the import workflow.
    """

    assert transcription.is_video_url(url) is expected


def test_transcription_compiler_uses_resolved_url(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        transcription,
        "is_video_url",
        lambda url: url == "https://www.facebook.com/reel/1433866715330175/",
    )

    ctx = Mock()
    ctx.input.url = "https://www.facebook.com/share/r/1DWziuVHRi/"
    ctx.resolved_url = "https://www.facebook.com/reel/1433866715330175/"
    ctx.ai.provider_settings.ai_enabled = True

    compiler = TranscriptionCompiler(ctx)
    assert compiler.can_compile() is True
    assert compiler._url() == ctx.resolved_url


class _SettingsStub:
    YTDLP_COOKIEFILE: str | None = None


@pytest.fixture()
def settings_stub(monkeypatch):
    s = _SettingsStub()

    def _fake_get_app_settings():
        return s

    monkeypatch.setattr(transcription_module, "get_app_settings", _fake_get_app_settings)
    return s


class _FakeYoutubeDL:
    """Records the ydl_opts it was constructed with instead of hitting the network."""

    last_opts: dict | None = None

    def __init__(self, opts: dict):
        _FakeYoutubeDL.last_opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def extract_info(self, url: str, download: bool = True):
        Path(_FakeYoutubeDL.last_opts["outtmpl"] % {"ext": "mp3"}).touch()
        return {"title": "Fake Title", "description": "Fake Description", "thumbnail": None}


@pytest.fixture()
def fake_yt_dlp(monkeypatch):
    _FakeYoutubeDL.last_opts = None
    monkeypatch.setattr("yt_dlp.YoutubeDL", _FakeYoutubeDL)
    return _FakeYoutubeDL


def test_download_video_omits_cookiefile_by_default(settings_stub, fake_yt_dlp, tmp_path):
    transcription_module.download_video("https://example.com/video", tmp_path)

    assert "cookiefile" not in fake_yt_dlp.last_opts


def test_download_video_ignores_the_playlist_of_a_video(settings_stub, fake_yt_dlp, tmp_path):
    transcription_module.download_video("https://example.com/video?list=1", tmp_path)

    assert fake_yt_dlp.last_opts["noplaylist"] is True


def test_download_video_passes_configured_cookiefile(settings_stub, fake_yt_dlp, tmp_path):
    settings_stub.YTDLP_COOKIEFILE = "/data/cookies.txt"

    transcription_module.download_video("https://example.com/video", tmp_path)

    assert fake_yt_dlp.last_opts["cookiefile"] == "/data/cookies.txt"


_RealYoutubeDL = yt_dlp.YoutubeDL


def _format(format_id: str, vcodec: str, acodec: str, ext: str, tbr: int) -> dict:
    return {
        "format_id": format_id,
        "ext": ext,
        "vcodec": vcodec,
        "acodec": acodec,
        "tbr": tbr,
        "url": f"https://example.com/{format_id}",
        "protocol": "https",
    }


def _tiktok_formats() -> list[dict]:
    return [
        _format("audio", "none", "aac", "m4a", 128),
        _format("download", "h264", "aac", "mp4", 900),
        _format("bytevc1_540p_773910-0", "h265", "aac", "mp4", 773),
        _format("h264_720p_1335847-0", "h264", "aac", "mp4", 1335),
        _format("bytevc1_1080p_2229843-0", "h265", "aac", "mp4", 2229),
    ]


def _youtube_formats() -> list[dict]:
    return [
        _format("251", "none", "opus", "webm", 130),
        _format("18", "avc1", "mp4a", "mp4", 500),
    ]


def _audio_only_formats() -> list[dict]:
    return [
        _format("251", "none", "opus", "webm", 130),
        _format("140", "none", "mp4a", "m4a", 128),
    ]


def _select_format(selector: str, formats: list[dict]) -> dict:
    info = {
        "id": "test",
        "title": "test",
        "extractor": "test",
        "webpage_url": "https://example.com/video",
        "formats": [dict(f) for f in formats],
    }
    with _RealYoutubeDL({"format": selector, "quiet": True}) as ydl:
        return ydl.process_video_result(info, download=False)


@pytest.mark.parametrize(
    "formats",
    [_tiktok_formats(), _youtube_formats()],
    ids=["tiktok", "youtube"],
)
def test_download_video_selects_format_with_video_and_audio(settings_stub, fake_yt_dlp, tmp_path, formats):
    transcription_module.download_video("https://example.com/video", tmp_path)

    selected = _select_format(fake_yt_dlp.last_opts["format"], formats)

    assert selected["vcodec"] != "none"
    assert selected["acodec"] != "none"


def test_download_video_falls_back_to_audio_only_format(settings_stub, fake_yt_dlp, tmp_path):
    transcription_module.download_video("https://example.com/video", tmp_path)

    selected = _select_format(fake_yt_dlp.last_opts["format"], _audio_only_formats())

    assert selected["vcodec"] == "none"
    assert selected["acodec"] != "none"


def _sized(video_format: dict, width: int, height: int) -> dict:
    return {**video_format, "width": width, "height": height}


@pytest.mark.parametrize(
    ("formats", "expected"),
    [
        (_tiktok_formats(), "download"),
        (
            [
                _format("251", "none", "opus", "webm", 130),
                _sized(_format("160", "avc1", "none", "mp4", 110), 144, 256),
                _sized(_format("135", "avc1", "none", "mp4", 1000), 480, 854),
                _sized(_format("137", "avc1", "none", "mp4", 4400), 1080, 1920),
            ],
            "135+251",
        ),
        (
            [
                _sized(_format("low", "avc1", "mp4a", "mp4", 100), 256, 144),
                _sized(_format("mid", "avc1", "mp4a", "mp4", 900), 854, 480),
                _sized(_format("high", "avc1", "mp4a", "mp4", 4400), 1920, 1080),
            ],
            "mid",
        ),
        ([_sized(_format(str(h), "avc1", "mp4a", "mp4", h), h * 16 // 9, h) for h in (144, 360)], "360"),
        ([_sized(_format(str(h), "avc1", "none", "mp4", h), h * 16 // 9, h) for h in (144, 480, 2160)], "480"),
        (_audio_only_formats(), "251"),
    ],
    ids=["tiktok", "youtube", "combined", "low-resolution", "no-audio", "audio-only"],
)
def test_download_video_with_picture_selects_smallest_readable_format(
    settings_stub, fake_yt_dlp, tmp_path, formats, expected
):
    transcription_module.download_video("https://example.com/video", tmp_path, with_picture=True)

    assert _select_format(fake_yt_dlp.last_opts["format"], formats)["format_id"] == expected


def test_download_video_raises_if_nothing_was_downloaded(settings_stub, fake_yt_dlp, tmp_path, monkeypatch):
    """yt-dlp only logs a failed download, so it must not be mistaken for a video without audio."""

    monkeypatch.setattr(fake_yt_dlp, "extract_info", lambda *_, **__: {"title": "Title", "description": "Caption"})

    with pytest.raises(exceptions.VideoDownloadError):
        transcription_module.download_video("https://example.com/video", tmp_path)

    # nothing was requested other than the description and subtitles
    video = transcription_module.download_video("https://example.com/video", tmp_path, with_audio=False)
    assert fake_yt_dlp.last_opts["skip_download"] is True
    assert video["description"] == "Caption"


SCREEN_TEXT = "2 cups flour"


@pytest.fixture()
def video_server(tmp_path: Path) -> Generator[tuple[Path, str]]:
    """Serves a directory, so that yt-dlp itself can download generated videos without internet access."""

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    directory = tmp_path / "served"
    directory.mkdir()
    with ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(directory))) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield directory, f"http://127.0.0.1:{server.server_port}"
        server.shutdown()


@pytest.fixture()
def temp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "mealie-temp"
    path.mkdir()
    monkeypatch.setattr(dependencies, "app_dirs", Mock(TEMP_DIR=path))
    return path


def _video(path: Path, audio: str | None) -> Path:
    background = Image.new("RGB", SIZE, (70, 45, 30))
    text = with_text(background, text_mask(SCREEN_TEXT))
    # the text shows for one second
    return write_video(path, [text if FPS <= index < 2 * FPS else background for index in range(4 * FPS)], audio)


def _ai(*, audio: bool = True, image: bool = True) -> Mock:
    ai = Mock()
    ai.audio_provider = Mock() if audio else None
    ai.image_provider = Mock() if image else None
    ai.transcribe_audio = AsyncMock(return_value="")
    ai.get_response = AsyncMock(return_value=OpenAIText(text=SCREEN_TEXT))
    return ai


@requires_ffmpeg
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("audio", "is_transcribed"),
    [(None, False), ("anullsrc", True), ("sine=frequency=440", True)],
    ids=["no-audio-track", "silence", "music"],
)
async def test_read_video_without_speech(settings_stub, video_server, temp_dir, audio, is_transcribed):
    directory, base_url = video_server
    _video(directory / "video.mp4", audio)

    ai = _ai()
    sent_frames: list[bool] = []

    async def get_response(prompt, message, *, response_schema, attachments):
        sent_frames.extend(shows_text(attachment.path, text_mask(SCREEN_TEXT)) for attachment in attachments)
        return OpenAIText(text=SCREEN_TEXT)

    ai.get_response = get_response
    progress = AsyncMock()
    video = await transcription.read_video(f"{base_url}/video.mp4", ai, progress)

    assert video
    assert SCREEN_TEXT in video.text
    assert not video.has_transcript
    assert True in sent_frames
    assert ai.transcribe_audio.await_count == is_transcribed
    assert progress.await_count == 1 + is_transcribed
    assert list(temp_dir.iterdir()) == []


@requires_ffmpeg
@pytest.mark.asyncio
async def test_read_video_without_image_provider(settings_stub, video_server, temp_dir):
    directory, base_url = video_server
    _video(directory / "video.mp4", "sine")

    ai = _ai(image=False)
    ai.transcribe_audio = AsyncMock(return_value="Mix the flour.")
    video = await transcription.read_video(f"{base_url}/video.mp4", ai, AsyncMock())

    assert video
    assert video.has_transcript
    assert "Mix the flour." in video.text
    ai.get_response.assert_not_awaited()


@requires_ffmpeg
@pytest.mark.asyncio
async def test_read_video_cleans_up_after_failure(settings_stub, video_server, temp_dir, monkeypatch):
    directory, base_url = video_server
    size = _video(directory / "video.mp4", "sine").stat().st_size

    ai = _ai()
    ai.transcribe_audio = AsyncMock(side_effect=Exception("failed"))
    with pytest.raises(exceptions.OpenAIServiceError):
        await transcription.read_video(f"{base_url}/video.mp4", ai, AsyncMock())
    assert list(temp_dir.iterdir()) == []

    monkeypatch.setattr(transcription_module, "MAX_DOWNLOAD_BYTES", size // 2)
    with pytest.raises(exceptions.VideoDownloadError, match="larger than"):
        await transcription.read_video(f"{base_url}/video.mp4", ai, AsyncMock())
    assert list(temp_dir.iterdir()) == []


def _provider_error(error: Exception) -> Exception:
    """Wraps an error as `OpenAIService.get_response` does."""

    wrapped = Exception("OpenAI Request Failed")
    wrapped.__cause__ = error
    return wrapped


_REQUEST = httpx.Request("POST", "http://localhost/v1/chat/completions")
_UNREACHABLE = _provider_error(openai.APIConnectionError(request=_REQUEST))
_REJECTED = _provider_error(
    openai.BadRequestError("Rejected", response=httpx.Response(400, request=_REQUEST), body=None)
)


@pytest.fixture()
def video_with_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    frames = [tmp_path / f"frame-{index}.jpg" for index in range(6)]
    monkeypatch.setattr(transcription_module, "select_frames", lambda *_: frames)
    return {"video": tmp_path / "mealie.mp4", "transcription": "", "description": "Caption"}


@pytest.mark.asyncio
async def test_frames_are_read_in_batches(video_with_frames):
    ai = _ai()
    ai.get_response.side_effect = [OpenAIText(text="2 cups flour"), OpenAIText(text="")]

    assert await transcription.resolve_screen_text(video_with_frames, ai) == "2 cups flour"
    assert [len(call.kwargs["attachments"]) for call in ai.get_response.await_args_list] == [4, 2]


@pytest.mark.asyncio
async def test_frames_are_read_one_by_one_if_provider_rejects_several(video_with_frames):
    async def get_response(prompt, message, *, response_schema, attachments):
        if len(attachments) > 1:
            raise _REJECTED
        return OpenAIText(text=attachments[0].filename)

    ai = _ai()
    ai.get_response = AsyncMock(side_effect=get_response)

    text = await transcription.resolve_screen_text(video_with_frames, ai)
    assert text.splitlines() == [f"frame-{index}.jpg" for index in range(6)]
    assert ai.get_response.await_count == 7


@pytest.mark.asyncio
async def test_frames_are_skipped_if_provider_answers_with_error(video_with_frames):
    ai = _ai()
    ai.get_response.side_effect = _REJECTED
    assert await transcription.resolve_screen_text(video_with_frames, ai) == ""
    assert ai.get_response.await_count == 2

    # the frames were the only thing left to read
    with pytest.raises(exceptions.OpenAIServiceError):
        await transcription.resolve_screen_text({**video_with_frames, "description": ""}, ai)


@pytest.mark.asyncio
async def test_unreachable_image_provider_fails_the_import(video_with_frames):
    ai = _ai()
    ai.get_response.side_effect = _UNREACHABLE

    with pytest.raises(exceptions.OpenAIServiceError) as error:
        await transcription.resolve_screen_text(video_with_frames, ai)

    assert error.value.__cause__
    assert isinstance(error.value.__cause__.__cause__, openai.APIConnectionError)
    assert ai.get_response.await_count == 1
