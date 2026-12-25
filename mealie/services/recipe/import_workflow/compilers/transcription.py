from mealie.schema.openai.compiled_source import OpenAICompiledSource
from mealie.services.openai import transcription

from .base import COMPILE_SOURCE_PROMPT, SourceCompiler, SourceType


class TranscriptionCompiler(SourceCompiler):
    """
    Compiles a video into its description, on-screen text, and transcript. The image and audio
    providers do the reading, if they are configured.

    What they return is already a faithful record of the source, so no further AI call is made for
    a video with a transcript. Without one, the video may well hold no recipe, so the default
    provider is asked. If there is none, the page that the video is on is read instead.
    """

    source_type = SourceType.URL
    progress_key = "recipe.create-progress.downloading-video"

    def _url(self) -> str | None:
        return self.ctx.resolved_url or self.ctx.input.url

    def can_compile(self) -> bool:
        url = self._url()
        if not url:
            return False

        settings = self.ctx.ai.provider_settings
        if not (settings and settings.ai_enabled):
            return False

        return transcription.is_video_url(url)

    async def compile(self) -> OpenAICompiledSource | None:
        video = await transcription.read_video(self._url() or "", self.ctx.ai, self.ctx.report_progress)
        if not video:
            return None

        if not video.has_transcript:
            check = await self.ctx.ai.get_response(
                self.ctx.ai.get_prompt(COMPILE_SOURCE_PROMPT), video.text, response_schema=OpenAICompiledSource
            )
            if not (check and check.contains_recipe):
                return None

        return OpenAICompiledSource(
            contains_recipe=True,
            content=video.text,
            language=None,
            image_url=video.thumbnail_url,
        )
