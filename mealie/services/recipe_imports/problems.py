"""Why an import stopped, and how to tell the possible causes apart."""

from collections.abc import Iterator, Sequence

from mealie.core import exceptions
from mealie.pkgs import safehttp
from mealie.schema.group.ai_providers import AIProviderOut
from mealie.schema.household.recipe_import import RecipeImportReason
from mealie.services.openai import OpenAIService

PROBE_TIMEOUT = 10
"""Seconds a provider gets to answer anything at all"""

NOT_ANSWERING_STATUSES = frozenset({502, 503, 504, *range(520, 528), 530})
"""Statuses that a proxy sends for a server that is down or starting. The numbers from 520 are Cloudflare's."""


class ImportStoppedError(Exception):
    """An import ended without a recipe. The message is a translation key."""

    def __init__(self, reason: RecipeImportReason, message_key: str, *, missing_providers: Sequence[str] = ()) -> None:
        self.reason = reason
        self.message_key = message_key
        self.missing_providers = missing_providers
        super().__init__(f"{reason}: {message_key}")


def ai_not_configured(missing_providers: Sequence[str]) -> ImportStoppedError:
    """For a video that nothing could read, or that was read only as far as the group's providers allow."""
    key = "ai-not-configured" if "default" in missing_providers else "video-partly-read"
    return ImportStoppedError(
        RecipeImportReason.ai_not_configured, f"recipe.import-inbox.{key}", missing_providers=missing_providers
    )


def ai_unreachable() -> ImportStoppedError:
    return ImportStoppedError(RecipeImportReason.ai_unreachable, "recipe.import-inbox.ai-unreachable")


def site_unreachable() -> ImportStoppedError:
    return ImportStoppedError(RecipeImportReason.site_unreachable, "recipe.import-inbox.site-unreachable")


def no_recipe() -> ImportStoppedError:
    return ImportStoppedError(RecipeImportReason.no_recipe, "recipe.import-errors.no-recipe-found")


def timed_out() -> ImportStoppedError:
    return ImportStoppedError(RecipeImportReason.error, "recipe.import-inbox.timed-out")


def other_error(problem: Exception | None = None) -> ImportStoppedError:
    key = "recipe.import-errors.unknown-error"
    if isinstance(problem, exceptions.RateLimitError):
        key = "exceptions.rate-limit-error"
    elif isinstance(problem, exceptions.VideoDownloadError):
        key = "recipe.import-errors.video-download-failed"
    elif problem and is_provider_error(problem):
        key = "recipe.import-errors.ai-request-failed"

    return ImportStoppedError(RecipeImportReason.error, key)


def _causes(problem: BaseException | None) -> Iterator[BaseException]:
    while problem:
        yield problem
        problem = problem.__cause__


def is_provider_error(problem: Exception) -> bool:
    import openai

    return any(isinstance(cause, exceptions.OpenAIServiceError | openai.OpenAIError) for cause in _causes(problem))


def is_provider_down(problem: Exception) -> bool:
    """Whether an AI request failed because nobody answered it, and not because of the answer."""
    import httpx2  # the HTTP client of the openai package
    import openai

    for cause in _causes(problem):
        # A timeout is an `APIConnectionError` too. A connection that breaks during a response is a bare httpx2 error.
        if isinstance(cause, openai.APIConnectionError | httpx2.TransportError):
            return True
        if isinstance(cause, openai.APIStatusError):
            return cause.status_code in NOT_ANSWERING_STATUSES

    return False


def is_blocked_address(problem: Exception) -> bool:
    return any(isinstance(cause, safehttp.InvalidDomainError) for cause in _causes(problem))


async def provider_answers(service: OpenAIService, provider: AIProviderOut | None) -> bool:
    """
    Asks a provider for its models, which is quick. Any answer counts, an error included. Whether the
    provider can do the work shows when it gets the work.
    """
    import openai

    if provider is None:
        return True

    try:
        async with service.get_client(provider).with_options(timeout=PROBE_TIMEOUT, max_retries=1) as client:
            await client.models.list()
    except openai.OpenAIError as e:
        return not is_provider_down(e)
    except Exception:
        # an unusual list of models, or settings that the client refuses. The real request shows which.
        service.logger.debug("Could not read the AI provider's list of models", exc_info=True)

    return True
