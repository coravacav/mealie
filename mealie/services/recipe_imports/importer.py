import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import sqlalchemy as sa
from pydantic import UUID4
from sqlalchemy.orm import Session

from mealie.core.config import get_app_settings
from mealie.core.root_logger import get_logger
from mealie.db.models.users.users import User
from mealie.lang.providers import Translator, get_locale_config, get_locale_provider, set_locale_context
from mealie.pkgs import safehttp
from mealie.repos.all_repositories import get_repositories
from mealie.repos.repository_factory import AllRepositories
from mealie.repos.repository_recipe_imports import ClaimedImport
from mealie.schema.household.recipe_import import RecipeImportReason
from mealie.schema.recipe.recipe import RecipeDraft, RecipeOut
from mealie.schema.recipe.recipe_organizers import ToolDraft
from mealie.schema.user.user import DEFAULT_INTEGRATION_ID, PrivateUser
from mealie.services import urls
from mealie.services.event_bus_service.event_bus_service import EventBusService
from mealie.services.event_bus_service.event_types import EventOperation, EventRecipeData, EventTypes
from mealie.services.openai import OpenAIService, transcription
from mealie.services.recipe.import_workflow import WorkflowContext
from mealie.services.recipe.import_workflow.exceptions import NoRecipeDataError
from mealie.services.recipe.recipe_data_service import RecipeDataService
from mealie.services.recipe.recipe_service import RecipeService
from mealie.services.scraper import recipe_scraper
from mealie.services.scraper.scraped_extras import ScrapedExtras, ScraperContext
from mealie.services.scraper.scraper import finalize_scraped_recipe
from mealie.services.scraper.scraper_strategies import (
    ABCScraperStrategy,
    RecipeScraperOpenAI,
    RecipeScraperOpenAITranscription,
    RecipeScraperOpenGraph,
)

from . import problems

ENRICHMENT_TIME_LIMIT = 300
"""Seconds that the optional AI enrichment of an ordinary recipe may take"""

PLACEHOLDER_TEXTS = frozenset(
    {"could not detect ingredients", "could not detect instructions", "no instructions found"}
)
"""What the scraper writes when it finds nothing"""

type Scraped = tuple[RecipeDraft, ScrapedExtras]
type Progress = Callable[[str], Awaitable[None]]


def _is_content(text: str | None) -> bool:
    cleaned = (text or "").strip()
    return bool(cleaned) and cleaned.rstrip(".").casefold() not in PLACEHOLDER_TEXTS


def holds_recipe(draft: RecipeDraft) -> bool:
    """A title is not a recipe. There has to be an ingredient or a step."""
    ingredients = (
        text
        for ingredient in draft.recipe_ingredient or []
        for text in (ingredient.note, ingredient.original_text, ingredient.food.name if ingredient.food else None)
    )
    steps = (step.text for step in draft.recipe_instructions or [])
    return any(_is_content(text) for text in (*ingredients, *steps))


class InboxScraper(recipe_scraper.RecipeScraper):
    """
    The scraper of an ordinary import, which keeps track of what went wrong.

    An ordinary import only needs to know that no strategy found a recipe. The inbox has to know why,
    so each strategy runs in a subclass that reports to this object.
    """

    def __init__(self, repos: AllRepositories, translator: Translator) -> None:
        # the OpenGraph strategy makes a recipe out of any page that has a title
        strategies = [s for s in recipe_scraper.DEFAULT_SCRAPER_STRATEGIES if s is not RecipeScraperOpenGraph]
        super().__init__(repos, translator, [self._watch(strategy) for strategy in strategies])

        self.ai = OpenAIService(repos)
        self.problems: list[Exception] = []
        self.source_was_read = False
        self.is_video = False
        self.videos_read: set[str] = set()
        self.provider_is_down = False
        self.answered: set[UUID4] = set()
        self.stopped_in_ai = False
        """Whether an AI strategy was running when the import was cancelled"""

    # ================================================================
    # Strategies

    def _watch(self, strategy: type[ABCScraperStrategy]) -> type[ABCScraperStrategy]:
        scraper = self

        class Watched(strategy):  # type: ignore[misc, valid-type]
            def can_scrape(self) -> bool:
                return not (self.uses_ai and scraper.provider_is_down) and super().can_scrape()

            async def parse(self, on_progress: Progress | None = None) -> Scraped | tuple[None, None]:
                try:
                    if self.uses_ai:
                        await scraper.check_before_ai(self.resource_url)
                    result = await super().parse(on_progress)
                except asyncio.CancelledError:
                    scraper.stopped_in_ai = self.uses_ai
                    raise
                except Exception as e:
                    scraper.report(e)
                    raise

                scraper.source_was_read = True
                if not result or result[0] is None or not holds_recipe(result[0]):
                    return None, None
                return result

        if issubclass(strategy, RecipeScraperOpenAITranscription):
            return self._watch_video(Watched)
        if not issubclass(strategy, RecipeScraperOpenAI):
            return Watched

        class WatchedWorkflow(Watched):
            def build_context(self, on_progress: Progress | None = None) -> WorkflowContext:
                ctx = super().build_context(on_progress)
                ctx.ai = _WatchedOpenAIService(scraper)
                return ctx

        return WatchedWorkflow

    def _watch_video(self, watched: type[Any]) -> type[ABCScraperStrategy]:
        scraper = self

        class WatchedVideo(watched):
            def can_scrape(self) -> bool:
                scraper.is_video = scraper.is_video or transcription.is_video_url(self.resource_url)
                # a page that is fetched again through FlareSolverr still has the same video
                return self.resource_url not in scraper.videos_read and super().can_scrape()

            def build_ai_service(self) -> OpenAIService:
                self.ai = _VideoAIService(self.repos)
                return self.ai

            async def parse(self, on_progress: Progress | None = None) -> Scraped | tuple[None, None]:
                scraper.videos_read.add(self.resource_url)
                result = await super().parse(on_progress)
                if self.ai.image_provider_is_down:
                    scraper.provider_is_down = True
                    raise problems.ai_unreachable()
                return result

        return WatchedVideo

    def report(self, problem: Exception) -> None:
        self.problems.append(problem)
        if problems.is_provider_down(problem):
            self.provider_is_down = True

    @property
    def missing_providers(self) -> list[str]:
        """The settings are from before the video was read, so a provider that was added since counts as new."""
        settings = self.ai.provider_settings
        providers = {
            "default": settings and settings.default_provider_id,
            "audio": settings and settings.audio_provider_id,
            "image": settings and settings.image_provider_id,
        }
        return [name for name, provider_id in providers.items() if not provider_id]

    async def check_before_ai(self, url: str) -> None:
        """
        The strategy may give the URL to yt-dlp, which does not use safehttp. The check costs little
        compared to a download, and so does finding out that there is nobody to give the download to.
        """
        settings = get_app_settings()
        await asyncio.to_thread(
            safehttp.validate_url,
            url,
            allow_hosts=settings.http_allow_list,
            deny_hosts=settings.http_disallow_list,
            log=self.logger,
        )
        if not await self.providers_answer(url):
            self.provider_is_down = True
            raise problems.ai_unreachable()

    async def providers_answer(self, url: str) -> bool:
        """Asks each provider that the URL needs, except those that already answered during this import."""
        providers = [self.ai.default_provider]
        if transcription.is_video_url(url):
            providers += [self.ai.audio_provider, self.ai.image_provider]

        for provider in providers:
            if provider is None or provider.id in self.answered:
                continue
            if not await problems.provider_answers(self.ai, provider):
                return False
            self.answered.add(provider.id)

        return True

    # ================================================================
    # Steps of the scraper

    async def _scrape_with_strategies(
        self, strategies: list[type[ABCScraperStrategy]], url: str, html: str, *args: Any, **kwargs: Any
    ) -> Scraped | tuple[None, None]:
        if html:
            self.source_was_read = True
        return await super()._scrape_with_strategies(strategies, url, html, *args, **kwargs)

    async def _enrich(self, *args: Any, **kwargs: Any) -> None:
        """An ordinary recipe is complete without AI, so it does not wait for a provider that is slow or down."""
        if not await problems.provider_answers(self.ai, self.ai.default_provider):
            self.logger.warning("The AI provider is not answering, keeping the recipe as scraped")
            return

        try:
            async with asyncio.timeout(ENRICHMENT_TIME_LIMIT):
                await super()._enrich(*args, **kwargs)
        except TimeoutError:
            self.logger.warning("The AI provider took too long, keeping the recipe as scraped")

    async def find_recipe(self, url: str) -> Scraped:
        """Returns a recipe, or raises an `ImportStoppedError` that says why there is none."""
        blocked = False
        draft: RecipeDraft | None = None
        extras: ScrapedExtras | None = None
        try:
            draft, extras = await self.scrape(url)
        except Exception as e:
            self.logger.warning(f"Could not fetch {url}: {e.__class__.__name__}: {e}")
            blocked = problems.is_blocked_address(e)

        # video sites often refuse a plain page request that yt-dlp can do without
        if draft is None and not (self.source_was_read or blocked) and transcription.is_video_url(url):
            video_strategies: list[type[ABCScraperStrategy]] = [
                strategy for strategy in self.scrapers if issubclass(strategy, RecipeScraperOpenAITranscription)
            ]
            draft, extras = await self._scrape_with_strategies(video_strategies, url, "", None)

        if draft is None or extras is None:
            raise self.explain()
        return draft, extras

    def explain(self) -> problems.ImportStoppedError:
        missing = self.missing_providers if self.is_video else []
        if "default" in missing:
            return problems.ai_not_configured(missing)
        if self.provider_is_down:
            return problems.ai_unreachable()
        if not self.source_was_read or any(problems.is_blocked_address(p) for p in self.problems):
            return problems.site_unreachable()

        failure = next((p for p in self.problems if not isinstance(p, NoRecipeDataError)), None)
        if failure:
            return problems.other_error(failure)

        # what no provider could read may hold the recipe
        return problems.ai_not_configured(missing) if missing else problems.no_recipe()


class _WatchedOpenAIService(OpenAIService):
    """The import workflow carries on when a source cannot be compiled, so its AI errors are reported from here."""

    def __init__(self, scraper: InboxScraper) -> None:
        super().__init__(scraper.repos)
        self._scraper = scraper

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await super().get_response(*args, **kwargs)
        except Exception as e:
            self._scraper.report(e)
            raise


class _VideoAIService(OpenAIService):
    """A video can be imported without its on-screen text, so a failure to read that is only visible here."""

    image_provider_is_down = False

    async def get_response(self, *args: Any, **kwargs: Any) -> Any:
        is_media_request = bool(kwargs.get("attachments"))
        try:
            response = await super().get_response(*args, **kwargs)
        except Exception as e:
            if is_media_request:
                self.image_provider_is_down = problems.is_provider_down(e)
            raise

        # frames that the provider refused together can still be read one by one
        if is_media_request:
            self.image_provider_is_down = False
        return response


class RecipeImporter:
    """Turns one claimed import into a saved recipe."""

    def __init__(self, session: Session, claim: ClaimedImport) -> None:
        self.claim = claim
        self.logger = get_logger()
        self.repos = get_repositories(session, group_id=claim.group_id, household_id=claim.household_id)

        self.translator = get_locale_provider(claim.locale)
        set_locale_context(self.translator, get_locale_config(claim.locale))

    def find_saved_recipe(self, recipe_id: UUID4 | None) -> RecipeOut | None:
        if recipe_id is None:
            return None

        # a rollback also makes the session see what another process saved
        self.repos.session.rollback()
        return get_repositories(self.repos.session, group_id=self.claim.group_id, household_id=None).recipes.get_one(
            recipe_id, "id"
        )

    async def run(self, time_limit: float, before_save: Callable[[UUID4], bool]) -> RecipeOut | None:
        """
        Returns the new recipe, or None if `before_save` refuses the recipe's id. Raises an
        `ImportStoppedError` if there is no recipe.
        """
        if saved := self.find_saved_recipe(self.claim.created_recipe_id):
            return saved

        scraper = InboxScraper(self.repos, self.translator)
        draft: RecipeDraft | None = None
        try:
            try:
                async with asyncio.timeout(time_limit) as limit:
                    if self.claim.last_reason == RecipeImportReason.ai_unreachable:
                        # asks the provider first, so the site does not get a request for each try
                        if not await scraper.providers_answer(self.claim.url):
                            raise problems.ai_unreachable()

                    draft, extras = await scraper.find_recipe(self.claim.url)
                    draft = await finalize_scraped_recipe(draft, self.translator)
            except TimeoutError as e:
                if not limit.expired():
                    raise
                scraper.answered.clear()
                if scraper.stopped_in_ai and not await scraper.providers_answer(self.claim.url):
                    raise problems.ai_unreachable() from e
                raise problems.timed_out() from e

            return self._save(draft, extras, before_save)
        except BaseException:
            self._delete_files(draft)
            raise

    def _save(
        self, draft: RecipeDraft, extras: ScrapedExtras, before_save: Callable[[UUID4], bool]
    ) -> RecipeOut | None:
        assert draft.id
        service = RecipeService(self.repos, self._owner(), self._household(), self.translator)
        draft.tools = [ToolDraft.model_validate(tool) for tool in extras.use_tools(ScraperContext(self.repos))]

        if not before_save(draft.id):
            self._delete_files(draft)
            return None

        try:
            return service.create_one(draft)
        except Exception:
            # the recipe is saved before the entry on its timeline, so it can exist in spite of an error
            if saved := self.find_saved_recipe(draft.id):
                self.logger.exception("The recipe was imported, but an error followed")
                return saved
            raise

    def _household(self):
        household = self.repos.households.get_one(self.claim.household_id)
        if household is None:
            raise ValueError("The household of the import does not exist")
        return household

    def _owner(self) -> PrivateUser:
        """
        The user who shared the link. If they left the household, another member, because a recipe
        belongs to the household of its owner.
        """
        user_id = self.repos.session.scalar(
            sa.select(User.id)
            .where(User.household_id == self.claim.household_id, User.group_id == self.claim.group_id)
            .order_by(
                sa.case((User.id == self.claim.user_id, 0), else_=1), sa.case((User.admin, 0), else_=1), User.created_at
            )
            .limit(1)
        )
        user = self.repos.users.get_one(user_id) if user_id else None
        if user is None:
            raise ValueError("The household of the import has no users")
        return user

    @staticmethod
    def _delete_files(draft: RecipeDraft | None) -> None:
        """Removes the image of a recipe that was not saved."""
        if draft and draft.id:
            RecipeDataService(draft.id).delete_all_data()

    async def publish_created(self, recipe: RecipeOut) -> None:
        """Sends the event that an ordinary import sends."""
        group = self.repos.groups.get_one(self.claim.group_id)
        if group is None:
            return

        # notifiers and webhooks wait for other servers
        await asyncio.to_thread(
            EventBusService(translator=self.translator).dispatch,
            integration_id=DEFAULT_INTEGRATION_ID,
            group_id=recipe.group_id,
            household_id=recipe.household_id,
            event_type=EventTypes.recipe_created,
            document_data=EventRecipeData(operation=EventOperation.create, recipe_slug=recipe.slug),
            message=self.translator.t(
                "notifications.generic-created-with-url",
                name=recipe.name,
                url=urls.recipe_url(group.slug, recipe.slug, get_app_settings().BASE_URL),
            ),
        )
