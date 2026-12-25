import asyncio
import threading
import time
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import httpx2
import openai
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from PIL import Image

import mealie.services.openai.transcription as transcription_module
import mealie.services.recipe_imports.importer as importer_module
import mealie.services.recipe_imports.worker as worker_module
import mealie.services.scraper.recipe_scraper as recipe_scraper_module
from mealie.core import exceptions
from mealie.db.db_setup import session_context
from mealie.db.models.household.recipe_import import RecipeImport
from mealie.db.models.recipe.recipe import RecipeModel
from mealie.lang.providers import get_locale_provider
from mealie.pkgs import safehttp
from mealie.pkgs.safehttp.fetch import FetchResult
from mealie.repos.all_repositories import get_repositories
from mealie.repos.repository_recipe_imports import ClaimedImport, RepositoryRecipeImports
from mealie.schema.group.ai_providers import AIProviderCreate, AIProviderSettingsUpdate
from mealie.schema.household.recipe_import import RecipeImportCreate
from mealie.schema.openai.compiled_source import OpenAICompiledSource
from mealie.schema.openai.general import OpenAIText
from mealie.schema.openai.recipe import OpenAIRecipe, OpenAIRecipeIngredient, OpenAIRecipeInstruction
from mealie.schema.recipe.recipe import RecipeDraft
from mealie.services.event_bus_service.event_bus_service import EventBusService
from mealie.services.event_bus_service.event_types import EventTypes
from mealie.services.openai import OpenAIService
from mealie.services.recipe.recipe_data_service import RecipeDataService
from mealie.services.recipe.recipe_service import RecipeService
from mealie.services.recipe_imports import RecipeImportService, RecipeImportWorker, recipe_import_worker
from tests.utils import api_routes
from tests.utils.factories import random_string
from tests.utils.fixture_schemas import TestUser

VIDEO_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

t = get_locale_provider("en-US").t


def recipe_html(name: str) -> str:
    return f"""<html><head><title>{name}</title><script type="application/ld+json">
    {{"@context": "https://schema.org", "@type": "Recipe", "name": "{name}",
      "recipeIngredient": ["1 onion", "2 carrots"],
      "recipeInstructions": [{{"@type": "HowToStep", "text": "Cook everything."}}]}}
    </script></head><body></body></html>"""


TITLE_ONLY_HTML = """<html><head><title>Soup</title><meta property="og:title" content="The best soup">
    <meta property="og:description" content="Really"></head><body>Welcome</body></html>"""


# ================================================================
# Fixtures and helpers


@pytest.fixture(autouse=True)
def clean_up(unique_user: TestUser, monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    async def no_image(*_, **__) -> None:
        return None

    monkeypatch.setattr(RecipeDataService, "scrape_image", no_image)
    monkeypatch.setattr(safehttp, "validate_url", lambda *_, **__: None)
    yield

    with session_context() as session:
        session.execute(sa.delete(RecipeImport))
        session.commit()
    unique_user.repos.session.rollback()
    set_providers(unique_user, None)


@pytest.fixture()
def pages(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The web: HTML by URL, or an exception to raise. Any other URL answers with an error status."""
    web: dict[str, Any] = {}

    async def fetch(url: str, **_) -> FetchResult | None:
        page = web.get(url)
        if isinstance(page, Exception):
            raise page
        return FetchResult(page.encode(), 200, url, httpx.Headers(), "utf-8") if page else None

    monkeypatch.setattr(recipe_scraper_module, "resilient_fetch", fetch)
    return web


def set_providers(
    user: TestUser,
    provider_id: UUID | None,
    *,
    audio: bool = True,
    image: bool = False,
    audio_id: UUID | None = None,
    image_id: UUID | None = None,
    enrich: bool = False,
) -> None:
    """The default provider also reads audio and images, as far as `audio` and `image` say, or others do."""
    user.repos.group_ai_provider_settings.update(
        user.repos.group_id,
        AIProviderSettingsUpdate(
            default_provider_id=provider_id,
            audio_provider_id=audio_id or (provider_id if audio else None),
            image_provider_id=image_id or (provider_id if image else None),
            enrich_non_ai_imports=enrich,
        ),
    )


def add_provider(user: TestUser, **kwargs) -> UUID:
    provider = user.repos.group_ai_providers.create(
        AIProviderCreate(name=random_string(), model="test-model", api_key="test-key")
    )
    set_providers(user, provider.id, **kwargs)
    return provider.id


def mock_provider(monkeypatch: pytest.MonkeyPatch, answer: Callable[[httpx2.Request], httpx2.Response]) -> list[str]:
    """Answers the requests of the real OpenAI client, so its real exceptions are raised."""
    requests: list[str] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(f"{request.url.host}{request.url.path}")
        return answer(request)

    monkeypatch.setattr(
        OpenAIService,
        "get_client",
        lambda _, provider: openai.AsyncOpenAI(
            base_url=f"https://{provider.id}.example.com/v1",
            api_key="key",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        ),
    )
    return requests


def provider_is_off(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError("No route to host", request=request)


def provider_hangs(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ReadTimeout("Timed out", request=request)


def breaks_during_the_answer(request: httpx2.Request) -> httpx2.Response:
    async def body():
        yield b'{"id":'
        raise httpx2.RemoteProtocolError("peer closed connection", request=request)

    if request.url.path.endswith("/chat/completions"):
        return httpx2.Response(200, content=body())
    return httpx2.Response(404)


def answers_with(status: int) -> Callable[[httpx2.Request], httpx2.Response]:
    return lambda _: httpx2.Response(status, json={"error": {"message": "No"}})


def models_work_but(status: int) -> Callable[[httpx2.Request], httpx2.Response]:
    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json={"object": "list", "data": []})
        return httpx2.Response(status, json={"error": {"message": "No"}})

    return answer


def chat_answer(content: str) -> httpx2.Response:
    choice = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
    body = {"id": "1", "object": "chat.completion", "created": 1, "model": "test-model", "choices": [choice]}
    return httpx2.Response(200, json=body)


PROVIDER_IS_DOWN = [
    provider_is_off,
    provider_hangs,
    breaks_during_the_answer,
    answers_with(502),
    models_work_but(503),
]


@pytest.fixture()
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The videos that were downloaded. Each has speech, and a picture with two frames worth reading."""
    urls: list[str] = []

    def select_frames(_: Path, dest: Path) -> list[Path]:
        frames = [dest / "frame-01.jpg", dest / "frame-02.jpg"]
        for frame in frames:
            Image.new("RGB", (8, 8)).save(frame)
        return frames

    monkeypatch.setattr(transcription_module, "select_frames", select_frames)

    def download_video(url: str, temp_path: Path, *, with_audio: bool, with_picture: bool) -> dict:
        urls.append(url)
        audio, video = temp_path / "mealie.mp3", temp_path / "mealie.mp4"
        if with_audio:
            audio.write_bytes(b"audio")
        return {
            "audio": audio,
            "video": video if with_picture else None,
            "subtitle": None,
            "title": "A video",
            "description": "" if with_audio or with_picture else "A caption",
            "thumbnail_url": None,
            "transcription": "",
        }

    monkeypatch.setattr(transcription_module, "download_video", download_video)
    return urls


def mock_ai_answers(monkeypatch: pytest.MonkeyPatch, recipe: OpenAIRecipe, contains_recipe: bool = True) -> None:
    mock_provider(monkeypatch, answers_with(404))

    async def transcribe_audio(*_) -> str:
        return "Chop an onion"

    async def get_response(self, prompt, message, *, response_schema, **_):
        if response_schema is OpenAICompiledSource:
            return OpenAICompiledSource(contains_recipe=contains_recipe, content="text")
        if response_schema is OpenAIText:
            return OpenAIText(text="On screen")
        return recipe if response_schema is OpenAIRecipe else None

    monkeypatch.setattr(OpenAIService, "transcribe_audio", transcribe_audio)
    monkeypatch.setattr(OpenAIService, "get_response", get_response)


def ai_recipe() -> OpenAIRecipe:
    return OpenAIRecipe(
        name=random_string(),
        description="",
        ingredients=[OpenAIRecipeIngredient(text="1 onion")],
        instructions=[OpenAIRecipeInstruction(text="Chop it")],
    )


def empty_ai_recipe() -> OpenAIRecipe:
    return OpenAIRecipe(name="A cat", description="It sleeps", ingredients=[], instructions=[])


def new_url() -> str:
    return f"https://example.com/{random_string()}"


def share(api_client: TestClient, user: TestUser, url: str, note: str | None = None, status: int = 202) -> dict:
    response = api_client.post(
        api_routes.households_recipe_imports, json={"url": url, "note": note}, headers=user.token
    )
    assert response.status_code == status, response.text
    return response.json()


def read(api_client: TestClient, user: TestUser, item_id: str) -> dict:
    response = api_client.get(api_routes.households_recipe_imports_item_id(item_id), headers=user.token)
    assert response.status_code == 200
    return response.json()


def with_repo[T](action: Callable[[RepositoryRecipeImports], T]) -> T:
    with session_context() as session:
        return action(get_repositories(session, group_id=None, household_id=None).recipe_imports)


def claim(max_running: int = 100) -> ClaimedImport | None:
    return with_repo(lambda repo: repo.claim_next(max_running))


def set_columns(item_id: str, **values: Any) -> None:
    with session_context() as session:
        session.execute(sa.update(RecipeImport).where(RecipeImport.id == UUID(item_id)).values(**values))
        session.commit()


def run_due(worker: RecipeImportWorker | None = None) -> bool:
    """Runs the next due import to its end. Returns False if there is none."""
    claimed = claim()
    if claimed:
        asyncio.run((worker or RecipeImportWorker()).work(claimed))
    return bool(claimed)


def run_again(item_id: str) -> None:
    """Runs an import that waits for its next try."""
    set_columns(item_id, next_attempt_at=datetime.now(UTC))
    assert run_due()


def recipe_named(name: str) -> int:
    with session_context() as session:
        return session.scalar(sa.select(sa.func.count(RecipeModel.id)).where(RecipeModel.name.startswith(name)))


def eventually(condition: Callable[[], Any], timeout: float = 15) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "Timed out"
        time.sleep(0.02)


# ================================================================
# Routes


def test_share_a_link(api_client: TestClient, unique_user: TestUser):
    url = new_url()
    created = share(api_client, unique_user, f" {url} ", note="For Sunday")

    assert created == {
        "id": created["id"],
        "url": url,
        "note": "For Sunday",
        "status": "waiting",
        "reason": None,
        "message": None,
        "attempts": 0,
        "recipeId": None,
        "recipeSlug": None,
        "recipeName": None,
        "createdAt": created["createdAt"],
        "updatedAt": created["updatedAt"],
    }
    assert created["createdAt"] and created["updatedAt"]
    assert read(api_client, unique_user, created["id"]) == created


@pytest.mark.parametrize(
    "url",
    ["", "soup", "example.com/soup", "ftp://example.com/soup", "file:///etc/passwd", "javascript:alert(1)", "https://"]
    + ["http:///soup", "https://example.com:port/", "https://[::1/", "https://example.com/a\nb"],
)
def test_reject_a_url_that_is_not_http(api_client: TestClient, unique_user: TestUser, url: str):
    share(api_client, unique_user, url, status=422)


def test_routes_need_a_user(api_client: TestClient):
    assert api_client.get(api_routes.households_recipe_imports).status_code == 401
    assert api_client.post(api_routes.households_recipe_imports, json={"url": new_url()}).status_code == 401


def test_list_is_paginated_and_newest_first(api_client: TestClient, unique_user: TestUser):
    ids = [share(api_client, unique_user, new_url())["id"] for _ in range(3)]

    def page(number: int) -> dict:
        response = api_client.get(
            api_routes.households_recipe_imports, params={"page": number, "perPage": 2}, headers=unique_user.token
        )
        assert response.status_code == 200
        return response.json()

    first, second = page(1), page(2)
    assert [item["id"] for item in first["items"] + second["items"]] == ids[::-1]
    assert (first["total"], first["total_pages"], first["per_page"]) == (3, 2, 2)
    assert first["next"] and not second["next"]


def test_unknown_import_is_a_404(api_client: TestClient, unique_user: TestUser):
    path = api_routes.households_recipe_imports_item_id(uuid4())
    assert api_client.get(path, headers=unique_user.token).status_code == 404
    assert api_client.delete(path, headers=unique_user.token).status_code == 404
    assert api_client.post(f"{path}/retry", headers=unique_user.token).status_code == 404


def test_retry_only_a_failed_import(api_client: TestClient, unique_user: TestUser, pages: dict):
    url = new_url()
    pages[url] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, url)["id"]
    retry = api_routes.households_recipe_imports_item_id_retry(item_id)

    assert api_client.post(retry, headers=unique_user.token).status_code == 409
    run_due()
    assert read(api_client, unique_user, item_id)["status"] == "failed"

    pages[url] = recipe_html(random_string())
    response = api_client.post(retry, headers=unique_user.token)
    assert response.status_code == 200
    item = response.json()
    assert (item["status"], item["reason"], item["message"], item["attempts"]) == ("waiting", None, None, 0)

    run_due()
    assert read(api_client, unique_user, item_id)["status"] == "done"
    assert api_client.post(retry, headers=unique_user.token).status_code == 409


def test_delete_keeps_the_recipe(api_client: TestClient, unique_user: TestUser, pages: dict):
    url = new_url()
    pages[url] = recipe_html(random_string())
    item_id = share(api_client, unique_user, url)["id"]
    run_due()
    slug = read(api_client, unique_user, item_id)["recipeSlug"]

    path = api_routes.households_recipe_imports_item_id(item_id)
    assert api_client.delete(path, headers=unique_user.token).status_code == 200
    assert api_client.get(path, headers=unique_user.token).status_code == 404
    assert api_client.get(api_routes.recipes_slug(slug), headers=unique_user.token).status_code == 200


@pytest.mark.parametrize("other_fixture", ["h2_user", "g2_user"])
def test_other_households_have_their_own_imports(
    api_client: TestClient, unique_user: TestUser, other_fixture: str, request: pytest.FixtureRequest
):
    other: TestUser = request.getfixturevalue(other_fixture)
    url = new_url()
    item_id = share(api_client, unique_user, url)["id"]
    set_columns(item_id, status="failed")

    path = api_routes.households_recipe_imports_item_id(item_id)
    assert api_client.get(path, headers=other.token).status_code == 404
    assert api_client.post(f"{path}/retry", headers=other.token).status_code == 404
    assert api_client.delete(path, headers=other.token).status_code == 404
    assert api_client.get(api_routes.households_recipe_imports, headers=other.token).json()["items"] == []

    assert share(api_client, other, url)["id"] != item_id
    assert read(api_client, unique_user, item_id)["status"] == "failed"


# ================================================================
# Duplicates


def test_same_link_returns_the_first_import(api_client: TestClient, unique_user: TestUser, pages: dict):
    url = new_url()
    pages[url] = recipe_html(random_string())
    item_id = share(api_client, unique_user, url)["id"]
    shared_again = f"{url}?utm_source=app#top"

    assert share(api_client, unique_user, shared_again, status=200)["id"] == item_id

    set_columns(item_id, status="working", locked_at=datetime.now(UTC))
    assert share(api_client, unique_user, shared_again, status=200)["status"] == "working"

    set_columns(item_id, status="waiting")
    run_due()
    done = share(api_client, unique_user, shared_again, status=200)
    assert (done["id"], done["status"], done["url"]) == (item_id, "done", url)


def test_link_starts_over_after_its_recipe_is_deleted(api_client: TestClient, unique_user: TestUser, pages: dict):
    url = new_url()
    pages[url] = recipe_html(random_string())
    item_id = share(api_client, unique_user, url)["id"]
    run_due()
    slug = read(api_client, unique_user, item_id)["recipeSlug"]
    assert api_client.delete(api_routes.recipes_slug(slug), headers=unique_user.token).status_code == 200

    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["recipeId"], item["recipeSlug"], item["recipeName"]) == ("done", None, None, None)

    assert share(api_client, unique_user, url)["status"] == "waiting"
    run_due()
    item = read(api_client, unique_user, item_id)
    assert item["status"] == "done"
    assert item["recipeId"]


def test_failed_link_starts_over_as_the_newest(api_client: TestClient, unique_user: TestUser, pages: dict):
    url = new_url()
    pages[url] = TITLE_ONLY_HTML
    share(api_client, unique_user, url)
    run_due()
    share(api_client, unique_user, new_url())

    again = share(api_client, unique_user, url, note="Now with a note")
    assert (again["status"], again["reason"], again["attempts"]) == ("waiting", None, 0)
    assert again["note"] == "Now with a note"

    items = api_client.get(api_routes.households_recipe_imports, headers=unique_user.token).json()["items"]
    assert len(items) == 2
    assert items[0]["id"] == again["id"]


@pytest.mark.parametrize("failed_before", [False, True])
def test_requests_at_the_same_moment_store_one_import(
    api_client: TestClient, unique_user: TestUser, failed_before: bool
):
    url = new_url()
    if failed_before:
        set_columns(share(api_client, unique_user, url)["id"], status="failed")

    user = unique_user.repos.users.get_one(unique_user.user_id)
    count = 8
    barrier = threading.Barrier(count)

    def submit(number: int):
        with session_context() as session:
            repos = get_repositories(session, group_id=unique_user.group_id, household_id=unique_user.household_id)
            service = RecipeImportService(repos)
            barrier.wait()
            item, started = service.submit(RecipeImportCreate(url=f"{url}#{number}"), user, None)
            return item.id, started

    with ThreadPoolExecutor(count) as pool:
        results = list(pool.map(submit, range(count)))

    assert len({item_id for item_id, _ in results}) == 1
    assert sorted(started for _, started in results) == [False] * (count - 1) + [True]


# ================================================================
# Ordinary pages


def test_import_a_recipe(api_client: TestClient, unique_user: TestUser, pages: dict, monkeypatch: pytest.MonkeyPatch):
    events: list[dict] = []
    monkeypatch.setattr(EventBusService, "dispatch", lambda self, **kwargs: events.append(kwargs))
    url, name = new_url(), random_string()
    pages[url] = recipe_html(name)
    item_id = share(api_client, unique_user, url)["id"]
    run_due()

    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"], item["message"], item["attempts"]) == ("done", None, None, 1)
    assert item["recipeName"] == name

    recipe = api_client.get(api_routes.recipes_slug(item["recipeSlug"]), headers=unique_user.token).json()
    assert recipe["id"] == item["recipeId"]
    assert recipe["orgURL"] == url
    assert recipe["userId"] == str(unique_user.user_id)
    assert recipe["householdId"] == str(unique_user.household_id)
    assert len(recipe["recipeIngredient"]) == 2

    assert len(events) == 1
    assert events[0]["event_type"] is EventTypes.recipe_created
    assert events[0]["document_data"].recipe_slug == item["recipeSlug"]
    assert str(events[0]["household_id"]) == str(unique_user.household_id)
    assert name in events[0]["message"]


def test_failing_event_does_not_fail_the_import(
    api_client: TestClient, unique_user: TestUser, pages: dict, monkeypatch: pytest.MonkeyPatch
):
    def fail(*_, **__):
        raise RuntimeError("notifier is broken")

    monkeypatch.setattr(EventBusService, "dispatch", fail)
    url = new_url()
    pages[url] = recipe_html(random_string())
    item_id = share(api_client, unique_user, url)["id"]
    run_due()
    assert read(api_client, unique_user, item_id)["status"] == "done"


@pytest.mark.parametrize("answer", [provider_is_off, provider_hangs, answers_with(500)])
def test_ordinary_page_does_not_need_ai(
    api_client: TestClient, unique_user: TestUser, pages: dict, monkeypatch: pytest.MonkeyPatch, answer: Callable
):
    add_provider(unique_user, enrich=True)
    mock_provider(monkeypatch, answer)
    url = new_url()
    pages[url] = recipe_html(random_string())
    item_id = share(api_client, unique_user, url)["id"]
    run_due()
    assert read(api_client, unique_user, item_id)["status"] == "done"


def test_slow_enrichment_is_given_up(
    api_client: TestClient, unique_user: TestUser, pages: dict, monkeypatch: pytest.MonkeyPatch
):
    async def hang(*_, **__):
        await asyncio.sleep(60)

    add_provider(unique_user, enrich=True)
    mock_provider(monkeypatch, answers_with(404))
    monkeypatch.setattr(OpenAIService, "get_response", hang)
    monkeypatch.setattr(importer_module, "ENRICHMENT_TIME_LIMIT", 0.05)
    url = new_url()
    pages[url] = recipe_html(random_string())
    item_id = share(api_client, unique_user, url)["id"]
    run_due()
    assert read(api_client, unique_user, item_id)["status"] == "done"


def test_page_with_only_a_title_is_no_recipe(api_client: TestClient, unique_user: TestUser, pages: dict):
    url = new_url()
    pages[url] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, url)["id"]
    run_due()

    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"], item["attempts"]) == ("failed", "no_recipe", 1)
    assert item["message"] == t("recipe.import-errors.no-recipe-found")
    assert recipe_named("The best soup") == 0
    assert not run_due()


@pytest.mark.parametrize(
    ("ingredients", "steps", "expected"),
    [
        (["1 onion"], [], True),
        ([], ["Chop"], True),
        (["1 onion"], ["No Instructions Found"], True),
        ([], [], False),
        ([" "], [""], False),
        (["Could not detect ingredients"], ["Could not detect instructions"], False),
    ],
)
def test_holds_recipe(ingredients: list[str], steps: list[str], expected: bool):
    draft = RecipeDraft(
        name="Soup",
        slug="soup",
        recipe_ingredient=[{"note": text} for text in ingredients],
        recipe_instructions=[{"text": text} for text in steps],
    )
    assert importer_module.holds_recipe(draft) is expected


@pytest.mark.parametrize("answer", [None, httpx.ConnectError("refused"), safehttp.ForceTimeoutException()])
def test_unreachable_site_fails_after_a_few_tries(
    api_client: TestClient, unique_user: TestUser, pages: dict, answer: Exception | None
):
    url = new_url()
    pages[url] = answer
    item_id = share(api_client, unique_user, url)["id"]

    assert run_due()
    for attempt in range(1, worker_module.MAX_ATTEMPTS):
        item = read(api_client, unique_user, item_id)
        assert (item["status"], item["reason"], item["message"], item["attempts"]) == ("waiting", None, None, attempt)
        assert not run_due()
        run_again(item_id)

    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"]) == ("failed", "site_unreachable")
    assert item["message"] == t("recipe.import-inbox.site-unreachable")
    assert item["attempts"] == worker_module.MAX_ATTEMPTS


@pytest.mark.parametrize("url", ["http://127.0.0.1:1/recipe", "http://169.254.169.254/latest", "http://[::1]/recipe"])
def test_private_address_is_never_fetched(api_client: TestClient, unique_user: TestUser, url: str):
    """Uses the real fetch, which refuses the address before it connects."""
    item_id = share(api_client, unique_user, url)["id"]
    set_columns(item_id, attempts=worker_module.MAX_ATTEMPTS - 1)
    run_due()
    assert read(api_client, unique_user, item_id)["reason"] == "site_unreachable"


# ================================================================
# AI


def assert_waits_for_a_provider(api_client: TestClient, user: TestUser, item_id: str, message_key: str) -> None:
    item = read(api_client, user, item_id)
    assert (item["status"], item["reason"], item["attempts"]) == ("waiting", "ai_not_configured", 0)
    assert item["message"] == t(message_key)

    # only a new provider makes it due, however long it waits
    set_columns(item_id, next_attempt_at=datetime.now(UTC) - timedelta(days=1))
    assert not run_due()


@pytest.mark.parametrize("new_providers", [{"audio": False}, {}, {"image": True}])
def test_video_waits_until_there_is_a_default_provider(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    new_providers: dict,
):
    recipe = ai_recipe()
    mock_ai_answers(monkeypatch, recipe)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()
    assert_waits_for_a_provider(api_client, unique_user, item_id, "recipe.import-inbox.ai-not-configured")

    # nothing can be read without a default provider
    provider_id = add_provider(unique_user)
    set_providers(unique_user, None, audio_id=provider_id, image_id=provider_id)
    assert not run_due()
    assert downloads == []

    set_providers(
        unique_user,
        provider_id,
        audio=new_providers.get("audio", True),
        image=new_providers.get("image", False),
    )
    assert run_due()
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"], item["message"]) == ("done", None, None)
    assert item["recipeName"] == recipe.name
    assert downloads == [VIDEO_URL]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({"audio": False, "image": False}, {"audio": True, "image": False}),
        ({"audio": False, "image": False}, {"audio": False, "image": True}),
        ({"audio": True, "image": False}, {"audio": True, "image": True}),
        ({"audio": False, "image": True}, {"audio": True, "image": True}),
    ],
)
def test_partly_read_video_waits_for_a_missing_provider(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    before: dict[str, bool],
    after: dict[str, bool],
):
    provider_id = add_provider(unique_user, **before)
    mock_ai_answers(monkeypatch, empty_ai_recipe(), contains_recipe=False)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()
    assert_waits_for_a_provider(api_client, unique_user, item_id, "recipe.import-inbox.video-partly-read")
    assert recipe_named("A cat") == 0

    # a provider that is replaced or removed is not one that was missing
    other_id = add_provider(unique_user, **before)
    assert not run_due()
    set_providers(unique_user, other_id, audio=False, image=False)
    assert not run_due()
    assert downloads == [VIDEO_URL]

    recipe = ai_recipe()
    mock_ai_answers(monkeypatch, recipe)
    set_providers(unique_user, provider_id, **after)
    assert run_due()
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["recipeName"]) == ("done", recipe.name)
    assert downloads == [VIDEO_URL] * 2


def test_partly_read_video_waits_again_for_the_last_provider(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    provider_id = add_provider(unique_user, audio=False)
    mock_ai_answers(monkeypatch, empty_ai_recipe(), contains_recipe=False)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()

    set_providers(unique_user, provider_id, audio=True)
    run_again(item_id)
    assert_waits_for_a_provider(api_client, unique_user, item_id, "recipe.import-inbox.video-partly-read")
    assert len(downloads) == 2

    set_providers(unique_user, provider_id, audio=True, image=True)
    assert run_due()
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"], item["attempts"]) == ("failed", "no_recipe", 1)
    assert len(downloads) == 3


def test_provider_added_during_a_try_counts_as_new(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    provider_id = add_provider(unique_user, audio=False)
    mock_ai_answers(monkeypatch, empty_ai_recipe(), contains_recipe=False)
    finish_waiting = RepositoryRecipeImports.wait_for_ai

    def add_audio_first(*args, **kwargs):
        set_providers(unique_user, provider_id, audio=True)
        return finish_waiting(*args, **kwargs)

    monkeypatch.setattr(RepositoryRecipeImports, "wait_for_ai", add_audio_first)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()
    run_again(item_id)
    assert len(downloads) == 2


def test_video_is_read_once_when_the_page_is_fetched_twice(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    async def solve(url: str) -> FetchResult:
        return FetchResult(b"<html>Another page</html>", 200, url, httpx.Headers(), "utf-8")

    monkeypatch.setattr(recipe_scraper_module, "fetch_via_flaresolverr", solve)
    add_provider(unique_user, image=True)
    mock_ai_answers(monkeypatch, empty_ai_recipe(), contains_recipe=False)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()
    assert read(api_client, unique_user, item_id)["reason"] == "no_recipe"
    assert downloads == [VIDEO_URL]


@pytest.mark.parametrize("down", ["audio", "image"])
def test_video_waits_for_each_provider_it_needs(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    down: str,
):
    default_id, down_id = add_provider(unique_user), add_provider(unique_user)
    set_providers(unique_user, default_id, **{f"{down}_id": down_id})

    def answer(request: httpx2.Request) -> httpx2.Response:
        return provider_is_off(request) if request.url.host.startswith(str(down_id)) else httpx2.Response(404)

    mock_provider(monkeypatch, answer)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"], item["attempts"]) == ("waiting", "ai_unreachable", 0)
    assert downloads == []


@pytest.mark.parametrize("down_status", [502, 503])
def test_video_waits_when_the_image_provider_goes_down_while_it_works(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    down_status: int,
):
    """The video's transcript alone would give a recipe, but one without what is on screen."""
    default_id, image_id = add_provider(unique_user), add_provider(unique_user)
    set_providers(unique_user, default_id, image_id=image_id)
    answer_down = models_work_but(down_status)

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.host.startswith(str(image_id)):
            return answer_down(request)
        if request.url.path.endswith("/audio/transcriptions"):
            return httpx2.Response(200, json={"text": "Chop an onion"})
        return chat_answer(ai_recipe().model_dump_json())

    mock_provider(monkeypatch, answer)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"], item["attempts"]) == ("waiting", "ai_unreachable", 0)


def test_frames_that_are_refused_together_are_read_one_by_one(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    """Even with a status that would otherwise mean that the provider is down."""
    recipe = ai_recipe()
    add_provider(unique_user, audio=False, image=True)

    def answer(request: httpx2.Request) -> httpx2.Response:
        images = request.content.count(b'"image_url":{')
        if not request.url.path.endswith("/chat/completions"):
            return httpx2.Response(404)
        if images > 1:
            return httpx2.Response(502, json={"error": {"message": "No"}})
        return chat_answer('{"text": "1 onion"}' if images else recipe.model_dump_json())

    mock_provider(monkeypatch, answer)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["recipeName"]) == ("done", recipe.name)


@pytest.mark.parametrize("waited_before", [False, True])
def test_each_provider_is_probed_once(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    waited_before: bool,
):
    shared_id, image_id = add_provider(unique_user), add_provider(unique_user)
    set_providers(unique_user, shared_id, image_id=image_id)
    mock_ai_answers(monkeypatch, empty_ai_recipe(), contains_recipe=False)
    requests = mock_provider(monkeypatch, answers_with(404))
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    if waited_before:
        set_columns(item_id, reason="ai_unreachable")
    run_due()

    assert read(api_client, unique_user, item_id)["reason"] == "no_recipe"
    assert sorted(requests) == sorted(f"{provider_id}.example.com/v1/models" for provider_id in (shared_id, image_id))


def test_recipe_on_a_page_that_looks_like_a_video_needs_no_provider(
    api_client: TestClient, unique_user: TestUser, pages: dict
):
    pages[VIDEO_URL] = recipe_html(random_string())
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()
    assert read(api_client, unique_user, item_id)["status"] == "done"


@pytest.mark.parametrize("answer", PROVIDER_IS_DOWN)
def test_provider_that_does_not_answer_uses_no_attempt(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    answer: Callable,
):
    add_provider(unique_user)
    mock_provider(monkeypatch, answer)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]

    run_due()
    for _ in range(worker_module.MAX_ATTEMPTS + 1):
        item = read(api_client, unique_user, item_id)
        assert (item["status"], item["reason"], item["attempts"]) == ("waiting", "ai_unreachable", 0)
        assert item["message"] == t("recipe.import-inbox.ai-unreachable")
        assert not run_due()
        run_again(item_id)

    recipe = ai_recipe()
    mock_ai_answers(monkeypatch, recipe)
    run_again(item_id)
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["recipeName"]) == ("done", recipe.name)


def test_site_gets_no_requests_while_the_provider_is_off(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    add_provider(unique_user)
    mock_provider(monkeypatch, provider_is_off)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()

    pages[VIDEO_URL] = AssertionError("must not be fetched")
    run_again(item_id)
    assert read(api_client, unique_user, item_id)["reason"] == "ai_unreachable"
    assert downloads == []


@pytest.mark.parametrize(
    ("status", "message_key"),
    [
        (401, "recipe.import-errors.ai-request-failed"),
        (500, "recipe.import-errors.ai-request-failed"),
        (429, "exceptions.rate-limit-error"),
    ],
)
def test_provider_that_answers_with_an_error_fails_the_import(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    message_key: str,
):
    add_provider(unique_user)
    mock_provider(monkeypatch, answers_with(status))
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]

    run_due()
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"], item["attempts"]) == ("waiting", None, 1)

    for _ in range(worker_module.MAX_ATTEMPTS - 1):
        run_again(item_id)
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"], item["message"]) == ("failed", "error", t(message_key))


@pytest.mark.parametrize(
    ("answer", "status", "reason"),
    [(provider_is_off, "waiting", "ai_unreachable"), (answers_with(401), "failed", "error")],
)
def test_page_that_only_ai_can_read(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    monkeypatch: pytest.MonkeyPatch,
    answer: Callable,
    status: str,
    reason: str,
):
    add_provider(unique_user)
    mock_provider(monkeypatch, answer)
    url = new_url()
    pages[url] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, url)["id"]
    set_columns(item_id, attempts=worker_module.MAX_ATTEMPTS - 1)
    run_due()
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"]) == (status, reason)


def test_ai_that_finds_no_recipe(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    add_provider(unique_user, image=True)
    mock_ai_answers(monkeypatch, empty_ai_recipe(), contains_recipe=False)
    for url in (new_url(), VIDEO_URL):
        pages[url] = TITLE_ONLY_HTML
        item_id = share(api_client, unique_user, url)["id"]
        run_due()
        item = read(api_client, unique_user, item_id)
        assert (item["status"], item["reason"]) == ("failed", "no_recipe")
    assert recipe_named("A cat") == 0


def test_video_that_cannot_be_downloaded(
    api_client: TestClient, unique_user: TestUser, pages: dict, monkeypatch: pytest.MonkeyPatch
):
    def fail(*_, **__):
        raise exceptions.VideoDownloadError("private video")

    add_provider(unique_user)
    mock_ai_answers(monkeypatch, ai_recipe(), contains_recipe=False)
    monkeypatch.setattr(transcription_module, "download_video", fail)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    set_columns(item_id, attempts=worker_module.MAX_ATTEMPTS - 1)
    run_due()
    item = read(api_client, unique_user, item_id)
    assert (item["reason"], item["message"]) == ("error", t("recipe.import-errors.video-download-failed"))


def test_video_site_that_refuses_the_page(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    run_due()
    assert read(api_client, unique_user, item_id)["reason"] == "ai_not_configured"

    add_provider(unique_user)
    mock_ai_answers(monkeypatch, ai_recipe())
    run_again(item_id)
    assert read(api_client, unique_user, item_id)["status"] == "done"
    assert downloads == [VIDEO_URL]


@pytest.mark.parametrize("page_is_blocked", [True, False])
def test_video_on_a_private_address_is_not_downloaded(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    page_is_blocked: bool,
):
    def block(*_, **__):
        raise safehttp.InvalidDomainError("private")

    add_provider(unique_user)
    mock_ai_answers(monkeypatch, ai_recipe())
    monkeypatch.setattr(safehttp, "validate_url", block)
    pages[VIDEO_URL] = safehttp.InvalidDomainError("private") if page_is_blocked else TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    set_columns(item_id, attempts=worker_module.MAX_ATTEMPTS - 1)
    run_due()
    assert read(api_client, unique_user, item_id)["reason"] == "site_unreachable"
    assert downloads == []


# ================================================================
# Limits and failures


@pytest.mark.parametrize("provider_answers", [True, False])
def test_time_limit(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    downloads: list[str],
    monkeypatch: pytest.MonkeyPatch,
    provider_answers: bool,
):
    is_up = True

    def answer(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(404) if is_up else provider_is_off(request)

    async def hang(*_, **__):
        nonlocal is_up
        is_up = provider_answers
        await asyncio.sleep(60)

    add_provider(unique_user)
    mock_provider(monkeypatch, answer)
    monkeypatch.setattr(OpenAIService, "transcribe_audio", hang)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    set_columns(item_id, attempts=worker_module.MAX_ATTEMPTS - 1)
    transcription_module.is_video_url(VIDEO_URL)  # loads yt-dlp before the clock starts
    run_due(RecipeImportWorker(time_limit=1.5))

    item = read(api_client, unique_user, item_id)
    if provider_answers:
        assert (item["reason"], item["message"]) == ("error", t("recipe.import-inbox.timed-out"))
    else:
        assert (item["status"], item["reason"]) == ("waiting", "ai_unreachable")


def test_error_while_saving(
    api_client: TestClient, unique_user: TestUser, pages: dict, monkeypatch: pytest.MonkeyPatch
):
    ids: list[UUID] = []

    def fail(self, draft: RecipeDraft):
        ids.append(draft.id)
        raise RuntimeError("disk full")

    monkeypatch.setattr(RecipeService, "create_one", fail)
    url = new_url()
    pages[url] = recipe_html(random_string())
    item_id = share(api_client, unique_user, url)["id"]
    set_columns(item_id, attempts=worker_module.MAX_ATTEMPTS - 1)
    run_due()

    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"]) == ("failed", "error")
    assert item["message"] == t("recipe.import-errors.unknown-error")
    assert "disk full" not in item["message"]
    assert not importer_module.RecipeOut.directory_from_id(ids[0]).joinpath("images").exists()


def test_crash_after_saving_does_not_import_twice(
    api_client: TestClient, unique_user: TestUser, pages: dict, monkeypatch: pytest.MonkeyPatch
):
    def crash(*_):
        raise RuntimeError("the process is gone")

    url, name = new_url(), random_string()
    pages[url] = recipe_html(name)
    item_id = share(api_client, unique_user, url)["id"]
    with monkeypatch.context() as patch:
        patch.setattr(RepositoryRecipeImports, "finish", crash)
        run_due()
    assert read(api_client, unique_user, item_id)["status"] == "working"

    set_columns(item_id, locked_at=datetime.now(UTC) - timedelta(hours=1))
    assert with_repo(lambda repo: repo.release_abandoned(timedelta(minutes=1), timedelta(minutes=5))) == 1
    run_due()
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["recipeName"]) == ("done", name)
    assert recipe_named(name) == 1


def test_import_deleted_while_it_runs(
    api_client: TestClient, unique_user: TestUser, pages: dict, monkeypatch: pytest.MonkeyPatch
):
    url, name = new_url(), random_string()
    pages[url] = recipe_html(name)
    item_id = share(api_client, unique_user, url)["id"]
    finalize = importer_module.finalize_scraped_recipe

    async def delete_first(*args):
        path = api_routes.households_recipe_imports_item_id(item_id)
        assert api_client.delete(path, headers=unique_user.token).status_code == 200
        return await finalize(*args)

    monkeypatch.setattr(importer_module, "finalize_scraped_recipe", delete_first)
    run_due()
    assert recipe_named(name) == 0


def test_import_of_a_deleted_user_goes_to_the_household(
    api_client: TestClient, unique_user: TestUser, admin_token: dict, pages: dict, unprivileged_user: TestUser
):
    url = new_url()
    pages[url] = recipe_html(random_string())
    item_id = share(api_client, unprivileged_user, url)["id"]
    response = api_client.delete(api_routes.admin_users_item_id(unprivileged_user.user_id), headers=admin_token)
    assert response.status_code == 200
    run_due()

    item = read(api_client, unique_user, item_id)
    recipe = api_client.get(api_routes.recipes_slug(item["recipeSlug"]), headers=unique_user.token).json()
    assert recipe["householdId"] == str(unique_user.household_id)


def test_imports_go_with_their_household(unique_user: TestUser, unfiltered_database):
    household = unique_user.repos.households.create({"name": random_string(), "group_id": unique_user.group_id})
    with session_context() as session:
        repos = get_repositories(session, group_id=unique_user.group_id, household_id=household.id)
        item = repos.recipe_imports.create(
            {"url": new_url(), "url_hash": "x", "group_id": unique_user.group_id, "household_id": household.id}
        )
    unfiltered_database.households.delete(household.id)
    unfiltered_database.session.rollback()
    assert unfiltered_database.recipe_imports.get_one(item.id) is None


# ================================================================
# Claims


def in_threads[T](count: int, action: Callable[[], T]) -> list[T]:
    barrier = threading.Barrier(count)

    def run(_: int) -> T:
        barrier.wait()
        return action()

    with ThreadPoolExecutor(count) as pool:
        return list(pool.map(run, range(count)))


def test_each_import_is_claimed_once(api_client: TestClient, unique_user: TestUser):
    ids = {share(api_client, unique_user, new_url())["id"] for _ in range(6)}

    def claim_all() -> list[str]:
        claimed = []
        while True:
            if item := claim():
                claimed.append(str(item.id))
            elif not with_repo(lambda repo: repo.session.scalar(sa.select(sa.exists().where(repo._is_due())))):
                return claimed

    claimed = [item_id for thread in in_threads(6, claim_all) for item_id in thread]
    assert len(claimed) == 6
    assert set(claimed) == ids


def test_limit_holds_for_all_workers_together(api_client: TestClient, unique_user: TestUser):
    for _ in range(6):
        share(api_client, unique_user, new_url())

    claims = [item for item in in_threads(6, lambda: claim(max_running=2)) if item]
    while item := claim(max_running=2):
        claims.append(item)
    assert len(claims) == 2

    assert with_repo(lambda repo: repo.put_back(claims[0]))
    assert claim(max_running=2)
    assert not claim(max_running=2)


def test_restart_puts_abandoned_imports_back_once(api_client: TestClient, unique_user: TestUser):
    item_id = share(api_client, unique_user, new_url())["id"]
    lost = claim()
    assert lost

    def release() -> int:
        return with_repo(lambda repo: repo.release_abandoned(timedelta(minutes=1), timedelta(minutes=5)))

    # another process that is alive keeps its import
    assert release() == 0
    assert read(api_client, unique_user, item_id)["status"] == "working"

    set_columns(item_id, locked_at=datetime.now(UTC) - timedelta(minutes=2))
    assert sum(in_threads(4, release)) == 1
    item = read(api_client, unique_user, item_id)
    assert (item["status"], item["reason"], item["attempts"]) == ("waiting", None, 0)

    claims = [item for item in in_threads(4, claim) if item]
    assert len(claims) == 1

    # the first worker was only slow, and must not touch what now belongs to another one
    assert not with_repo(lambda repo: repo.renew(lost))
    assert not with_repo(lambda repo: repo.finish(lost, uuid4()))
    assert not with_repo(lambda repo: repo.put_back(lost))
    assert with_repo(lambda repo: repo.renew(claims[0]))

    # an import that loses its worker again might be the cause, so it does not start at once
    set_columns(item_id, locked_at=datetime.now(UTC) - timedelta(minutes=2))
    assert release() == 1
    assert claim() is None


def test_delays_grow_and_stop_growing():
    delays = [worker_module.unreachable_delay(waits).total_seconds() for waits in range(1000)]
    assert delays[:3] == [30, 60, 120]
    assert delays == sorted(delays)
    assert max(delays) == 600


# ================================================================
# The running worker


@pytest.fixture()
def worker(monkeypatch: pytest.MonkeyPatch) -> Generator[RecipeImportWorker]:
    # the real intervals, so a test only passes in time if the worker is woken
    monkeypatch.setattr(recipe_import_worker, "poll_interval", 60)
    recipe_import_worker.start()
    eventually(lambda: recipe_import_worker._loop)
    yield recipe_import_worker
    recipe_import_worker.stop()


def test_failure_does_not_affect_other_imports(
    api_client: TestClient, unique_user: TestUser, pages: dict, worker: RecipeImportWorker
):
    good, bad, empty = new_url(), new_url(), new_url()
    pages.update({good: recipe_html(random_string()), bad: RuntimeError("boom"), empty: TITLE_ONLY_HTML})
    ids = [share(api_client, unique_user, url)["id"] for url in (bad, empty, good)]

    def outcomes() -> list[tuple[str, int]]:
        items = [read(api_client, unique_user, item_id) for item_id in ids]
        return [(item["status"], item["attempts"]) for item in items]

    eventually(lambda: outcomes() == [("waiting", 1), ("failed", 1), ("done", 1)])


def test_stop_puts_running_imports_back(
    api_client: TestClient,
    unique_user: TestUser,
    pages: dict,
    monkeypatch: pytest.MonkeyPatch,
    worker: RecipeImportWorker,
):
    started, release = threading.Event(), threading.Event()

    def slow_download(*_, **__):
        started.set()
        release.wait(30)
        raise exceptions.VideoDownloadError("too late")

    add_provider(unique_user)
    mock_provider(monkeypatch, answers_with(404))
    monkeypatch.setattr(transcription_module, "download_video", slow_download)
    pages[VIDEO_URL] = TITLE_ONLY_HTML
    item_id = share(api_client, unique_user, VIDEO_URL)["id"]
    try:
        assert started.wait(20)
        assert read(api_client, unique_user, item_id)["status"] == "working"

        before = time.monotonic()
        worker.stop()
        assert time.monotonic() - before < 5
        assert not worker._thread.is_alive()
        item = read(api_client, unique_user, item_id)
        assert (item["status"], item["reason"], item["attempts"]) == ("waiting", None, 0)
    finally:
        release.set()

    # the import runs again after a restart
    pages[VIDEO_URL] = recipe_html(random_string())
    worker.start()
    eventually(lambda: read(api_client, unique_user, item_id)["status"] == "done")


def test_running_import_renews_its_claim_and_stops_when_deleted(
    api_client: TestClient, unique_user: TestUser, monkeypatch: pytest.MonkeyPatch
):
    cancelled = False

    async def hang(*_, **__):
        nonlocal cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise

    monkeypatch.setattr(recipe_scraper_module, "resilient_fetch", hang)
    item_id = share(api_client, unique_user, new_url())["id"]
    old = datetime.now(UTC) - timedelta(minutes=5)

    async def run() -> None:
        claimed = claim()
        set_columns(item_id, locked_at=old)
        task = asyncio.create_task(RecipeImportWorker(renew_interval=0.05).work(claimed))
        await asyncio.sleep(0.5)
        assert with_repo(lambda repo: repo.session.get(RecipeImport, UUID(item_id)).locked_at) > old

        with_repo(lambda repo: repo.delete(UUID(item_id)))
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)

    asyncio.run(run())
    assert cancelled
