import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta

from mealie.core.root_logger import get_logger
from mealie.db.db_setup import session_context
from mealie.repos.all_repositories import get_repositories
from mealie.repos.repository_recipe_imports import ClaimedImport, RepositoryRecipeImports
from mealie.schema.household.recipe_import import RecipeImportReason
from mealie.schema.recipe.recipe import RecipeOut

from . import problems
from .importer import RecipeImporter

MAX_RUNNING = 2
"""Imports that run at once, in all processes together"""

MAX_ATTEMPTS = 3

TIME_LIMIT = 20 * 60
"""Seconds that one import may take. Transcribing a long video on a small computer is slow."""

POLL_INTERVAL = 5
"""Seconds between two looks for due imports. A new import in the same process does not wait for this."""

RENEW_INTERVAL = 20
ABANDONED_AFTER = timedelta(seconds=90)
"""How long an import may go without a sign of life from its worker"""

STOP_TIMEOUT = 10

NOT_CONFIGURED_DELAY = timedelta(seconds=30)
"""The import is not due at all until a missing provider is added. This is only the shortest wait."""


def _backoff(base: timedelta, count: int, longest: timedelta) -> timedelta:
    return min(base * 2 ** min(count, 16), longest)


def retry_delay(attempts: int) -> timedelta:
    """After `attempts` failed attempts before this one: 30 seconds, then 1 minute."""
    return _backoff(timedelta(seconds=30), attempts, timedelta(minutes=10))


def unreachable_delay(waits: int) -> timedelta:
    """For a provider that might be back in a minute or in a day: 30 seconds, doubled up to 10 minutes."""
    return _backoff(timedelta(seconds=30), waits, timedelta(minutes=10))


class _DaemonExecutor(ThreadPoolExecutor):
    """
    Runs each call in a daemon thread. Python waits for the threads of an ordinary executor before it
    exits, and a video download, which cannot be cancelled, would hold up the server's shutdown.
    """

    def submit(self, fn, /, *args, **kwargs):  # type: ignore[override]
        future: Future = Future()

        def run() -> None:
            if not future.set_running_or_notify_cancel():
                return
            try:
                result = fn(*args, **kwargs)
            except BaseException as e:
                future.set_exception(e)
            else:
                future.set_result(result)

        threading.Thread(target=run, name="recipe-import-call", daemon=True).start()
        return future


class RecipeImportWorker:
    """
    Runs the imports that are waiting, in a thread with its own event loop. Parsing a page and writing
    to the database block the loop they run in, which should not be the one that answers requests.

    Each server process has one worker. They share the work through the database: a worker claims an
    import, renews the claim while it works, and lets go of it at the end. An import whose claim is not
    renewed goes back to waiting.
    """

    def __init__(
        self,
        *,
        max_running: int = MAX_RUNNING,
        time_limit: float = TIME_LIMIT,
        poll_interval: float = POLL_INTERVAL,
        renew_interval: float = RENEW_INTERVAL,
    ) -> None:
        self.max_running = max_running
        self.time_limit = time_limit
        self.poll_interval = poll_interval
        self.renew_interval = renew_interval
        self.logger = get_logger()

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake = asyncio.Event()
        self._stopping = threading.Event()

    # ================================================================
    # Called from other threads

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return

        self._stopping.clear()
        self._thread = threading.Thread(target=self._run_thread, name="recipe-imports", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = STOP_TIMEOUT) -> None:
        """Stops the worker. Unfinished imports go back to waiting."""
        self._stopping.set()
        self.wake()
        if self._thread:
            self._thread.join(timeout)
            if self._thread.is_alive():
                self.logger.warning("The recipe import worker did not stop in time")

    def wake(self) -> None:
        """Makes the worker look for due imports now. Does nothing if it does not run in this process."""
        loop = self._loop
        if loop is None:
            return

        try:
            loop.call_soon_threadsafe(self._wake.set)
        except RuntimeError:
            # the loop closed since
            pass

    # ================================================================
    # The worker's thread

    def _run_thread(self) -> None:
        try:
            asyncio.run(self._run())
        except Exception:
            self.logger.exception("The recipe import worker stopped because of an error")

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        loop.set_default_executor(_DaemonExecutor())
        self._wake = asyncio.Event()
        self._loop = loop

        tasks: set[asyncio.Task] = set()
        try:
            while not self._stopping.is_set():
                self._wake.clear()
                try:
                    self._start_due(tasks)
                except Exception:
                    self.logger.exception("Could not look for recipe imports")

                try:
                    await asyncio.wait_for(self._wake.wait(), self.poll_interval)
                except TimeoutError:
                    pass
        finally:
            self._loop = None
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    def _start_due(self, tasks: set[asyncio.Task]) -> None:
        self._with_repo(lambda repo: repo.release_abandoned(ABANDONED_AFTER, timedelta(minutes=5)))

        while len(tasks) < self.max_running:
            claim = self._with_repo(lambda repo: repo.claim_next(self.max_running))
            if claim is None:
                return

            task = asyncio.create_task(self.work(claim))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
            task.add_done_callback(lambda _: self._wake.set())

    @staticmethod
    def _with_repo[T](action: Callable[[RepositoryRecipeImports], T]) -> T:
        with session_context() as session:
            return action(get_repositories(session, group_id=None, household_id=None).recipe_imports)

    # ================================================================
    # One import

    async def work(self, claim: ClaimedImport) -> None:
        """Runs a claimed import and stores how it ended. Raises nothing but a cancellation."""
        task = asyncio.current_task()
        assert task
        renewal = asyncio.create_task(self._keep_claim(claim, task))

        try:
            with session_context() as session:
                importer = RecipeImporter(session, claim)
                try:
                    recipe = await importer.run(
                        self.time_limit,
                        lambda recipe_id: self._with_repo(lambda repo: repo.renew(claim, created_recipe_id=recipe_id)),
                    )
                except problems.ImportStoppedError as e:
                    self.logger.info(f"Recipe import {claim.id} stopped: {e}")
                    self._store_problem(claim, e, importer.translator.t(e.message_key))
                    return
                except Exception as e:
                    self.logger.exception(f"Recipe import {claim.id} failed")
                    problem = problems.other_error(e)
                    self._store_problem(claim, problem, importer.translator.t(problem.message_key))
                    return

                if recipe:
                    await self._finish(claim, importer, recipe)
        except asyncio.CancelledError:
            # changes nothing if the import is finished, deleted, or claimed by another worker
            self._with_repo(lambda repo: repo.put_back(claim))
            raise
        except Exception:
            # The database is the likely cause. The claim runs out, and the import is tried again.
            self.logger.exception(f"Could not store the result of recipe import {claim.id}")
        finally:
            renewal.cancel()

    async def _finish(self, claim: ClaimedImport, importer: RecipeImporter, recipe: RecipeOut) -> None:
        if not self._with_repo(lambda repo: repo.finish(claim, recipe.id)):
            return

        self.logger.info(f"Recipe import {claim.id} created the recipe {recipe.slug}")
        try:
            await importer.publish_created(recipe)
        except Exception:
            self.logger.exception(f"Could not send the event for recipe import {claim.id}")

    def _store_problem(self, claim: ClaimedImport, problem: problems.ImportStoppedError, message: str) -> None:
        def store(repo: RepositoryRecipeImports) -> bool:
            match problem.reason:
                case RecipeImportReason.ai_not_configured:
                    return repo.wait_for_ai(
                        claim, problem.reason, message, NOT_CONFIGURED_DELAY, problem.missing_providers
                    )
                case RecipeImportReason.ai_unreachable:
                    return repo.wait_for_ai(claim, problem.reason, message, unreachable_delay(claim.waits))
                case RecipeImportReason.no_recipe:
                    return repo.fail(claim, problem.reason, message)

            if claim.attempts + 1 >= MAX_ATTEMPTS:
                return repo.fail(claim, problem.reason, message)
            return repo.try_later(claim, retry_delay(claim.attempts))

        self._with_repo(store)

    async def _keep_claim(self, claim: ClaimedImport, task: asyncio.Task) -> None:
        """Renews the claim, and stops the import if it was deleted or taken by another worker."""
        while True:
            await asyncio.sleep(self.renew_interval)
            try:
                still_claimed = self._with_repo(lambda repo: repo.renew(claim))
            except Exception:
                self.logger.exception(f"Could not renew the claim on recipe import {claim.id}")
                continue

            if not still_claimed:
                self.logger.info(f"Recipe import {claim.id} was deleted or taken over")
                task.cancel()
                return


recipe_import_worker = RecipeImportWorker()
