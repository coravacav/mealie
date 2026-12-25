from pydantic import UUID4
from sqlalchemy.exc import IntegrityError

from mealie.repos.repository_factory import AllRepositories
from mealie.schema.household.recipe_import import (
    RecipeImportCreate,
    RecipeImportOut,
    RecipeImportSave,
    RecipeImportStatus,
)
from mealie.schema.user.user import PrivateUser
from mealie.services._base_service import BaseService

from .links import hash_url

MAX_SUBMIT_TRIES = 5


class RecipeImportService(BaseService):
    def __init__(self, repos: AllRepositories) -> None:
        self.repo = repos.recipe_imports
        super().__init__()

    def submit(self, data: RecipeImportCreate, user: PrivateUser, locale: str | None) -> tuple[RecipeImportOut, bool]:
        """
        Stores a link to import. Returns the import, and whether it has to run.

        A household has at most one import for each link. A link that is waiting, working or done is
        returned as it is. One that failed, or whose recipe is deleted, starts over.

        The database decides between requests that arrive together, by its unique constraint and by
        the condition on the update. The request that loses reads what the other one stored.
        """
        url_hash = hash_url(data.url)

        for remaining in reversed(range(MAX_SUBMIT_TRIES)):
            if existing := self.repo.get_one(url_hash, "url_hash"):
                started = self.repo.share_again(
                    existing.id, user_id=user.id, url=data.url, note=data.note, locale=locale
                )
                current = self.repo.get_one(existing.id)
                if current and current.status != RecipeImportStatus.failed:
                    return current, started
                continue

            try:
                new_import = self.repo.create(
                    data.cast(
                        RecipeImportSave,
                        group_id=user.group_id,
                        household_id=user.household_id,
                        user_id=user.id,
                        url_hash=url_hash,
                        locale=locale,
                    )
                )
                return new_import, True
            except IntegrityError:
                if not remaining:
                    raise

        raise RuntimeError("The import was deleted each time it was stored")

    def retry(self, item_id: UUID4) -> bool:
        return self.repo.retry(item_id)
