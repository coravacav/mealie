from collections.abc import Iterable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any
from uuid import UUID, uuid4

import sqlalchemy as sa
from pydantic import UUID4
from sqlalchemy.orm import aliased

from mealie.db.models._model_utils.datetime import get_utc_now
from mealie.db.models.group.ai_providers import AIProviderSettings
from mealie.db.models.household.recipe_import import RecipeImport
from mealie.db.models.recipe.recipe import RecipeModel
from mealie.schema.household.recipe_import import RecipeImportOut, RecipeImportReason, RecipeImportStatus

from .repository_generic import HouseholdRepositoryGeneric

CLAIM_LOCK_KEY = 0x6D65616C6965
"""Postgres advisory lock that makes claims run one at a time, so the limit on running imports is exact"""

AI_PROVIDER_COLUMNS = {
    "default": AIProviderSettings.default_provider_id,
    "audio": AIProviderSettings.audio_provider_id,
    "image": AIProviderSettings.image_provider_id,
}


@dataclass(frozen=True)
class ClaimedImport:
    """An import that one worker took. The token proves that the worker still holds it."""

    id: UUID
    token: str
    group_id: UUID
    household_id: UUID
    user_id: UUID | None
    url: str
    locale: str | None
    attempts: int
    waits: int
    created_recipe_id: UUID | None
    last_reason: str | None


class RepositoryRecipeImports(HouseholdRepositoryGeneric[RecipeImportOut, RecipeImport]):
    """
    Every change of status is one conditional UPDATE, so of several requests or processes that try
    the same change only one succeeds.
    """

    def _update_where(self, *conditions: sa.ColumnElement[bool], **values: Any) -> bool:
        stmt = (
            sa.update(RecipeImport)
            .where(*conditions)
            .filter_by(**self._filter_builder())
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        try:
            changed = self.session.execute(stmt).rowcount  # type: ignore[attr-defined]
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise

        return bool(changed)

    # ================================================================
    # Requests

    def retry(self, item_id: UUID4) -> bool:
        """Puts a failed import back to waiting. Returns False if it is not failed."""
        return self._update_where(
            RecipeImport.id == item_id,
            RecipeImport.status == RecipeImportStatus.failed,
            **self._fresh_start(),
        )

    def share_again(self, item_id: UUID4, *, user_id: UUID4, url: str, note: str | None, locale: str | None) -> bool:
        """
        Starts an import over, as if the link was new. Returns False unless the import failed, or its
        recipe is deleted.
        """
        recipe_exists = sa.exists().where(RecipeModel.id == RecipeImport.created_recipe_id)
        return self._update_where(
            RecipeImport.id == item_id,
            sa.or_(
                RecipeImport.status == RecipeImportStatus.failed,
                sa.and_(RecipeImport.status == RecipeImportStatus.done, ~recipe_exists),
            ),
            **self._fresh_start(),
            created_at=get_utc_now(),
            user_id=user_id,
            url=url,
            note=note,
            locale=locale,
        )

    @staticmethod
    def _fresh_start() -> dict[str, Any]:
        return {
            "status": RecipeImportStatus.waiting,
            "reason": None,
            "message": None,
            "attempts": 0,
            "waits": 0,
            "next_attempt_at": get_utc_now(),
        }

    # ================================================================
    # Worker

    @staticmethod
    def _is_due() -> sa.ColumnElement[bool]:
        has_new_provider = sa.exists().where(
            AIProviderSettings.group_id == RecipeImport.group_id,
            AIProviderSettings.default_provider_id.is_not(None),
            sa.or_(
                *(
                    sa.and_(RecipeImport.missing_providers.contains(name), column.is_not(None))
                    for name, column in AI_PROVIDER_COLUMNS.items()
                )
            ),
        )
        return sa.and_(
            RecipeImport.status == RecipeImportStatus.waiting,
            RecipeImport.next_attempt_at <= get_utc_now(),
            sa.or_(
                RecipeImport.reason.is_(None),
                RecipeImport.reason != RecipeImportReason.ai_not_configured,
                has_new_provider,
            ),
        )

    def claim_next(self, max_running: int) -> ClaimedImport | None:
        """Takes the import that is due the longest, unless `max_running` imports run in all processes together."""

        running = aliased(RecipeImport)
        running_count = (
            sa.select(sa.func.count(running.id)).where(running.status == RecipeImportStatus.working).scalar_subquery()
        )
        candidate_stmt = (
            sa.select(RecipeImport)
            .where(self._is_due(), running_count < max_running)
            .order_by(RecipeImport.next_attempt_at, RecipeImport.id)
            .limit(1)
        )

        # another process can take the candidate first, and then the next one is worth a try
        for _ in range(5):
            candidate = self.session.execute(candidate_stmt).scalars().one_or_none()
            if candidate is None:
                self.session.rollback()
                return None

            claim = ClaimedImport(
                id=candidate.id,
                token=uuid4().hex,
                group_id=candidate.group_id,
                household_id=candidate.household_id,
                user_id=candidate.user_id,
                url=candidate.url,
                locale=candidate.locale,
                attempts=candidate.attempts,
                waits=candidate.waits,
                created_recipe_id=candidate.created_recipe_id,
                last_reason=candidate.reason,
            )

            # SQLite cannot turn a read transaction into a write transaction if another process wrote since
            self.session.rollback()
            if self.session.get_bind().dialect.name == "postgresql":
                self.session.execute(sa.select(sa.func.pg_advisory_xact_lock(CLAIM_LOCK_KEY)))

            if self._update_where(
                RecipeImport.id == claim.id,
                self._is_due(),
                running_count < max_running,
                status=RecipeImportStatus.working,
                reason=None,
                message=None,
                locked_by=claim.token,
                locked_at=get_utc_now(),
            ):
                return claim

        return None

    def _update_claimed(self, claim: ClaimedImport, **values: Any) -> bool:
        return self._update_where(
            RecipeImport.id == claim.id,
            RecipeImport.status == RecipeImportStatus.working,
            RecipeImport.locked_by == claim.token,
            **values,
        )

    def _let_go(self, claim: ClaimedImport, status: RecipeImportStatus, **values: Any) -> bool:
        return self._update_claimed(claim, status=status, locked_by=None, locked_at=None, **values)

    def renew(self, claim: ClaimedImport, **values: Any) -> bool:
        """Shows that the worker is alive. Returns False if it no longer holds the import."""
        # keeps `updatedAt` for changes that mean something to a reader
        return self._update_claimed(claim, locked_at=get_utc_now(), update_at=RecipeImport.update_at, **values)

    def finish(self, claim: ClaimedImport, recipe_id: UUID4) -> bool:
        return self._let_go(
            claim, RecipeImportStatus.done, created_recipe_id=recipe_id, attempts=claim.attempts + 1, waits=0
        )

    def fail(self, claim: ClaimedImport, reason: RecipeImportReason, message: str) -> bool:
        return self._let_go(
            claim,
            RecipeImportStatus.failed,
            reason=reason,
            message=message,
            attempts=claim.attempts + 1,
            waits=0,
        )

    def try_later(self, claim: ClaimedImport, delay: timedelta) -> bool:
        """Puts an import back after a try that failed but was not the last one."""
        return self._let_go(
            claim,
            RecipeImportStatus.waiting,
            attempts=claim.attempts + 1,
            waits=0,
            next_attempt_at=get_utc_now() + delay,
        )

    def wait_for_ai(
        self,
        claim: ClaimedImport,
        reason: RecipeImportReason,
        message: str,
        delay: timedelta,
        missing_providers: Iterable[str] = (),
    ) -> bool:
        """Puts an import back without counting the try as an attempt."""
        return self._let_go(
            claim,
            RecipeImportStatus.waiting,
            reason=reason,
            message=message,
            missing_providers=",".join(missing_providers) or None,
            waits=claim.waits + 1 if reason == RecipeImportReason.ai_unreachable else 0,
            next_attempt_at=get_utc_now() + delay,
        )

    def put_back(self, claim: ClaimedImport) -> bool:
        """Gives an unfinished import to whichever worker is free next."""
        return self._let_go(claim, RecipeImportStatus.waiting, next_attempt_at=get_utc_now())

    def release_abandoned(self, max_age: timedelta, retry_delay: timedelta) -> int:
        """
        Puts imports back to waiting whose worker stopped without letting go of them.

        The first time, the import is due at once. An import that keeps losing its worker might be what
        stops it, so from then on it waits `retry_delay`.
        """
        is_abandoned = sa.and_(
            RecipeImport.status == RecipeImportStatus.working,
            sa.or_(RecipeImport.locked_at.is_(None), RecipeImport.locked_at < get_utc_now() - max_age),
        )
        rows = self.session.execute(sa.select(RecipeImport.id, RecipeImport.waits).where(is_abandoned)).all()
        self.session.rollback()

        return sum(
            self._update_where(
                RecipeImport.id == row.id,
                is_abandoned,
                status=RecipeImportStatus.waiting,
                locked_by=None,
                locked_at=None,
                waits=row.waits + 1,
                next_attempt_at=get_utc_now() + (retry_delay if row.waits else timedelta()),
            )
            for row in rows
        )
