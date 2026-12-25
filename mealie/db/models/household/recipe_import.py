from datetime import datetime
from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.orm import Mapped, backref, mapped_column, relationship

from .._model_base import BaseMixins, FilterableColumn, SqlAlchemyBase
from .._model_utils.auto_init import auto_init
from .._model_utils.datetime import NaiveDateTime, get_utc_now
from .._model_utils.guid import GUID

if TYPE_CHECKING:
    from ..group import Group
    from ..recipe import RecipeModel
    from ..users import User
    from .household import Household


class RecipeImport(SqlAlchemyBase, BaseMixins):
    """A link that a household shared, and how far its import is"""

    __tablename__ = "recipe_imports"
    __table_args__ = (
        sa.UniqueConstraint("household_id", "url_hash", name="recipe_imports_household_id_url_hash_key"),
        sa.Index("ix_recipe_imports_status_next_attempt_at", "status", "next_attempt_at"),
    )

    id: FilterableColumn[GUID] = mapped_column(GUID, primary_key=True, default=GUID.generate)

    # The backrefs keep this feature out of the Group, Household and User models
    group_id: FilterableColumn[GUID] = mapped_column(GUID, sa.ForeignKey("groups.id"), nullable=False, index=True)
    group: Mapped[Group] = relationship("Group", backref=backref("recipe_imports", cascade="all, delete-orphan"))
    household_id: FilterableColumn[GUID] = mapped_column(
        GUID, sa.ForeignKey("households.id"), nullable=False, index=True
    )
    household: Mapped[Household] = relationship(
        "Household", backref=backref("recipe_imports", cascade="all, delete-orphan")
    )
    user_id: FilterableColumn[GUID | None] = mapped_column(GUID, sa.ForeignKey("users.id"), nullable=True, index=True)
    """Who shared the link. Becomes null when that user is deleted."""
    user: Mapped[User | None] = relationship("User", backref="recipe_imports")

    url: FilterableColumn[str] = mapped_column(sa.String, nullable=False)
    url_hash: Mapped[str] = mapped_column(sa.String(64), nullable=False)
    """Hash of the normalized URL. A plain URL can be too long for a database index."""
    note: Mapped[str | None] = mapped_column(sa.String)
    locale: Mapped[str | None] = mapped_column(sa.String)

    status: FilterableColumn[str] = mapped_column(sa.String, nullable=False, default="waiting")
    reason: FilterableColumn[str | None] = mapped_column(sa.String)
    message: Mapped[str | None] = mapped_column(sa.String)

    missing_providers: Mapped[str | None] = mapped_column(sa.String)
    """
    For an import that waits with `ai_not_configured`: the AI providers that its group did not have at
    the last try, separated by commas. It is due again once the group has one of them.
    """

    attempts: FilterableColumn[int] = mapped_column(sa.Integer, nullable=False, default=0)
    """Tries that ended in a result. A try that found the AI provider down does not count."""
    waits: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=0)
    """Consecutive tries that did not count as an attempt, which set the length of the next wait"""
    next_attempt_at: Mapped[datetime] = mapped_column(NaiveDateTime, nullable=False, default=get_utc_now)

    locked_by: Mapped[str | None] = mapped_column(sa.String)
    """Token of the claim that is working on this import"""
    locked_at: Mapped[datetime | None] = mapped_column(NaiveDateTime)
    """When that claim was last renewed. An old value means that its process is gone."""

    created_recipe_id: Mapped[GUID | None] = mapped_column(GUID)
    """
    Set just before the recipe is saved, so a crash between the two saves does not import it twice.
    Not a foreign key, because a user can delete the recipe and keep the import.
    """
    recipe: Mapped[RecipeModel | None] = relationship(
        "RecipeModel",
        primaryjoin="foreign(RecipeImport.created_recipe_id) == RecipeModel.id",
        viewonly=True,
        uselist=False,
    )

    @property
    def _finished_recipe(self) -> RecipeModel | None:
        return self.recipe if self.status == "done" else None

    @property
    def recipe_id(self) -> GUID | None:
        return self._finished_recipe.id if self._finished_recipe else None

    @property
    def recipe_slug(self) -> str | None:
        return self._finished_recipe.slug if self._finished_recipe else None

    @property
    def recipe_name(self) -> str | None:
        return self._finished_recipe.name if self._finished_recipe else None

    @auto_init()
    def __init__(self, **_) -> None:
        pass
