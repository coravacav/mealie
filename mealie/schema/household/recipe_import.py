from datetime import datetime
from enum import StrEnum
from urllib.parse import urlsplit

from pydantic import UUID4, ConfigDict, Field, field_validator
from sqlalchemy.orm import joinedload
from sqlalchemy.orm.interfaces import LoaderOption

from mealie.db.models.household.recipe_import import RecipeImport
from mealie.db.models.recipe.recipe import RecipeModel
from mealie.schema._mealie import MealieModel
from mealie.schema._mealie.mealie_model import MealieOutModel, UpdatedAtField
from mealie.schema.response.pagination import PaginationBase


class RecipeImportStatus(StrEnum):
    waiting = "waiting"
    working = "working"
    done = "done"
    failed = "failed"


class RecipeImportReason(StrEnum):
    ai_not_configured = "ai_not_configured"
    ai_unreachable = "ai_unreachable"
    site_unreachable = "site_unreachable"
    no_recipe = "no_recipe"
    error = "error"


class RecipeImportCreate(MealieModel):
    url: str = Field(..., max_length=8192)
    note: str | None = Field(None, max_length=10_000)

    @field_validator("url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        value = value.strip()
        if any(ord(char) < 32 or ord(char) == 127 for char in value):
            raise ValueError("url contains control characters")

        parts = urlsplit(value)
        # reading the port raises a ValueError if it is not a valid number
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname or parts.port == 0:
            raise ValueError("url must be an http or https URL")

        return value


class RecipeImportSave(RecipeImportCreate):
    group_id: UUID4
    household_id: UUID4
    user_id: UUID4
    url_hash: str
    locale: str | None = None


class RecipeImportOut(MealieOutModel):
    id: UUID4
    url: str
    note: str | None = None
    status: RecipeImportStatus
    reason: RecipeImportReason | None = None
    message: str | None = None
    attempts: int = 0

    recipe_id: UUID4 | None = None
    recipe_slug: str | None = None
    recipe_name: str | None = None

    created_at: datetime
    updated_at: datetime = UpdatedAtField(...)

    model_config = ConfigDict(from_attributes=True)

    @classmethod
    def loader_options(cls) -> list[LoaderOption]:
        return [joinedload(RecipeImport.recipe).load_only(RecipeModel.id, RecipeModel.slug, RecipeModel.name)]


class RecipeImportPagination(PaginationBase):
    items: list[RecipeImportOut]
