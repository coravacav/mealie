from functools import cached_property

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import UUID4

from mealie.routes._base.base_controllers import BaseUserController
from mealie.routes._base.controller import controller
from mealie.routes._base.mixins import HttpRepo
from mealie.schema.household.recipe_import import (
    RecipeImportCreate,
    RecipeImportOut,
    RecipeImportPagination,
    RecipeImportSave,
)
from mealie.schema.response.pagination import PaginationQuery
from mealie.schema.response.responses import ErrorResponse
from mealie.services.recipe_imports import RecipeImportService, recipe_import_worker

router = APIRouter(prefix="/households/recipe-imports", tags=["Households: Recipe Imports"])


@controller(router)
class RecipeImportsController(BaseUserController):
    @cached_property
    def repo(self):
        return self.repos.recipe_imports

    @cached_property
    def service(self) -> RecipeImportService:
        return RecipeImportService(self.repos)

    @property
    def mixins(self) -> HttpRepo:
        return HttpRepo[RecipeImportSave, RecipeImportOut, RecipeImportSave](self.repo, self.logger)

    @router.get("", response_model=RecipeImportPagination)
    def get_all(self, q: PaginationQuery = Depends(PaginationQuery)):
        response = self.repo.page_all(pagination=q, override=RecipeImportOut)
        response.set_pagination_guides(router.url_path_for("get_all"), q.model_dump())
        return response

    @router.post(
        "",
        response_model=RecipeImportOut,
        status_code=status.HTTP_202_ACCEPTED,
        responses={status.HTTP_200_OK: {"model": RecipeImportOut, "description": "The household has this link"}},
    )
    def create_one(self, data: RecipeImportCreate, response: Response):
        """Stores a link and imports it in the background."""
        recipe_import, started = self.service.submit(data, self.user, self.locale_config.key)
        if started:
            recipe_import_worker.wake()
        else:
            response.status_code = status.HTTP_200_OK

        return recipe_import

    @router.get("/{item_id}", response_model=RecipeImportOut)
    def get_one(self, item_id: UUID4):
        return self.mixins.get_one(item_id)

    @router.post("/{item_id}/retry", response_model=RecipeImportOut)
    def retry_one(self, item_id: UUID4):
        """Puts a failed import back to waiting."""
        self.mixins.get_one(item_id)
        if not self.service.retry(item_id):
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                detail=ErrorResponse.respond(message=self.t("recipe.import-inbox.not-failed")),
            )

        recipe_import_worker.wake()
        return self.mixins.get_one(item_id)

    @router.delete("/{item_id}", response_model=RecipeImportOut)
    def delete_one(self, item_id: UUID4):
        """Forgets an import. The recipe stays."""
        return self.mixins.delete_one(item_id)
