import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from mealie.db.models.household.recipe_import import RecipeImport
from tests.utils.alembic_reader import ALEMBIC_MIGRATIONS, import_file


def test_recipe_imports_migration_up_and_down() -> None:
    migration = import_file("add_recipe_imports", next(ALEMBIC_MIGRATIONS.glob("*7d3f0b9c5e21*.py")))
    engine = sa.create_engine("sqlite://")

    try:
        with engine.connect() as connection:
            for table in ("groups", "households", "users"):
                connection.execute(sa.text(f"CREATE TABLE {table} (id CHAR(32) PRIMARY KEY)"))

            with Operations.context(MigrationContext.configure(connection)):
                migration.upgrade()

            inspector = sa.inspect(connection)
            columns = {column["name"]: column["nullable"] for column in inspector.get_columns("recipe_imports")}
            assert columns == {column.name: column.nullable for column in RecipeImport.__table__.columns}
            assert {index["name"] for index in inspector.get_indexes("recipe_imports")} == {
                index.name for index in RecipeImport.__table__.indexes
            }

            insert = sa.text(
                "INSERT INTO recipe_imports (id, group_id, household_id, url, url_hash, status, attempts, waits, "
                "next_attempt_at) VALUES (:id, 'g', :household, 'u', 'h', 'waiting', 0, 0, '2026-01-01 00:00:00')"
            )
            connection.execute(insert, {"id": "1", "household": "a"})
            connection.execute(insert, {"id": "2", "household": "b"})
            with pytest.raises(sa.exc.IntegrityError):
                connection.execute(insert, {"id": "3", "household": "a"})

            with Operations.context(MigrationContext.configure(connection)):
                migration.downgrade()

            assert set(sa.inspect(connection).get_table_names()) == {"groups", "households", "users"}
    finally:
        engine.dispose()
