"""add recipe imports

Revision ID: 7d3f0b9c5e21
Revises: a136609cde0f
Create Date: 2026-12-25 12:00:00.000000

"""

import sqlalchemy as sa
from alembic import op

import mealie.db.migration_types

# revision identifiers, used by Alembic.
revision = "7d3f0b9c5e21"
down_revision: str | None = "a136609cde0f"
branch_labels: str | tuple[str, ...] | None = None
depends_on: str | tuple[str, ...] | None = None


def upgrade():
    op.create_table(
        "recipe_imports",
        sa.Column("id", mealie.db.migration_types.GUID(), nullable=False),
        sa.Column("group_id", mealie.db.migration_types.GUID(), nullable=False),
        sa.Column("household_id", mealie.db.migration_types.GUID(), nullable=False),
        sa.Column("user_id", mealie.db.migration_types.GUID(), nullable=True),
        sa.Column("url", sa.String(), nullable=False),
        sa.Column("url_hash", sa.String(length=64), nullable=False),
        sa.Column("note", sa.String(), nullable=True),
        sa.Column("locale", sa.String(), nullable=True),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("reason", sa.String(), nullable=True),
        sa.Column("message", sa.String(), nullable=True),
        sa.Column("missing_providers", sa.String(), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("waits", sa.Integer(), nullable=False),
        sa.Column("next_attempt_at", mealie.db.migration_types.NaiveDateTime(), nullable=False),
        sa.Column("locked_by", sa.String(), nullable=True),
        sa.Column("locked_at", mealie.db.migration_types.NaiveDateTime(), nullable=True),
        sa.Column("created_recipe_id", mealie.db.migration_types.GUID(), nullable=True),
        sa.Column("created_at", mealie.db.migration_types.NaiveDateTime(), nullable=True),
        sa.Column("update_at", mealie.db.migration_types.NaiveDateTime(), nullable=True),
        sa.ForeignKeyConstraint(["group_id"], ["groups.id"]),
        sa.ForeignKeyConstraint(["household_id"], ["households.id"]),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("household_id", "url_hash", name="recipe_imports_household_id_url_hash_key"),
    )
    with op.batch_alter_table("recipe_imports", schema=None) as batch_op:
        batch_op.create_index(batch_op.f("ix_recipe_imports_created_at"), ["created_at"], unique=False)
        batch_op.create_index(batch_op.f("ix_recipe_imports_group_id"), ["group_id"], unique=False)
        batch_op.create_index(batch_op.f("ix_recipe_imports_household_id"), ["household_id"], unique=False)
        batch_op.create_index(batch_op.f("ix_recipe_imports_user_id"), ["user_id"], unique=False)
        batch_op.create_index("ix_recipe_imports_status_next_attempt_at", ["status", "next_attempt_at"], unique=False)


def downgrade():
    op.drop_table("recipe_imports")
