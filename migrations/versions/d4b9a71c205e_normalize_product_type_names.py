"""Enforce uniqueness of normalized product type names."""

import sqlalchemy as sa
from alembic import op

revision = "d4b9a71c205e"
down_revision = "a2e8dc614fb3"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("LOCK TABLE product_types IN SHARE ROW EXCLUSIVE MODE")
    op.execute("""
        DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM product_types WHERE normalize_product_name(name) = ''
            ) THEN
                RAISE EXCEPTION 'Empty normalized product type names exist';
            END IF;
            IF EXISTS (
                SELECT 1 FROM product_types
                GROUP BY normalize_product_name(name) COLLATE "C"
                HAVING count(*) > 1
            ) THEN
                RAISE EXCEPTION 'Normalized product type name collisions exist';
            END IF;
        END;
        $$;
    """)
    op.create_check_constraint(
        op.f("ck_product_types_normalized_name_nonempty"),
        "product_types",
        "normalize_product_name(name) <> ''",
    )
    op.create_index(
        "uq_product_types_normalized_name",
        "product_types",
        [sa.text('(normalize_product_name(name) COLLATE "C")')],
        unique=True,
    )
    op.drop_constraint(op.f("uq_product_types_name"), "product_types", type_="unique")


def downgrade() -> None:
    op.create_unique_constraint(
        op.f("uq_product_types_name"), "product_types", ["name"]
    )
    op.drop_index("uq_product_types_normalized_name", table_name="product_types")
    op.drop_constraint(
        op.f("ck_product_types_normalized_name_nonempty"),
        "product_types",
        type_="check",
    )
