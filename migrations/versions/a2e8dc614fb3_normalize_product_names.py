"""Normalize product names and enforce catalogue uniqueness."""

import sqlalchemy as sa
from alembic import op

revision = "a2e8dc614fb3"
down_revision = "3f21ca90de47"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(r"""
        CREATE FUNCTION normalize_product_name(product_name text) RETURNS text
        LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE
        RETURN lower(
            regexp_replace(
                btrim(regexp_replace(
                    translate(product_name, chr(160) || chr(8239), '  '),
                    '[[:space:]]+', ' ', 'g'
                )),
                '([0-9]),(?=[0-9])', '\1.', 'g'
            )
        )
    """)
    op.add_column(
        "products",
        sa.Column(
            "normalized_name",
            sa.Text(collation="C"),
            sa.Computed("normalize_product_name(name)", persisted=True),
            nullable=False,
        ),
    )
    op.execute("""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM products WHERE normalized_name = '') THEN
                RAISE EXCEPTION 'Empty normalized product names exist';
            END IF;
            IF EXISTS (
                SELECT 1 FROM products
                GROUP BY normalized_name
                HAVING count(*) > 1
            ) THEN
                RAISE EXCEPTION 'Normalized product name collisions exist';
            END IF;
        END;
        $$;
    """)
    op.create_check_constraint(
        op.f("ck_products_normalized_name_nonempty"),
        "products",
        "normalized_name <> ''",
    )
    op.create_unique_constraint(
        op.f("uq_products_normalized_name"), "products", ["normalized_name"]
    )


def downgrade() -> None:
    op.drop_constraint(op.f("uq_products_normalized_name"), "products", type_="unique")
    op.drop_constraint(
        op.f("ck_products_normalized_name_nonempty"), "products", type_="check"
    )
    op.drop_column("products", "normalized_name")
    op.execute("DROP FUNCTION normalize_product_name(text)")
