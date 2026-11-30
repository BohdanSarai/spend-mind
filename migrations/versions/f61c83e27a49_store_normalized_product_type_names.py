"""Store normalized product type names in a generated column."""

import sqlalchemy as sa
from alembic import op

revision = "f61c83e27a49"
down_revision = "d4b9a71c205e"
branch_labels = None
depends_on = None

INDEX_NAME = "uq_product_types_normalized_name"


def upgrade() -> None:
    op.add_column(
        "product_types",
        sa.Column(
            "normalized_name",
            sa.Text(collation="C"),
            sa.Computed("normalize_product_name(name)", persisted=True),
            nullable=False,
        ),
    )
    op.drop_index(INDEX_NAME, table_name="product_types")
    op.create_index(INDEX_NAME, "product_types", ["normalized_name"], unique=True)


def downgrade() -> None:
    op.drop_index(INDEX_NAME, table_name="product_types")
    op.create_index(
        INDEX_NAME,
        "product_types",
        [sa.text('(normalize_product_name(name) COLLATE "C")')],
        unique=True,
    )
    op.drop_column("product_types", "normalized_name")
