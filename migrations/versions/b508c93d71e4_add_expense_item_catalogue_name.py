"""Store the optional catalogue label extracted from an expense item."""

import sqlalchemy as sa
from alembic import op

revision = "b508c93d71e4"
down_revision = "f61c83e27a49"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "expense_items", sa.Column("catalogue_name", sa.String(255), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("expense_items", "catalogue_name")
