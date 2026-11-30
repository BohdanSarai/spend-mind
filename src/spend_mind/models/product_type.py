from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, Computed, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from spend_mind.models.base import Base

if TYPE_CHECKING:
    from spend_mind.models.product import Product


class ProductType(Base):
    __tablename__ = "product_types"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    normalized_name: Mapped[str] = mapped_column(
        Text(collation="C"),
        Computed("normalize_product_name(name)", persisted=True),
        nullable=False,
    )

    __table_args__ = (
        CheckConstraint(
            "normalize_product_name(name) <> ''", name="normalized_name_nonempty"
        ),
        Index("uq_product_types_normalized_name", "normalized_name", unique=True),
    )

    products: Mapped[list["Product"]] = relationship(back_populates="product_type")
