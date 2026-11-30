from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from spend_mind.models import Product


@dataclass(frozen=True, slots=True)
class ProductMatch:
    id: int
    name: str
    product_type_id: int
    cosine_similarity: float


async def search_nearest_products(
    session: AsyncSession,
    embedding: list[float],
    *,
    limit: int,
    min_similarity: float | None,
) -> list[ProductMatch]:
    distance = Product.embedding.cosine_distance(embedding)
    similarity = (1.0 - distance).label("cosine_similarity")
    statement = select(
        Product.id, Product.name, Product.product_type_id, similarity
    ).where(
        Product.embedding.is_not(None),
        func.vector_norm(Product.embedding) > 0,
    )
    if min_similarity is not None:
        statement = statement.where(similarity >= min_similarity)
    rows = await session.execute(statement.order_by(distance, Product.id).limit(limit))
    return [ProductMatch(*row) for row in rows]
