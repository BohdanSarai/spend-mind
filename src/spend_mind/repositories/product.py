from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from spend_mind.models import Product


async def find_product_by_name(session: AsyncSession, name: str) -> Product | None:
    return await session.scalar(
        select(Product).where(
            Product.normalized_name == func.normalize_product_name(name)
        )
    )


async def insert_product_if_absent(
    session: AsyncSession,
    name: str,
    product_type_id: int,
    *,
    embedding: list[float] | None = None,
) -> Product | None:
    statement = (
        insert(Product)
        .values(name=name, product_type_id=product_type_id, embedding=embedding)
        .on_conflict_do_nothing(constraint="uq_products_normalized_name")
        .returning(Product)
    )
    return await session.scalar(statement)


async def get_or_create_product(
    session: AsyncSession, name: str, product_type_id: int
) -> Product:
    product = await insert_product_if_absent(session, name, product_type_id)
    if product is not None:
        return product
    # READ COMMITTED gives this separate statement a snapshot of the winner.
    existing = await find_product_by_name(session, name)
    if existing is None:
        raise RuntimeError("Conflicting product no longer exists")
    return existing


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
