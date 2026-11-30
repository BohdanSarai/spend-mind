from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from spend_mind.models import ProductType


async def list_product_types(session: AsyncSession) -> dict[int, str]:
    rows = await session.execute(
        select(ProductType.id, ProductType.name).order_by(ProductType.id)
    )
    return {type_id: name for type_id, name in rows}


async def get_or_create_product_type(session: AsyncSession, name: str) -> int:
    statement = (
        insert(ProductType)
        .values(name=name)
        .on_conflict_do_nothing(index_elements=[ProductType.normalized_name])
        .returning(ProductType.id)
    )
    product_type_id = await session.scalar(statement)
    if product_type_id is None:
        product_type_id = await session.scalar(
            select(ProductType.id).where(
                ProductType.normalized_name == func.normalize_product_name(name)
            )
        )
        if product_type_id is None:
            raise RuntimeError("Conflicting product type no longer exists")
    return product_type_id
