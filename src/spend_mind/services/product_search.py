from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from spend_mind.integrations.openai import OpenAIResponses
from spend_mind.repositories.product import ProductMatch, search_nearest_products


async def search_products(
    session_factory: async_sessionmaker[AsyncSession],
    client: OpenAIResponses,
    query: str,
    *,
    limit: int = 10,
    min_similarity: float | None = None,
) -> list[ProductMatch]:
    if not query.strip():
        raise ValueError("Product search query must not be blank")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Product search limit must be an integer between 1 and 100")
    if min_similarity is not None and not -1 <= min_similarity <= 1:
        raise ValueError("Minimum similarity must be between -1 and 1")

    embedding = await client.create_embedding(query)
    async with session_factory.begin() as session:
        await session.execute(text("SET TRANSACTION READ ONLY"))
        return await search_nearest_products(
            session, embedding, limit=limit, min_similarity=min_similarity
        )
