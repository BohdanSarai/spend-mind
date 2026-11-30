import os
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import URL, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from spend_mind.integrations.openai import OpenAIErrorKind, OpenAIRequestFailed
from spend_mind.models import Product, ProductType
from spend_mind.repositories.product import ProductMatch, search_nearest_products
from spend_mind.services import product_search


def vector(first: float, second: float = 0) -> list[float]:
    return [first, second, *([0.0] * 1534)]


@pytest_asyncio.fixture
async def sessions() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    port = os.getenv("SPEND_MIND_EXPENSE_TEST_PORT")
    if not port:
        pytest.skip("Requires isolated PostgreSQL with pgvector")
    engine = create_async_engine(
        URL.create(
            "postgresql+asyncpg",
            username="expense_check",
            host="127.0.0.1",
            port=int(port),
            database="expense_check",
        )
    )
    try:
        yield async_sessionmaker(engine)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_pgvector_search_scores_filters_and_orders_products(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as session:
        kind = ProductType(name=f"Product search {uuid4().hex}")
        session.add(kind)
        await session.flush()
        products = [
            Product(name=name, embedding=embedding, product_type_id=kind.id)
            for name, embedding in [
                ("Exact", vector(1)),
                ("Parallel", vector(2)),
                ("Near", vector(1, 1)),
                ("Orthogonal", vector(0, 1)),
                ("Opposite", vector(-1)),
                ("Missing", None),
                ("Zero", vector(0)),
            ]
        ]
        session.add_all(products)
        await session.flush()

        result = await search_nearest_products(
            session, vector(1), limit=10, min_similarity=None
        )
        assert [row.id for row in result] == [item.id for item in products[:5]]
        assert [row.cosine_similarity for row in result] == pytest.approx(
            [1.0, 1.0, 2**-0.5, 0.0, -1.0]
        )
        assert result[0] == ProductMatch(products[0].id, "Exact", kind.id, 1.0)
        assert not hasattr(result[0], "embedding")
        assert (
            await search_nearest_products(
                session, vector(1), limit=1, min_similarity=1.0
            )
            == result[:1]
        )
        assert (
            await search_nearest_products(
                session, vector(1), limit=10, min_similarity=0.0
            )
            == result[:4]
        )
        assert (
            await search_nearest_products(
                session, vector(0, -1), limit=10, min_similarity=1.0
            )
            == []
        )


@pytest.mark.asyncio
async def test_service_opens_read_only_transaction_after_embedding(
    sessions: async_sessionmaker[AsyncSession], monkeypatch: pytest.MonkeyPatch
) -> None:
    query_vector = vector(1)
    embedding = AsyncMock(return_value=query_vector)
    client = Mock(create_embedding=embedding)
    factory = Mock(wraps=sessions)

    async def create_embedding(query: str) -> list[float]:
        assert query == "Кава"
        factory.begin.assert_not_called()
        return query_vector

    async def search(
        session: AsyncSession,
        embedding: list[float],
        *,
        limit: int,
        min_similarity: float | None,
    ) -> list[ProductMatch]:
        assert await session.scalar(text("SHOW transaction_read_only")) == "on"
        assert embedding is query_vector
        assert (limit, min_similarity) == (10, None)
        return await search_nearest_products(
            session, embedding, limit=limit, min_similarity=min_similarity
        )

    embedding.side_effect = create_embedding
    monkeypatch.setattr(product_search, "search_nearest_products", search)
    await product_search.search_products(factory, client, "Кава")
    embedding.assert_awaited_once_with("Кава")
    factory.begin.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "limit", "threshold"),
    [
        ("", 10, None),
        (" \t\n", 10, None),
        ("кава", 0, None),
        ("кава", 101, None),
        ("кава", 10, 1.01),
        ("кава", 10, float("nan")),
        ("кава", 10, float("inf")),
    ],
)
async def test_service_validates_before_openai(
    query: str, limit: int, threshold: float | None
) -> None:
    factory = Mock()
    client = Mock(create_embedding=AsyncMock())
    with pytest.raises(ValueError):
        await product_search.search_products(
            factory, client, query, limit=limit, min_similarity=threshold
        )
    client.create_embedding.assert_not_awaited()
    factory.begin.assert_not_called()


@pytest.mark.asyncio
async def test_openai_failure_does_not_start_database_search() -> None:
    factory = Mock()
    client = Mock(
        create_embedding=AsyncMock(
            side_effect=OpenAIRequestFailed(OpenAIErrorKind.TIMEOUT)
        )
    )
    with pytest.raises(OpenAIRequestFailed) as caught:
        await product_search.search_products(factory, client, "Кава")
    assert caught.value.kind is OpenAIErrorKind.TIMEOUT
    factory.begin.assert_not_called()
