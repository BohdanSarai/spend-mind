import asyncio
import os
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import URL, delete, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from spend_mind.integrations.openai import OpenAIErrorKind, OpenAIRequestFailed
from spend_mind.models import Product, ProductType
from spend_mind.repositories.product import (
    ProductMatch,
    find_product_by_name,
    get_or_create_product,
    search_nearest_products,
)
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
async def test_product_exact_names_preserve_identity(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    async with sessions() as session:
        kind = ProductType(name=f"Product exact {uuid4().hex}")
        session.add(kind)
        await session.flush()
        name = "  МОЛОКО\tЯготинське\u00a02,5%\u202f500 мл, пляшка  "
        product = await get_or_create_product(session, name, kind.id)
        assert product.name == name
        assert product.normalized_name == "молоко яготинське 2.5% 500 мл, пляшка"
        assert (
            await find_product_by_name(session, "молоко ЯГОТИНСЬКЕ 2.5% 500 мл, пляшка")
            is product
        )
        for distinct_name in (
            "молоко Галичина 2.5% 500 мл, пляшка",
            "молоко Яготинське 3.2% 500 мл, пляшка",
            "молоко Яготинське 2.5% 1 л, пляшка",
            "молоко Яготинське 2.5% 500 мл, пакет",
        ):
            assert await find_product_by_name(session, distinct_name) is None
            distinct = await get_or_create_product(session, distinct_name, kind.id)
            assert distinct.id != product.id

        with pytest.raises(
            IntegrityError, match="ck_products_normalized_name_nonempty"
        ):
            async with session.begin_nested():
                await get_or_create_product(session, " \t\u00a0", kind.id)
        with pytest.raises(
            IntegrityError, match="fk_products_product_type_id_product_types"
        ):
            async with session.begin_nested():
                await get_or_create_product(session, f"Missing type {uuid4().hex}", -1)


@pytest.mark.asyncio
async def test_concurrent_exact_product_creation_keeps_winner_fields(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    tag = uuid4().hex
    original_name = f"МОЛОКО {tag} 2,5%"
    original_vector = vector(1)
    async with sessions.begin() as session:
        first_type, second_type = (
            ProductType(name=f"{tag} first"),
            ProductType(name=f"{tag} second"),
        )
        session.add_all([first_type, second_type])
        await session.flush()
        first_type_id, second_type_id = first_type.id, second_type.id

    try:
        competitor_pid: asyncio.Future[int] = asyncio.get_running_loop().create_future()

        async def compete() -> int:
            async with sessions.begin() as session:
                competitor_pid.set_result(
                    await session.scalar(text("SELECT pg_backend_pid()"))
                )
                product = await get_or_create_product(
                    session, f"молоко  {tag}  2.5%", second_type_id
                )
                assert product.name == original_name
                assert product.product_type_id == first_type_id
                assert list(product.embedding) == original_vector
                return product.id

        async with asyncio.TaskGroup() as tasks, sessions.begin() as session:
            first = await get_or_create_product(session, original_name, first_type_id)
            first_id = first.id
            first.embedding = original_vector
            await session.flush()
            task = tasks.create_task(compete())
            async with asyncio.timeout(3):
                pid = await competitor_pid
                while not await session.scalar(
                    text("SELECT cardinality(pg_blocking_pids(:pid)) > 0"),
                    {"pid": pid},
                ):
                    await asyncio.sleep(0.01)
        assert task.result() == first_id
        async with sessions() as session:
            ids = await session.scalars(
                select(Product.id).where(
                    Product.product_type_id.in_([first_type_id, second_type_id])
                )
            )
            assert ids.all() == [first_id]
    finally:
        async with sessions.begin() as session:
            type_ids = [first_type_id, second_type_id]
            await session.execute(
                delete(Product).where(Product.product_type_id.in_(type_ids))
            )
            await session.execute(
                delete(ProductType).where(ProductType.id.in_(type_ids))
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
