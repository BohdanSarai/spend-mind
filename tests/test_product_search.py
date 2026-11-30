import asyncio
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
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
from spend_mind.schemas.product_catalog import ProductCatalogDecision
from spend_mind.services import product_catalog, product_search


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
@pytest.mark.parametrize("name", ["", "  \t\u00a0\u202f"])
async def test_product_type_rejects_empty_normalized_name(
    sessions: async_sessionmaker[AsyncSession], name: str
) -> None:
    async with sessions() as session:
        session.add(ProductType(name=name))
        with pytest.raises(
            IntegrityError, match="ck_product_types_normalized_name_nonempty"
        ):
            await session.flush()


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


@pytest_asyncio.fixture
async def catalog_tag(sessions: async_sessionmaker[AsyncSession]) -> AsyncIterator[str]:
    tag = uuid4().hex
    try:
        yield tag
    finally:
        async with sessions.begin() as session:
            await session.execute(delete(Product).where(Product.name.icontains(tag)))
            await session.execute(
                delete(ProductType).where(ProductType.name.icontains(tag))
            )


@pytest.mark.asyncio
async def test_catalogue_preserves_original_and_reuses_normalized_type(
    sessions: async_sessionmaker[AsyncSession], catalog_tag: str
) -> None:
    original = f"  Кефір {catalog_tag} 2,5%  "
    type_name = f"Молочні продукти {catalog_tag}"
    async with sessions.begin() as session:
        kind = ProductType(name=type_name)
        session.add(kind)
        await session.flush()
        type_id = kind.id

    factory = Mock(wraps=sessions)
    active = False

    @asynccontextmanager
    async def begin() -> AsyncIterator[AsyncSession]:
        nonlocal active
        async with sessions.begin() as session:
            active = True
            try:
                yield session
            finally:
                active = False

    async def embed(name: str) -> list[float]:
        assert not active
        assert name == original
        return vector(1)

    async def decide(input_text: str, **kwargs: object) -> ProductCatalogDecision:
        assert not active
        assert kwargs["schema"] is ProductCatalogDecision
        payload = json.loads(input_text)
        assert payload["product_name"] == original
        assert {"id": type_id, "name": type_name} in payload["product_types"]
        return ProductCatalogDecision(
            candidate_id=None, product_type_id=None, new_type_name=type_name.upper()
        )

    factory.begin.side_effect = begin
    client = Mock(
        create_embedding=AsyncMock(side_effect=embed),
        create_structured_response=AsyncMock(side_effect=decide),
    )
    created = await product_catalog.catalogue_product(factory, client, original)
    exact = await product_catalog.catalogue_product(
        factory, client, original.strip().upper().replace(",", ".")
    )
    assert created.created and not exact.created
    assert created.product_id == exact.product_id
    client.create_embedding.assert_awaited_once()
    client.create_structured_response.assert_awaited_once()
    async with sessions() as session:
        result = await session.get(Product, created.product_id)
        assert result is not None
        assert result.name == original
        assert result.product_type_id == type_id
        assert list(result.embedding) == vector(1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selection", ["candidate", "different_fat", "unknown_type", "existing_type"]
)
async def test_catalogue_validates_ai_selections(
    sessions: async_sessionmaker[AsyncSession], catalog_tag: str, selection: str
) -> None:
    query = f"Молоко 900 мл 2,5% {catalog_tag}"
    async with sessions.begin() as session:
        kind = ProductType(name=f"Молочні {catalog_tag}")
        candidate = Product(
            name=f"Молоко 2.5% 900 мл {catalog_tag}",
            product_type=kind,
            embedding=vector(1),
        )
        different = Product(
            name=f"Молоко 3.2% 900 мл {catalog_tag}",
            product_type=kind,
            embedding=vector(1),
        )
        session.add_all([candidate, different])
        await session.flush()
        candidate_id, different_id, kind_id = candidate.id, different.id, kind.id

    async def decide(input_text: str, **kwargs: object) -> ProductCatalogDecision:
        ids = {entry["id"] for entry in json.loads(input_text)["candidates"]}
        assert candidate_id in ids
        assert different_id not in ids
        return ProductCatalogDecision(
            candidate_id={"candidate": candidate_id, "different_fat": different_id}.get(
                selection
            ),
            product_type_id={"unknown_type": -1, "existing_type": kind_id}.get(
                selection
            ),
            new_type_name=None,
        )

    client = Mock(
        create_embedding=AsyncMock(return_value=vector(1)),
        create_structured_response=AsyncMock(side_effect=decide),
    )
    if selection in {"different_fat", "unknown_type"}:
        with pytest.raises(OpenAIRequestFailed) as error:
            await product_catalog.catalogue_product(sessions, client, query)
        assert error.value.kind is OpenAIErrorKind.INVALID_OUTPUT
        async with sessions() as session:
            assert await find_product_by_name(session, query) is None
    else:
        result = await product_catalog.catalogue_product(sessions, client, query)
        assert result.created is (selection == "existing_type")
        if selection == "candidate":
            assert result.product_id == candidate_id
        else:
            async with sessions() as session:
                row = await session.get(Product, result.product_id)
                assert row is not None and row.product_type_id == kind_id


def test_numeric_characteristics_preserve_values_and_multiplicity() -> None:
    extract = product_catalog.numeric_characteristics
    assert extract("2 × 2,5% 900 мл") == extract("900 мл 2.5% × 2")
    assert extract("2 × 2 × 900 мл") != extract("2 × 900 мл")
    assert extract("900 мл 2,5%") != extract("900 мл 3,2%")


@pytest.mark.asyncio
async def test_catalogue_accepts_new_type_when_existing_type_is_unrelated(
    sessions: async_sessionmaker[AsyncSession], catalog_tag: str
) -> None:
    async with sessions.begin() as session:
        existing = ProductType(name=f"Молоко {catalog_tag}")
        session.add(existing)
        await session.flush()
        existing_id = existing.id

    new_name = f"Хлібобулочні вироби {catalog_tag}"

    async def decide(input_text: str, **kwargs: object) -> ProductCatalogDecision:
        assert existing_id in {
            entry["id"] for entry in json.loads(input_text)["product_types"]
        }
        return ProductCatalogDecision(
            candidate_id=None, product_type_id=None, new_type_name=new_name
        )

    client = Mock(
        create_embedding=AsyncMock(return_value=vector(1)),
        create_structured_response=AsyncMock(side_effect=decide),
    )
    result = await product_catalog.catalogue_product(
        sessions, client, f"Хліб житній {catalog_tag}"
    )
    assert result.created
    client.create_embedding.assert_awaited_once()
    client.create_structured_response.assert_awaited_once()
    async with sessions() as session:
        row = await session.get(Product, result.product_id)
        assert row is not None and row.product_type_id != existing_id
        kind = await session.get(ProductType, row.product_type_id)
        assert kind is not None and kind.name == new_name


@pytest.mark.asyncio
@pytest.mark.parametrize("same_product", [True, False])
async def test_catalogue_concurrent_inserts(
    sessions: async_sessionmaker[AsyncSession],
    catalog_tag: str,
    monkeypatch: pytest.MonkeyPatch,
    same_product: bool,
) -> None:
    barrier = asyncio.Barrier(2)
    if same_product:
        original_insert = product_catalog.product.insert_product_if_absent

        async def insert_together(*args: object, **kwargs: object) -> Product | None:
            await asyncio.wait_for(barrier.wait(), timeout=5)
            return await original_insert(*args, **kwargs)

        monkeypatch.setattr(
            product_catalog.product, "insert_product_if_absent", insert_together
        )
    else:
        original_type_insert = product_catalog.product_type.get_or_create_product_type

        async def insert_types_together(session: AsyncSession, name: str) -> int:
            await asyncio.wait_for(barrier.wait(), timeout=5)
            return await original_type_insert(session, name)

        monkeypatch.setattr(
            product_catalog.product_type,
            "get_or_create_product_type",
            insert_types_together,
        )

    def client(type_name: str) -> Mock:
        decision = ProductCatalogDecision(
            candidate_id=None, product_type_id=None, new_type_name=type_name
        )
        return Mock(
            create_embedding=AsyncMock(return_value=vector(1)),
            create_structured_response=AsyncMock(return_value=decision),
        )

    results = await asyncio.gather(
        product_catalog.catalogue_product(
            sessions, client(f"Молочні {catalog_tag}"), f"Молоко {catalog_tag}"
        ),
        product_catalog.catalogue_product(
            sessions,
            client(f"{'Інший тип' if same_product else 'МОЛОЧНІ'} {catalog_tag}"),
            f"{'МОЛОКО' if same_product else 'Кефір'} {catalog_tag}",
        ),
    )
    assert sum(result.created for result in results) == (1 if same_product else 2)
    assert (results[0].product_id == results[1].product_id) is same_product
    async with sessions() as session:
        types = (
            await session.scalars(
                select(ProductType.id).where(ProductType.name.icontains(catalog_tag))
            )
        ).all()
        assert len(types) == 1


@pytest.mark.asyncio
async def test_catalogue_rolls_back_type_when_product_insert_fails(
    sessions: async_sessionmaker[AsyncSession],
    catalog_tag: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = f"Молоко {catalog_tag}"
    type_name = f"Молочні {catalog_tag}"
    decision = ProductCatalogDecision(
        candidate_id=None, product_type_id=None, new_type_name=type_name
    )
    client = Mock(
        create_embedding=AsyncMock(return_value=vector(1)),
        create_structured_response=AsyncMock(return_value=decision),
    )
    monkeypatch.setattr(
        product_catalog.product,
        "insert_product_if_absent",
        AsyncMock(side_effect=RuntimeError("insert failed")),
    )
    with pytest.raises(RuntimeError, match="insert failed"):
        await product_catalog.catalogue_product(sessions, client, name)
    async with sessions() as session:
        assert await find_product_by_name(session, name) is None
        assert (
            await session.scalar(
                select(ProductType.id).where(ProductType.name == type_name)
            )
            is None
        )


@pytest.mark.asyncio
async def test_catalogue_ai_failure_leaves_no_writes(
    sessions: async_sessionmaker[AsyncSession], catalog_tag: str
) -> None:
    name = f"Молоко {catalog_tag}"
    client = Mock(
        create_embedding=AsyncMock(return_value=vector(1)),
        create_structured_response=AsyncMock(
            side_effect=OpenAIRequestFailed(OpenAIErrorKind.REFUSAL)
        ),
    )
    with pytest.raises(OpenAIRequestFailed) as error:
        await product_catalog.catalogue_product(sessions, client, name)
    assert error.value.kind is OpenAIErrorKind.REFUSAL
    async with sessions() as session:
        assert await find_product_by_name(session, name) is None
