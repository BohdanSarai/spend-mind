import asyncio
import logging

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from spend_mind.integrations.openai import OpenAIRequestFailed, OpenAIResponses
from spend_mind.repositories import expense_item
from spend_mind.services.catalogue_name import validated_catalogue_name
from spend_mind.services.product_catalog import catalogue_product

logger = logging.getLogger(__name__)
EXPENSE_TIMEOUT_SECONDS = 45
ITEM_TIMEOUT_SECONDS = 35
ITEM_LIMIT = 10


async def catalogue_confirmed_expense(
    session_factory: async_sessionmaker[AsyncSession],
    client: OpenAIResponses,
    expense_id: int,
    user_id: int,
) -> None:
    try:
        async with asyncio.timeout(EXPENSE_TIMEOUT_SECONDS):
            async with session_factory.begin() as session:
                items = await expense_item.list_unlinked_catalogue_items(
                    session, expense_id, user_id, ITEM_LIMIT
                )
            for item_id, original, stored_label in items:
                label = validated_catalogue_name(stored_label, original)
                if label is None:
                    continue
                try:
                    async with asyncio.timeout(ITEM_TIMEOUT_SECONDS):
                        result = await catalogue_product(session_factory, client, label)
                        async with session_factory.begin() as session:
                            await expense_item.link_catalogue_product(
                                session,
                                expense_id,
                                user_id,
                                item_id,
                                stored_label,
                                result.product_id,
                            )
                except OpenAIRequestFailed as exc:
                    logger.warning("Expense catalogue item failed: %s", exc.kind.value)
                except (TimeoutError, SQLAlchemyError, RuntimeError, ValueError) as exc:
                    logger.warning(
                        "Expense catalogue item failed: %s", type(exc).__name__
                    )
    except Exception as exc:  # noqa: BLE001 - response has already been sent
        logger.warning("Expense catalogue job failed: %s", type(exc).__name__)
