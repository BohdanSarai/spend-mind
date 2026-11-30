from sqlalchemy import Select, exists, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from spend_mind.models import Expense, ExpenseItem
from spend_mind.models.expense import ExpenseSource, ExpenseStatus


def confirmed_catalogue_expense(expense_id: int, user_id: int) -> Select[tuple[int]]:
    return select(Expense.id).where(
        Expense.id == expense_id,
        Expense.user_id == user_id,
        Expense.status == ExpenseStatus.CONFIRMED,
        Expense.source.in_((ExpenseSource.TEXT, ExpenseSource.IMAGE)),
    )


async def list_unlinked_catalogue_items(
    session: AsyncSession, expense_id: int, user_id: int, limit: int
) -> list[tuple[int, str, str]]:
    rows = await session.execute(
        select(ExpenseItem.id, ExpenseItem.name, ExpenseItem.catalogue_name)
        .where(
            ExpenseItem.expense_id.in_(
                confirmed_catalogue_expense(expense_id, user_id)
            ),
            ExpenseItem.product_id.is_(None),
            ExpenseItem.catalogue_name.is_not(None),
        )
        .order_by(ExpenseItem.id)
        .limit(limit)
    )
    return [
        (item_id, name, label) for item_id, name, label in rows if label is not None
    ]


async def link_catalogue_product(
    session: AsyncSession,
    expense_id: int,
    user_id: int,
    item_id: int,
    label: str,
    product_id: int,
) -> None:
    await session.execute(
        update(ExpenseItem)
        .where(
            ExpenseItem.id == item_id,
            ExpenseItem.expense_id.in_(
                confirmed_catalogue_expense(expense_id, user_id)
            ),
            ExpenseItem.product_id.is_(None),
            ExpenseItem.catalogue_name == label,
        )
        .values(product_id=product_id)
    )


async def category_is_in_use(session: AsyncSession, category_id: int) -> bool:
    statement = select(exists().where(ExpenseItem.category_id == category_id))
    return bool(await session.scalar(statement))


async def move_category_items(
    session: AsyncSession, user_id: int, category_id: int, target_id: int | None
) -> None:
    statement = (
        update(ExpenseItem)
        .where(
            ExpenseItem.category_id == category_id,
            ExpenseItem.expense_id.in_(
                select(Expense.id).where(Expense.user_id == user_id)
            ),
        )
        .values(category_id=target_id)
    )
    await session.execute(statement)
