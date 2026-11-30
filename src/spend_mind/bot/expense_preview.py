from base64 import urlsafe_b64encode
from decimal import Decimal

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from spend_mind.schemas.expense import ExpenseResponse

TELEGRAM_TEXT_LIMIT = 4096
EXPENSE_CALLBACK_PREFIX = "expense:"


def decimal_text(value: Decimal) -> str:
    return format(value.normalize(), "f").replace(".", ",")


def money_text(value: Decimal) -> str:
    return f"{value:.2f}".replace(".", ",")


def split_message(text: str) -> list[str]:
    """Split on line boundaries when possible and count UTF-16 code units."""
    parts: list[str] = []
    start = width = 0
    newline = -1
    for index, char in enumerate(text):
        char_width = 2 if ord(char) > 0xFFFF else 1
        if width + char_width > TELEGRAM_TEXT_LIMIT:
            stop = newline + 1 if newline >= start else index
            parts.append(text[start:stop].rstrip("\n") or text[start:stop])
            start = stop
            width = len(text[start:index].encode("utf-16-le")) // 2
            newline = -1
        width += char_width
        if char == "\n":
            newline = index
    if start < len(text):
        parts.append(text[start:])
    return parts


def expense_preview(expense: ExpenseResponse) -> list[str]:
    lines = [
        "Розпізнана витрата",
        f"Магазин: {expense.merchant or 'не вказано'}",
        f"Дата: {expense.expense_date:%d.%m.%Y %H:%M} (Київ)",
        "",
    ]
    for item in expense.items:
        unit = item.unit or "шт."
        lines.append(
            f"• {item.name} — {decimal_text(item.quantity)} {unit} | {money_text(item.amount)} {expense.currency}"
        )
    lines += ["", f"Разом: {money_text(expense.total_amount)} {expense.currency}"]
    return split_message("\n".join(lines))


def expense_keyboard(expense_id: int, etag: str) -> InlineKeyboardMarkup:
    version = urlsafe_b64encode(bytes.fromhex(etag.strip('"'))).decode().rstrip("=")
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Підтвердити",
                    callback_data=f"{EXPENSE_CALLBACK_PREFIX}c:{expense_id}:{version}",
                ),
                InlineKeyboardButton(
                    text="Відхилити",
                    callback_data=f"{EXPENSE_CALLBACK_PREFIX}r:{expense_id}:{version}",
                ),
                InlineKeyboardButton(
                    text="Редагувати",
                    callback_data=f"{EXPENSE_CALLBACK_PREFIX}e:{expense_id}:{version}",
                ),
            ]
        ]
    )


def expense_edit_cancel_keyboard(expense_id: int, etag: str) -> InlineKeyboardMarkup:
    version = urlsafe_b64encode(bytes.fromhex(etag.strip('"'))).decode().rstrip("=")
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Скасувати редагування",
                    callback_data=f"{EXPENSE_CALLBACK_PREFIX}x:{expense_id}:{version}",
                )
            ]
        ]
    )
