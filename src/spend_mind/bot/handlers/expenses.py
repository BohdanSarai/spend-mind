import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from io import BytesIO
from typing import cast

from aiogram import Bot, F, Router
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, Message
from pydantic import ValidationError

from spend_mind.bot.backend import (
    BackendClient,
    ExpenseAction,
    ExpenseRequestError,
    ExpenseRequestFailed,
)
from spend_mind.bot.expense_preview import (
    EXPENSE_CALLBACK_PREFIX,
    expense_keyboard,
    expense_preview,
    split_message,
)
from spend_mind.schemas.expense_analytics_chat import ExpenseAnalyticsQuestion
from spend_mind.schemas.expense_extraction import (
    ExpenseClarification,
    ExpenseRecognized,
)
from spend_mind.schemas.text_message import TextAnalyticsResult, TextExpenseResult

MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_TEXT_LENGTH = 4000
BUSY_REPLY = "Зачекайте, попередній запит ще обробляється."
ERROR_REPLIES = {
    ExpenseRequestError.UNAVAILABLE: "Сервіс тимчасово недоступний. Спробуйте пізніше.",
    ExpenseRequestError.NOT_REGISTERED: "Спочатку підготуйте профіль командою /start.",
    ExpenseRequestError.NOT_FOUND: "Витрату вже не знайдено.",
    ExpenseRequestError.CONFLICT: "Витрата вже має інший статус.",
    ExpenseRequestError.INVALID_INPUT: "Не вдалося обробити запит. Перевірте дані й спробуйте ще раз.",
    ExpenseRequestError.IMAGE_TOO_LARGE: "Фото завелике. Надішліть фото до 10 МіБ.",
    ExpenseRequestError.INVALID_IMAGE: "Не вдалося прочитати фото. Надішліть інше зображення.",
    ExpenseRequestError.RATE_UNAVAILABLE: "Курс валюти тимчасово недоступний. Спробуйте підтвердити пізніше.",
}


class PhotoTooLarge(Exception):
    pass


class BoundedPhotoBuffer(BytesIO):
    def write(self, data: bytes) -> int:
        if self.tell() + len(data) > MAX_PHOTO_BYTES:
            raise PhotoTooLarge
        return super().write(data)


@asynccontextmanager
async def claim_user(
    active_users: set[int], telegram_user_id: int
) -> AsyncIterator[bool]:
    if telegram_user_id in active_users:
        yield False
        return
    active_users.add(telegram_user_id)
    try:
        yield True
    finally:
        active_users.remove(telegram_user_id)


async def send_recognition(
    message: Message, result: ExpenseRecognized | ExpenseClarification
) -> None:
    if isinstance(result, ExpenseClarification):
        clarification = (
            f"{result.question}\nНадішліть повний опис витрати або чіткіше фото."
        )
        for part in split_message(clarification):
            await message.answer(part)
        return
    parts = expense_preview(result.expense)
    for part in parts[:-1]:
        await message.answer(part)
    await message.answer(parts[-1], reply_markup=expense_keyboard(result.expense.id))


async def send_recognition_error(message: Message, error: ExpenseRequestFailed) -> None:
    if error.kind == ExpenseRequestError.TIMEOUT:
        await message.answer(
            "Обробка не завершилася вчасно. Результат невідомий: витрата могла зберегтися."
        )
    else:
        await message.answer(ERROR_REPLIES[error.kind])


async def process_text_message(
    message: Message, backend: BackendClient, active_users: set[int]
) -> None:
    sender, text = message.from_user, message.text
    if sender is None or not text or not text.strip() or text.lstrip().startswith("/"):
        return
    if len(text) > MAX_TEXT_LENGTH:
        await message.answer("Опишіть витрату в повідомленні до 4000 символів.")
        return
    async with claim_user(active_users, sender.id) as claimed:
        if not claimed:
            await message.answer(BUSY_REPLY)
            return
        try:
            result = await backend.process_text(sender.id, text)
        except ExpenseRequestFailed as exc:
            await send_recognition_error(message, exc)
            return
        if isinstance(result, TextExpenseResult):
            await send_recognition(message, result.result)
            return
        reply = (
            result.result.answer
            if isinstance(result, TextAnalyticsResult)
            else result.answer
        )
        for part in split_message(reply):
            await message.answer(part, parse_mode=None)


async def recognize_photo_message(
    message: Message, bot: Bot, backend: BackendClient, active_users: set[int]
) -> None:
    sender, photos = message.from_user, message.photo
    if sender is None or not photos or (message.caption or "").lstrip().startswith("/"):
        return
    available = [
        photo
        for photo in photos
        if photo.file_size is None or photo.file_size <= MAX_PHOTO_BYTES
    ]
    if not available:
        await message.answer(ERROR_REPLIES[ExpenseRequestError.IMAGE_TOO_LARGE])
        return
    photo = max(available, key=lambda item: item.width * item.height)
    async with claim_user(active_users, sender.id) as claimed:
        if not claimed:
            await message.answer(BUSY_REPLY)
            return
        try:
            with BoundedPhotoBuffer() as buffer:
                await bot.download(photo, destination=buffer)
                result = await backend.recognize_image(sender.id, buffer.getvalue())
        except PhotoTooLarge:
            await message.answer(ERROR_REPLIES[ExpenseRequestError.IMAGE_TOO_LARGE])
            return
        except (TelegramAPIError, TimeoutError):
            await message.answer("Не вдалося завантажити фото. Надішліть його ще раз.")
            return
        except ExpenseRequestFailed as exc:
            await send_recognition_error(message, exc)
            return
        await send_recognition(message, result)


async def remove_expense_buttons(message: Message) -> None:
    try:
        await message.edit_reply_markup(reply_markup=None)
    except TelegramBadRequest:
        # The original message may already have been changed or removed.
        pass


async def transition_callback(
    callback: CallbackQuery, backend: BackendClient, active_users: set[int]
) -> None:
    message = callback.message
    if not isinstance(message, Message) or message.chat.type != ChatType.PRIVATE:
        await callback.answer()
        return
    match = re.fullmatch(
        r"expense:(confirm|reject):([1-9][0-9]{0,9})", callback.data or ""
    )
    if match is None or int(match[2]) > 2**31 - 1:
        await callback.answer("Недійсна кнопка.", show_alert=True)
        return
    action = cast(ExpenseAction, match[1])
    async with claim_user(active_users, callback.from_user.id) as claimed:
        if not claimed:
            await callback.answer(BUSY_REPLY)
            return
        await callback.answer()
        try:
            await backend.transition_expense(
                callback.from_user.id, int(match[2]), action
            )
        except ExpenseRequestFailed as exc:
            if exc.kind in (
                ExpenseRequestError.NOT_FOUND,
                ExpenseRequestError.CONFLICT,
            ):
                await remove_expense_buttons(message)
            reply = (
                "Результат дії невідомий. Спробуйте натиснути кнопку ще раз."
                if exc.kind == ExpenseRequestError.TIMEOUT
                else ERROR_REPLIES[exc.kind]
            )
            await message.answer(reply)
            return
        await remove_expense_buttons(message)
        await message.answer(
            "Витрату підтверджено." if action == "confirm" else "Витрату відхилено."
        )


async def ask_expenses(
    message: Message,
    command: CommandObject,
    backend: BackendClient,
    active_users: set[int],
) -> None:
    sender = message.from_user
    if sender is None:
        return
    question = (command.args or "").strip()
    if not question:
        await message.answer(
            "Напишіть запитання після команди. Наприклад, /ask Скільки я витратив цього місяця?"
        )
        return
    try:
        payload = ExpenseAnalyticsQuestion(question=question)
    except ValidationError:
        await message.answer("Скоротіть запитання до 2000 символів.")
        return
    async with claim_user(active_users, sender.id) as claimed:
        if not claimed:
            await message.answer(BUSY_REPLY)
            return
        try:
            result = await backend.ask_expenses(sender.id, payload)
        except ExpenseRequestFailed as exc:
            reply = (
                "Аналітика не завершилася вчасно. Спробуйте повторити запит."
                if exc.kind == ExpenseRequestError.TIMEOUT
                else ERROR_REPLIES[exc.kind]
            )
            await message.answer(reply)
            return
        for part in split_message(result.answer):
            await message.answer(part, parse_mode=None)


def create_expense_router() -> Router:
    router = Router(name="expenses")
    router.message.filter(F.chat.type == ChatType.PRIVATE, F.from_user)
    router.message.register(ask_expenses, Command("ask"))
    router.message.register(recognize_photo_message, F.photo)
    router.message.register(process_text_message, F.text)
    router.callback_query.register(
        transition_callback, F.data.startswith(EXPENSE_CALLBACK_PREFIX)
    )
    return router
