import re
from base64 import urlsafe_b64decode
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BytesIO
from secrets import token_urlsafe
from time import monotonic

from aiogram import Bot, F, Router
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandObject
from aiogram.fsm.context import FSMContext
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from pydantic import ValidationError

from spend_mind.bot.backend import (
    BackendClient,
    ExpenseRequestError,
    ExpenseRequestFailed,
)
from spend_mind.bot.expense_preview import (
    EXPENSE_CALLBACK_PREFIX,
    expense_edit_cancel_keyboard,
    expense_keyboard,
    expense_preview,
    split_message,
)
from spend_mind.schemas.expense import ExpenseDetail
from spend_mind.schemas.expense_analytics_chat import ExpenseAnalyticsQuestion
from spend_mind.schemas.expense_extraction import (
    ExpenseClarification,
    ExpenseRecognized,
)
from spend_mind.schemas.text_message import TextAnalyticsResult, TextExpenseResult

MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_TEXT_LENGTH = 4000
CLEAR_CONFIRMATION_SECONDS = 120
CLEAR_CALLBACK_PREFIX = "clear_expenses:"
CLEAR_EXPIRED_REPLY = "Підтвердження більше не діє. Надішліть /clear_expenses ще раз."
BUSY_REPLY = "Зачекайте, попередній запит ще обробляється."
ERROR_REPLIES = {
    ExpenseRequestError.UNAVAILABLE: "Сервіс тимчасово недоступний. Спробуйте пізніше.",
    ExpenseRequestError.NOT_REGISTERED: "Спочатку підготуйте профіль командою /start.",
    ExpenseRequestError.NOT_FOUND: "Витрату вже не знайдено.",
    ExpenseRequestError.CONFLICT: "Витрата вже має інший статус.",
    ExpenseRequestError.STALE: "Чернетка змінилася. Перегляньте актуальну версію.",
    ExpenseRequestError.EDIT_CLARIFICATION: "Уточніть, яку позицію або поле змінити й на яке значення.",
    ExpenseRequestError.INVALID_INPUT: "Не вдалося обробити запит. Перевірте дані й спробуйте ще раз.",
    ExpenseRequestError.IMAGE_TOO_LARGE: "Фото завелике. Надішліть фото до 10 МіБ.",
    ExpenseRequestError.INVALID_IMAGE: "Не вдалося прочитати фото. Надішліть інше зображення.",
    ExpenseRequestError.RATE_UNAVAILABLE: "Курс валюти тимчасово недоступний. Спробуйте підтвердити пізніше.",
}


class PhotoTooLarge(Exception):
    pass


@dataclass(frozen=True, slots=True)
class ClearConfirmation:
    user_id: int
    token: str
    tag: str
    expires_at: float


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
    message: Message,
    result: ExpenseRecognized | ExpenseClarification,
    backend: BackendClient,
) -> None:
    if isinstance(result, ExpenseClarification):
        clarification = (
            f"{result.question}\nНадішліть повний опис витрати або чіткіше фото."
        )
        for part in split_message(clarification):
            await message.answer(part)
        return
    if message.from_user is not None:
        await refresh_preview(message, backend, message.from_user.id, result.expense.id)


async def send_preview(message: Message, detail: ExpenseDetail, tag: str) -> None:
    parts = expense_preview(detail)
    keyboard = expense_keyboard(detail.id, tag) if detail.status == "pending" else None
    for part in parts[:-1]:
        await message.answer(part)
    await message.answer(parts[-1], reply_markup=keyboard)


async def refresh_preview(
    message: Message, backend: BackendClient, user_id: int, expense_id: int
) -> None:
    try:
        detail, tag = await backend.get_expense(user_id, expense_id)
    except ExpenseRequestFailed as exc:
        await message.answer(
            ERROR_REPLIES.get(exc.kind, ERROR_REPLIES[ExpenseRequestError.UNAVAILABLE])
        )
        return
    if detail.status == "pending":
        await send_preview(message, detail, tag)
    else:
        await message.answer(ERROR_REPLIES[ExpenseRequestError.CONFLICT])


async def send_recognition_error(message: Message, error: ExpenseRequestFailed) -> None:
    if error.kind == ExpenseRequestError.TIMEOUT:
        await message.answer(
            "Обробка не завершилася вчасно. Результат невідомий: витрата могла зберегтися."
        )
    else:
        await message.answer(ERROR_REPLIES[error.kind])


async def process_text_message(
    message: Message, backend: BackendClient, active_users: set[int], state: FSMContext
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
        edit = await state.get_data()
        if "expense_edit_id" in edit:
            await apply_edit(
                message,
                backend,
                sender.id,
                text,
                state,
                edit["expense_edit_id"],
                edit["expense_edit_etag"],
            )
            return
        try:
            result = await backend.process_text(sender.id, text)
        except ExpenseRequestFailed as exc:
            await send_recognition_error(message, exc)
            return
        if isinstance(result, TextExpenseResult):
            await send_recognition(message, result.result, backend)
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
        await send_recognition(message, result, backend)


async def remove_expense_buttons(message: Message) -> None:
    try:
        await message.edit_reply_markup(reply_markup=None)
    except TelegramBadRequest:
        # The original message may already have been changed or removed.
        pass


async def transition_callback(
    callback: CallbackQuery,
    backend: BackendClient,
    active_users: set[int],
    state: FSMContext,
) -> None:
    message = callback.message
    if not isinstance(message, Message) or message.chat.type != ChatType.PRIVATE:
        await callback.answer()
        return
    match = re.fullmatch(
        r"expense:(?:(c|e|r|x):([1-9][0-9]{0,9}):([A-Za-z0-9_-]{43})|(confirm|reject):([1-9][0-9]{0,9}))",
        callback.data or "",
    )
    expense_id = int(match[2] or match[5]) if match else 0
    if match is None or expense_id > 2**31 - 1:
        await callback.answer("Недійсна кнопка.", show_alert=True)
        return
    action = match[1] or match[4]
    user_id = callback.from_user.id
    async with claim_user(active_users, callback.from_user.id) as claimed:
        if not claimed:
            await callback.answer(BUSY_REPLY)
            return
        await callback.answer()
        if action in {"confirm", "reject"}:
            await remove_expense_buttons(message)
            await message.answer(ERROR_REPLIES[ExpenseRequestError.STALE])
            await refresh_preview(message, backend, user_id, expense_id)
            return
        tag = f'"{urlsafe_b64decode(match[3] + "=").hex()}"'
        if action == "e":
            await begin_edit(message, backend, user_id, expense_id, tag, state)
            return
        if action == "x":
            edit = await state.get_data()
            if (
                edit.get("expense_edit_id") != expense_id
                or edit.get("expense_edit_etag") != tag
            ):
                await message.answer("Це редагування вже не активне.")
                return
            await state.clear()
            await remove_expense_buttons(message)
            await message.answer("Редагування скасовано.")
            return
        try:
            if action == "c":
                await backend.transition_expense(
                    user_id, expense_id, "confirm", if_match=tag
                )
            else:
                await backend.discard_expense(user_id, expense_id, tag)
        except ExpenseRequestFailed as exc:
            if exc.kind in (
                ExpenseRequestError.NOT_FOUND,
                ExpenseRequestError.CONFLICT,
                ExpenseRequestError.STALE,
            ):
                if (await state.get_data()).get("expense_edit_id") == expense_id:
                    await state.clear()
                await remove_expense_buttons(message)
            reply = (
                "Результат дії невідомий. Спробуйте натиснути кнопку ще раз."
                if exc.kind == ExpenseRequestError.TIMEOUT
                else ERROR_REPLIES[exc.kind]
            )
            await message.answer(reply)
            if exc.kind == ExpenseRequestError.STALE:
                await refresh_preview(message, backend, user_id, expense_id)
            return
        if (await state.get_data()).get("expense_edit_id") == expense_id:
            await state.clear()
        await remove_expense_buttons(message)
        await message.answer(
            "Витрату підтверджено." if action == "c" else "Чернетку витрати видалено."
        )


async def begin_edit(
    message: Message,
    backend: BackendClient,
    user_id: int,
    expense_id: int,
    preview_tag: str | None,
    state: FSMContext,
) -> None:
    try:
        detail, tag = await backend.get_expense(user_id, expense_id)
    except ExpenseRequestFailed as exc:
        await message.answer(
            ERROR_REPLIES.get(exc.kind, ERROR_REPLIES[ExpenseRequestError.UNAVAILABLE])
        )
        return
    if detail.status != "pending":
        await message.answer(ERROR_REPLIES[ExpenseRequestError.CONFLICT])
    elif tag != preview_tag:
        await message.answer(ERROR_REPLIES[ExpenseRequestError.STALE])
        await send_preview(message, detail, tag)
    else:
        await state.set_data({"expense_edit_id": expense_id, "expense_edit_etag": tag})
        await message.answer(
            "Напишіть, що виправити у витраті.",
            reply_markup=expense_edit_cancel_keyboard(expense_id, tag),
        )


async def apply_edit(
    message: Message,
    backend: BackendClient,
    user_id: int,
    text: str,
    state: FSMContext,
    expense_id: int,
    tag: str,
) -> None:
    try:
        detail, new_tag = await backend.edit_expense(user_id, expense_id, tag, text)
    except ExpenseRequestFailed as exc:
        if exc.kind in {
            ExpenseRequestError.STALE,
            ExpenseRequestError.CONFLICT,
            ExpenseRequestError.NOT_FOUND,
            ExpenseRequestError.TIMEOUT,
        }:
            await state.clear()
        if exc.kind == ExpenseRequestError.TIMEOUT:
            await message.answer(
                "Редагування не завершилося вчасно. Перевірте актуальну чернетку."
            )
        else:
            await message.answer(ERROR_REPLIES[exc.kind])
        if exc.kind in {ExpenseRequestError.STALE, ExpenseRequestError.TIMEOUT}:
            await refresh_preview(message, backend, user_id, expense_id)
        return
    await state.clear()
    await send_preview(message, detail, new_tag)


async def cancel_edit(
    message: Message, state: FSMContext, active_users: set[int]
) -> None:
    sender = message.from_user
    if sender is None:
        return
    async with claim_user(active_users, sender.id) as claimed:
        if not claimed:
            await message.answer(BUSY_REPLY)
        elif "expense_edit_id" in await state.get_data():
            await state.clear()
            await message.answer("Редагування скасовано.")
        else:
            await message.answer("Немає активного редагування.")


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


async def request_expense_clear(
    message: Message, backend: BackendClient, active_users: set[int], state: FSMContext
) -> None:
    sender = message.from_user
    if sender is None:
        return
    async with claim_user(active_users, sender.id) as claimed:
        if not claimed:
            await message.answer(BUSY_REPLY)
            return
        await state.update_data(expense_clear=None)
        try:
            count, tag = await backend.preview_expense_clear(sender.id)
        except ExpenseRequestFailed as exc:
            await message.answer(
                ERROR_REPLIES.get(
                    exc.kind, ERROR_REPLIES[ExpenseRequestError.UNAVAILABLE]
                )
            )
            return
        if count == 0:
            await message.answer("Немає витрат для видалення.")
            return
        confirmation = ClearConfirmation(
            sender.id, token_urlsafe(16), tag, monotonic() + CLEAR_CONFIRMATION_SECONDS
        )
        await state.update_data(expense_clear=confirmation)
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="Видалити всі витрати",
                        callback_data=f"{CLEAR_CALLBACK_PREFIX}d:{confirmation.token}",
                    ),
                    InlineKeyboardButton(
                        text="Скасувати",
                        callback_data=f"{CLEAR_CALLBACK_PREFIX}c:{confirmation.token}",
                    ),
                ]
            ]
        )
        await message.answer(
            f"Буде видалено витрат — {count}. Дію неможливо скасувати. Підтвердження діє 120 секунд.",
            reply_markup=keyboard,
        )


async def expense_clear_callback(
    callback: CallbackQuery,
    backend: BackendClient,
    active_users: set[int],
    state: FSMContext,
) -> None:
    message = callback.message
    if not isinstance(message, Message) or message.chat.type != ChatType.PRIVATE:
        await callback.answer()
        return
    match = re.fullmatch(
        r"clear_expenses:([dc]):([A-Za-z0-9_-]{22})", callback.data or ""
    )
    user_id = callback.from_user.id
    async with claim_user(active_users, user_id) as claimed:
        if not claimed:
            await callback.answer(BUSY_REPLY)
            return
        confirmation = (await state.get_data()).get("expense_clear")
        if (
            match is None
            or not isinstance(confirmation, ClearConfirmation)
            or confirmation.user_id != user_id
            or confirmation.token != match[2]
        ):
            await callback.answer(CLEAR_EXPIRED_REPLY, show_alert=True)
            return
        await state.update_data(expense_clear=None)
        if monotonic() >= confirmation.expires_at:
            await callback.answer(CLEAR_EXPIRED_REPLY, show_alert=True)
            await remove_expense_buttons(message)
            return
        await callback.answer()
        await remove_expense_buttons(message)
        if match[1] == "c":
            await message.answer("Видалення скасовано.")
            return
        try:
            count = await backend.clear_expenses(user_id, confirmation.tag)
        except ExpenseRequestFailed as exc:
            if exc.kind == ExpenseRequestError.STALE:
                reply = "Список витрат змінився. Надішліть /clear_expenses ще раз."
            elif exc.kind == ExpenseRequestError.TIMEOUT:
                reply = "Результат видалення невідомий. Надішліть /clear_expenses, щоб перевірити."
            else:
                reply = ERROR_REPLIES[exc.kind]
            await message.answer(reply)
            return
        await state.clear()
        await message.answer(f"Видалено витрат — {count}.")


def create_expense_router() -> Router:
    router = Router(name="expenses")
    router.message.filter(F.chat.type == ChatType.PRIVATE, F.from_user)
    router.message.register(ask_expenses, Command("ask"))
    router.message.register(cancel_edit, Command("cancel"))
    router.message.register(request_expense_clear, Command("clear_expenses"))
    router.message.register(recognize_photo_message, F.photo)
    router.message.register(process_text_message, F.text)
    router.callback_query.register(
        transition_callback, F.data.startswith(EXPENSE_CALLBACK_PREFIX)
    )
    router.callback_query.register(
        expense_clear_callback, F.data.startswith(CLEAR_CALLBACK_PREFIX)
    )
    return router
