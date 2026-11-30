from aiogram import F, Router
from aiogram.enums import ChatType
from aiogram.filters import CommandStart
from aiogram.types import Message

from spend_mind.bot.backend import BackendClient, BackendRegistrationFailed


async def start(message: Message, backend: BackendClient) -> None:
    sender = message.from_user
    if sender is None:
        return
    try:
        created = await backend.register_user(sender.id)
    except BackendRegistrationFailed:
        await message.answer(
            "Не вдалося підготувати профіль. Спробуйте /start пізніше."
        )
        return

    greeting = (
        "Вітаю у SpendMind! Ваш профіль і стандартні категорії готові."
        if created
        else "Ваш профіль SpendMind уже готовий."
    )
    await message.answer(
        f"{greeting}\n\n"
        "Надсилайте витрати та запитання щодо витрат звичайним текстом — "
        "команди не потрібні.\n\n"
        "Щоб видалити всі власні витрати, надішліть /clear_expenses "
        "і підтвердьте дію."
    )


def create_start_router() -> Router:
    router = Router(name="start")
    router.message.register(
        start, CommandStart(), F.chat.type == ChatType.PRIVATE, F.from_user
    )
    return router
