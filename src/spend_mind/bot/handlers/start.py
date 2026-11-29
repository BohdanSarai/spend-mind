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

    if created:
        await message.answer(
            "Вітаю у SpendMind! Ваш профіль і стандартні категорії готові."
        )
    else:
        await message.answer("Ваш профіль SpendMind уже готовий.")


def create_start_router() -> Router:
    router = Router(name="start")
    router.message.register(
        start, CommandStart(), F.chat.type == ChatType.PRIVATE, F.from_user
    )
    return router
