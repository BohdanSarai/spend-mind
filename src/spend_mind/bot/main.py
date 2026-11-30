import httpx
from aiogram import Bot, Dispatcher

from spend_mind.bot.backend import BackendClient
from spend_mind.bot.config import BotSettings
from spend_mind.bot.handlers.expenses import create_expense_router
from spend_mind.bot.handlers.start import create_start_router


async def run_bot(settings: BotSettings) -> None:
    dispatcher = Dispatcher()
    dispatcher.include_router(create_start_router())
    dispatcher.include_router(create_expense_router())
    async with (
        httpx.AsyncClient(
            base_url=str(settings.bot_backend_url),
            timeout=settings.bot_backend_timeout_seconds,
        ) as client,
        Bot(token=settings.telegram_bot_token.get_secret_value()) as bot,
    ):
        await dispatcher.start_polling(
            bot,
            backend=BackendClient(
                client,
                settings.internal_api_token,
                ai_timeout_seconds=settings.bot_ai_timeout_seconds,
                text_processing_timeout_seconds=settings.bot_text_processing_timeout_seconds,
            ),
            active_users=set(),
            allowed_updates=dispatcher.resolve_used_update_types(),
            close_bot_session=False,
            handle_as_tasks=True,
            tasks_concurrency_limit=16,
            tasks_shutdown_timeout=max(
                settings.bot_ai_timeout_seconds,
                settings.bot_text_processing_timeout_seconds,
            ),
        )
