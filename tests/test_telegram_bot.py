import asyncio
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from aiogram import Bot, Dispatcher
from aiogram.enums import ChatType
from aiogram.types import Message, Update
from pydantic import SecretStr, ValidationError

from spend_mind.bot import main as bot_main
from spend_mind.bot.backend import BackendClient, BackendRegistrationFailed
from spend_mind.bot.config import BotSettings
from spend_mind.bot.handlers.start import create_start_router
from spend_mind.config import Settings

BOT_TOKEN = "123456:fake-telegram-token"
INTERNAL_TOKEN = "fake-internal-token"


def settings(**overrides: object) -> BotSettings:
    return BotSettings(
        _env_file=None,
        **(
            {"telegram_bot_token": BOT_TOKEN, "internal_api_token": INTERNAL_TOKEN}
            | overrides
        ),
    )


def test_bot_has_separate_timeout_for_future_ai_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "BOT_BACKEND_URL",
        "BOT_BACKEND_TIMEOUT_SECONDS",
        "BOT_AI_TIMEOUT_SECONDS",
        "BOT_TEXT_PROCESSING_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(name, raising=False)
    defaults = settings()
    assert defaults.bot_backend_timeout_seconds == 5
    assert defaults.bot_ai_timeout_seconds == 60
    assert defaults.bot_text_processing_timeout_seconds == 90
    monkeypatch.setenv("BOT_BACKEND_TIMEOUT_SECONDS", "3")
    monkeypatch.setenv("BOT_AI_TIMEOUT_SECONDS", "90")
    monkeypatch.setenv("BOT_TEXT_PROCESSING_TIMEOUT_SECONDS", "105")
    configured = settings()
    assert configured.bot_backend_timeout_seconds == 3
    assert configured.bot_ai_timeout_seconds == 90
    assert configured.bot_text_processing_timeout_seconds == 105
    assert BOT_TOKEN not in repr(configured)
    assert INTERNAL_TOKEN not in repr(configured)


def test_backend_rejects_misplaced_bot_token_without_disclosing_it() -> None:
    with pytest.raises(ValidationError) as caught:
        Settings(
            _env_file=None,
            postgres_db="test",
            postgres_user="test",
            postgres_password="unused",
            telegram_bot_token=BOT_TOKEN,
        )
    assert "telegram_bot_token" in str(caught.value)
    assert BOT_TOKEN not in str(caught.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "created"), [(200, False), (201, True)])
async def test_backend_registration_passes_the_same_telegram_identity(
    status: int, created: bool
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/internal/users/register"
        assert request.headers["Authorization"] == f"Bearer {INTERNAL_TOKEN}"
        assert request.headers["X-Telegram-User-Id"] == "123"
        assert json.loads(request.content) == {"telegram_user_id": 123}
        return httpx.Response(
            status,
            json={
                "id": 17,
                "telegram_user_id": 123,
                "created_at": "2026-11-30T00:00:00Z",
            },
        )

    async with httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(handle)
    ) as client:
        assert (
            await BackendClient(client, SecretStr(INTERNAL_TOKEN)).register_user(123)
            is created
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["timeout", "connection", "http", "invalid_body", "wrong_user"]
)
async def test_backend_registration_errors_do_not_expose_response_data(
    failure: str,
) -> None:
    private_data = "private response with telegram identity"

    def handle(request: httpx.Request) -> httpx.Response:
        if failure == "timeout":
            raise httpx.ReadTimeout(private_data, request=request)
        if failure == "connection":
            raise httpx.ConnectError(private_data, request=request)
        if failure == "http":
            return httpx.Response(401, text=private_data)
        if failure == "wrong_user":
            return httpx.Response(
                200,
                json={
                    "id": 2,
                    "telegram_user_id": 456,
                    "created_at": "2026-11-30T00:00:00Z",
                },
            )
        return httpx.Response(201, text=private_data)

    async with httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(handle)
    ) as client:
        with pytest.raises(BackendRegistrationFailed) as caught:
            await BackendClient(client, SecretStr(INTERNAL_TOKEN)).register_user(123)
    assert str(caught.value) == "backend_registration_failed"
    assert caught.value.__context__ is None


def telegram_update(
    chat_type: ChatType, *, has_sender: bool, text: str = "/start"
) -> Update:
    message = {
        "message_id": 1,
        "date": 1795996800,
        "chat": {"id": 999, "type": chat_type},
        "text": text,
    }
    if has_sender:
        message["from"] = {"id": 123, "is_bot": False, "first_name": "Test"}
    return Update.model_validate({"update_id": 1, "message": message})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("created", "reply"),
    [
        (
            True,
            (
                "Вітаю у SpendMind! Ваш профіль і стандартні категорії готові.\n\n"
                "Надсилайте витрати та запитання щодо витрат звичайним текстом — "
                "команди не потрібні.\n\n"
                "Щоб видалити всі власні витрати, надішліть /clear_expenses "
                "і підтвердьте дію."
            ),
        ),
        (
            False,
            (
                "Ваш профіль SpendMind уже готовий.\n\n"
                "Надсилайте витрати та запитання щодо витрат звичайним текстом — "
                "команди не потрібні.\n\n"
                "Щоб видалити всі власні витрати, надішліть /clear_expenses "
                "і підтвердьте дію."
            ),
        ),
        (None, "Не вдалося підготувати профіль. Спробуйте /start пізніше."),
    ],
)
async def test_private_start_uses_sender_id_and_reports_result(
    monkeypatch: pytest.MonkeyPatch, created: bool | None, reply: str
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    register = AsyncMock(
        return_value=created,
        side_effect=BackendRegistrationFailed if created is None else None,
    )
    dispatcher = Dispatcher()
    dispatcher.include_router(create_start_router())
    async with Bot(token=BOT_TOKEN) as bot:
        await dispatcher.feed_update(
            bot,
            telegram_update(ChatType.PRIVATE, has_sender=True),
            backend=Mock(register_user=register),
        )
    register.assert_awaited_once_with(123)
    answer.assert_awaited_once_with(reply)
    if created is not None:
        assert "/ask" not in reply
        assert "/cancel" not in reply


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chat_type", "has_sender", "command"),
    [
        (ChatType.GROUP, True, "/start"),
        (ChatType.PRIVATE, False, "/start"),
        (ChatType.PRIVATE, True, "hello"),
    ],
)
async def test_start_ignores_other_chats_and_messages(
    monkeypatch: pytest.MonkeyPatch, chat_type: ChatType, has_sender: bool, command: str
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    register = AsyncMock()
    dispatcher = Dispatcher()
    dispatcher.include_router(create_start_router())
    async with Bot(token=BOT_TOKEN) as bot:
        await dispatcher.feed_update(
            bot,
            telegram_update(chat_type, has_sender=has_sender, text=command),
            backend=Mock(register_user=register),
        )
    register.assert_not_called()
    answer.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [None, RuntimeError, asyncio.CancelledError])
async def test_process_closes_both_sessions_without_deleting_webhook(
    monkeypatch: pytest.MonkeyPatch, error: type[BaseException] | None
) -> None:
    client = AsyncMock()
    client.__aenter__.return_value = client
    bot = AsyncMock()
    bot.__aenter__.return_value = bot
    polling = AsyncMock(side_effect=error)
    dispatcher = Mock(
        start_polling=polling, resolve_used_update_types=Mock(return_value=["message"])
    )
    monkeypatch.setattr(bot_main.httpx, "AsyncClient", Mock(return_value=client))
    monkeypatch.setattr(bot_main, "Bot", Mock(return_value=bot))
    monkeypatch.setattr(bot_main, "Dispatcher", Mock(return_value=dispatcher))
    config = settings(bot_ai_timeout_seconds=65, bot_text_processing_timeout_seconds=95)
    if error is None:
        await bot_main.run_bot(config)
    else:
        with pytest.raises(error):
            await bot_main.run_bot(config)
    polling.assert_awaited_once()
    assert polling.await_args.kwargs["allowed_updates"] == ["message"]
    assert polling.await_args.kwargs["close_bot_session"] is False
    assert polling.await_args.kwargs["handle_as_tasks"] is True
    assert polling.await_args.kwargs["tasks_concurrency_limit"] > 1
    assert polling.await_args.kwargs["tasks_shutdown_timeout"] == 95
    assert polling.await_args.kwargs["active_users"] == set()
    assert isinstance(polling.await_args.kwargs["backend"], BackendClient)
    bot.delete_webhook.assert_not_called()
    bot.__aexit__.assert_awaited_once()
    client.__aexit__.assert_awaited_once()
