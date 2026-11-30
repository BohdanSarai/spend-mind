import asyncio
import json
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from aiogram import Bot, Dispatcher
from aiogram.types import CallbackQuery, Message, Update
from pydantic import SecretStr

from spend_mind.bot.backend import (
    BackendClient,
    ExpenseRequestError,
    ExpenseRequestFailed,
)
from spend_mind.bot.expense_preview import (
    TELEGRAM_TEXT_LIMIT,
    expense_keyboard,
    expense_preview,
)
from spend_mind.bot.handlers import expenses
from spend_mind.schemas.expense import ExpenseDetail
from spend_mind.schemas.expense_analytics_chat import ExpenseAnalyticsAnswer
from spend_mind.schemas.expense_extraction import (
    ExpenseClarification,
    ExpenseRecognized,
)
from spend_mind.schemas.text_message import TextExpenseResult

TOKEN = "123456:fake-telegram-token"
TAG = '"' + "ab" * 32 + '"'
NEW_TAG = '"' + "cd" * 32 + '"'
CLARIFICATION = {
    "outcome": "clarification_required",
    "reason": "missing_amount",
    "question": "Уточніть суму.",
}


def recognized() -> ExpenseRecognized:
    return ExpenseRecognized.model_validate(
        {
            "outcome": "created",
            "expense": {
                "id": 25,
                "merchant": "Магазин",
                "total_amount": "12.50",
                "currency": "UAH",
                "expense_date": "2026-12-01T00:30:00+02:00",
                "created_at": "2026-11-30T22:30:00Z",
                "source": "text",
                "status": "pending",
                "items": [
                    {
                        "id": 1,
                        "name": "Кава",
                        "quantity": "1.250",
                        "unit": "кг",
                        "amount": "12.50",
                        "category_id": None,
                    }
                ],
            },
        }
    )


def detail(result: ExpenseRecognized | None = None) -> ExpenseDetail:
    return ExpenseDetail(
        **(result or recognized()).expense.model_dump(),
        exchange_rate=None,
        amount_uah=None,
    )


def button(index: int, tag: str = TAG) -> str:
    data = expense_keyboard(25, tag).inline_keyboard[0][index].callback_data
    assert data is not None
    return data


def update(user_id: int, chat_type: str = "private", **fields: object) -> Update:
    return Update.model_validate(
        {
            "update_id": 1,
            "message": {
                "message_id": 1,
                "date": 1795996800,
                "chat": {"id": 999, "type": chat_type},
                "from": {"id": user_id, "is_bot": False, "first_name": "Test"},
                **fields,
            },
        }
    )


def callback_update(
    data: str, *, chat_type: str = "private", sender_id: int = 123
) -> Update:
    message = update(44, chat_type, text="Preview").model_dump(
        mode="json", by_alias=True
    )["message"]
    return Update.model_validate(
        {
            "update_id": 2,
            "callback_query": {
                "id": "callback",
                "data": data,
                "chat_instance": "instance",
                "from": {"id": sender_id, "is_bot": False, "first_name": "Callback"},
                "message": message,
            },
        }
    )


def dispatcher() -> Dispatcher:
    result = Dispatcher()
    result.include_router(expenses.create_expense_router())
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["confirm", "cancel", "expired", "stale"])
async def test_clear_command_and_confirmation_are_user_bound_and_single_use(
    monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    answer, ack = AsyncMock(), AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    monkeypatch.setattr(Message, "edit_reply_markup", AsyncMock())
    monkeypatch.setattr(CallbackQuery, "answer", ack)
    current_time = 100.0

    def clock() -> float:
        return current_time

    monkeypatch.setattr(expenses, "monotonic", clock)
    backend = Mock(
        get_expense=AsyncMock(return_value=(detail(), TAG)),
        preview_expense_clear=AsyncMock(return_value=(3, TAG)),
        clear_expenses=AsyncMock(
            return_value=3,
            side_effect=ExpenseRequestFailed(ExpenseRequestError.STALE)
            if action == "stale"
            else None,
        ),
        process_text=AsyncMock(),
        edit_expense=AsyncMock(),
    )
    router = dispatcher()
    active_users: set[int] = set()
    async with Bot(token=TOKEN) as bot:

        async def feed(incoming: Update) -> None:
            await router.feed_update(
                bot, incoming, backend=backend, active_users=active_users
            )

        await feed(callback_update(button(2)))
        await feed(update(123, text="/clear_expenses"))
        keyboard = answer.await_args.kwargs["reply_markup"].inline_keyboard[0]
        assert [item.text for item in keyboard] == ["Видалити всі витрати", "Скасувати"]
        assert (
            "3" in answer.await_args.args[0]
            and "неможливо скасувати" in answer.await_args.args[0]
        )
        old_button = keyboard[0].callback_data
        await feed(update(123, text="/clear_expenses"))
        keyboard = answer.await_args.kwargs["reply_markup"].inline_keyboard[0]
        confirm, cancel = [item.callback_data for item in keyboard]
        await feed(callback_update(old_button))
        await feed(callback_update(confirm, sender_id=456))
        backend.clear_expenses.assert_not_awaited()
        if action == "expired":
            current_time += 120
        await feed(callback_update(cancel if action == "cancel" else confirm))
        await feed(callback_update(confirm))

    assert backend.preview_expense_clear.await_count == 2
    assert all(
        call.args == (123,) for call in backend.preview_expense_clear.await_args_list
    )
    backend.edit_expense.assert_not_awaited()
    backend.process_text.assert_not_awaited()
    if action in {"confirm", "stale"}:
        backend.clear_expenses.assert_awaited_once_with(123, TAG)
    else:
        backend.clear_expenses.assert_not_awaited()
    assert ack.await_args.args == (expenses.CLEAR_EXPIRED_REPLY,)
    if action == "stale":
        assert "Список витрат змінився" in answer.await_args.args[0]


@pytest.mark.asyncio
async def test_expense_backend_paths_payload_and_separate_timeout() -> None:
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.headers["x-telegram-user-id"] == "123"
        assert request.headers["authorization"] == "Bearer fake"
        if request.url.path.endswith("/recognize-text"):
            assert json.loads(request.content) == {"text": "кава"}
            assert request.headers["x-expense-display-timezone"] == "Europe/Kyiv"
            return httpx.Response(201, json=recognized().model_dump(mode="json"))
        if request.url.path.endswith("/recognize-image"):
            assert request.headers["content-type"].startswith("multipart/form-data;")
            assert (
                b'name="image"' in request.content
                and b"image-fixture" in request.content
            )
            return httpx.Response(200, json=CLARIFICATION)
        assert request.url.path == "/internal/expenses/25/confirm"
        return httpx.Response(
            200,
            json={
                "id": 25,
                "status": "confirmed",
                "exchange_rate": "1",
                "amount_uah": "12.50",
            },
        )

    async with httpx.AsyncClient(
        base_url="http://test", timeout=5, transport=httpx.MockTransport(handle)
    ) as client:
        backend = BackendClient(client, SecretStr("fake"), ai_timeout_seconds=75)
        assert (await backend.recognize_text(123, "кава")).expense.id == 25
        assert (
            await backend.recognize_image(123, b"image-fixture")
        ).question == "Уточніть суму."
        assert (
            await backend.transition_expense(123, 25, "confirm")
        ).status == "confirmed"
    assert [request.extensions["timeout"]["read"] for request in requests] == [
        75,
        75,
        5,
    ]


@pytest.mark.asyncio
async def test_recognition_timeout_cancels_without_retrying_creation() -> None:
    request_count = 0

    async def handle(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        await asyncio.sleep(10)
        raise AssertionError("Expected cancellation")

    async with httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(handle)
    ) as client:
        backend = BackendClient(client, SecretStr("fake"), ai_timeout_seconds=0.05)
        with pytest.raises(ExpenseRequestFailed) as caught:
            await backend.recognize_text(123, "кава")
    assert caught.value.kind is ExpenseRequestError.TIMEOUT
    assert request_count == 1


@pytest.mark.asyncio
async def test_clarification_prompts_for_full_input_without_expense_buttons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    backend = Mock(
        process_text=AsyncMock(
            return_value=TextExpenseResult(
                result=ExpenseClarification.model_validate(CLARIFICATION)
            )
        )
    )
    async with Bot(token=TOKEN) as bot:
        await dispatcher().feed_update(
            bot, update(123, text="Кава"), backend=backend, active_users=set()
        )
    assert "Уточніть суму." in answer.await_args.args[0]
    assert "повний опис" in answer.await_args.args[0]
    assert "reply_markup" not in answer.await_args.kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        {
            "intent": "analytics",
            "result": {"outcome": "answered", "answer": "Витрати 50 грн"},
        },
        {
            "intent": "analytics",
            "result": {"outcome": "clarification_required", "answer": "Який період?"},
        },
        {"intent": "unknown", "answer": "Запишіть витрату або запитайте про витрати"},
    ],
)
async def test_plain_text_uses_backend_intent(
    monkeypatch: pytest.MonkeyPatch, response: dict
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    original = "  Скільки я витратив?  "

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/internal/expenses/process-text"
        assert request.headers["X-Telegram-User-Id"] == "123"
        assert request.headers["X-Expense-Display-Timezone"] == "Europe/Kyiv"
        assert request.extensions["timeout"]["read"] == 93
        assert json.loads(request.content) == {"text": original}
        return httpx.Response(200, json=response)

    async with (
        Bot(token=TOKEN) as bot,
        httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handle)
        ) as client,
    ):
        await dispatcher().feed_update(
            bot,
            update(123, text=original),
            backend=BackendClient(
                client, SecretStr("fake"), text_processing_timeout_seconds=93
            ),
            active_users=set(),
        )
    assert answer.await_count == 1
    expected = (
        response["answer"]
        if response["intent"] == "unknown"
        else response["result"]["answer"]
    )
    answer.assert_awaited_once_with(expected, parse_mode=None)


def test_preview_formats_quantity_default_unit_and_money() -> None:
    expense = recognized().expense
    item = expense.items[0].model_copy(
        update={"quantity": expense.items[0].quantity * 8, "unit": None}
    )
    result = expense_preview(expense.model_copy(update={"items": [item]}))
    assert "• Кава — 10 шт. | 12,50 UAH" in result[0]
    assert "Разом: 12,50 UAH" in result[0]


@pytest.mark.asyncio
async def test_commands_and_group_messages_cannot_trigger_recognition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    backend = Mock(process_text=AsyncMock(), recognize_image=AsyncMock())
    router = dispatcher()
    async with Bot(token=TOKEN) as bot:
        for incoming in (
            update(123, "group", text="/ask витрати"),
            update(123, text="/start"),
            update(123, text="  /other"),
            update(123, "group", text="Кава 10 грн"),
        ):
            await router.feed_update(bot, incoming, backend=backend, active_users=set())
    backend.process_text.assert_not_awaited()
    backend.recognize_image.assert_not_awaited()
    backend.ask_expenses.assert_not_called()
    answer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["answered", "clarification_required"])
async def test_ask_sends_question_and_splits_plain_text_reply(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    reply = "💬" * 2300
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/internal/expenses/ask"
        assert request.headers["Authorization"] == "Bearer fake"
        assert request.headers["X-Telegram-User-Id"] == "123"
        assert request.extensions["timeout"]["read"] == 75
        assert json.loads(request.content) == {"question": "Витрати <за місяць>?"}
        return httpx.Response(200, json={"outcome": outcome, "answer": reply})

    async with (
        Bot(token=TOKEN) as bot,
        httpx.AsyncClient(
            base_url="http://test", timeout=5, transport=httpx.MockTransport(handle)
        ) as client,
    ):
        await dispatcher().feed_update(
            bot,
            update(123, text="/ask   Витрати <за місяць>?  "),
            backend=BackendClient(client, SecretStr("fake"), ai_timeout_seconds=75),
            active_users=set(),
        )
    parts = [call.args[0] for call in answer.await_args_list]
    assert len(parts) == 2
    assert "".join(parts) == reply
    assert all(
        len(part.encode("utf-16-le")) // 2 <= TELEGRAM_TEXT_LIMIT for part in parts
    )
    assert all(call.kwargs == {"parse_mode": None} for call in answer.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question", "hint"),
    [("   ", "Наприклад, /ask"), ("x" * 2001, "до 2000 символів")],
)
async def test_ask_rejects_invalid_question_locally(
    monkeypatch: pytest.MonkeyPatch, question: str, hint: str
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    backend = Mock(ask_expenses=AsyncMock(), process_text=AsyncMock())
    async with Bot(token=TOKEN) as bot:
        await dispatcher().feed_update(
            bot,
            update(123, text=f"/ask {question}"),
            backend=backend,
            active_users=set(),
        )
    backend.ask_expenses.assert_not_awaited()
    backend.process_text.assert_not_awaited()
    assert answer.await_count == 1
    assert hint in answer.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "detail", "hint"),
    [
        (404, "private backend detail", "/start"),
        (422, "private backend detail", "Перевірте дані"),
        (503, "private backend detail", "недоступний"),
        (503, "openai_timeout", "повторити запит"),
        (504, "expense_analytics_timeout", "повторити запит"),
        (200, "private backend detail", "недоступний"),
        (None, "", "повторити запит"),
    ],
)
async def test_ask_handles_backend_errors(
    monkeypatch: pytest.MonkeyPatch, status: int | None, detail: str, hint: str
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    calls = 0

    async def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if status is None:
            await asyncio.sleep(60)
            pytest.fail("Expected AI deadline")
        return httpx.Response(status, json={"detail": detail})

    active_users: set[int] = set()
    async with (
        Bot(token=TOKEN) as bot,
        httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handle)
        ) as client,
    ):
        await dispatcher().feed_update(
            bot,
            update(123, text="/ask Витрати?"),
            backend=BackendClient(client, SecretStr("fake"), ai_timeout_seconds=0.05),
            active_users=active_users,
        )
    assert calls == 1
    assert not active_users
    assert answer.await_count == 1
    assert hint in answer.await_args.args[0]
    if detail:
        assert detail not in answer.await_args.args[0]


@pytest.mark.asyncio
async def test_ask_shares_claim_with_expense_recognition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    entered, release = asyncio.Event(), asyncio.Event()

    async def ask(user_id: int, question: object) -> ExpenseAnalyticsAnswer:
        if user_id == 123:
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=2)
        return ExpenseAnalyticsAnswer(outcome="answered", answer="Готово")

    backend = Mock(ask_expenses=AsyncMock(side_effect=ask), process_text=AsyncMock())
    active_users: set[int] = set()
    router = dispatcher()
    async with Bot(token=TOKEN) as bot, asyncio.TaskGroup() as tasks:

        async def feed(user_id: int, text: str) -> None:
            await router.feed_update(
                bot,
                update(user_id, text=text),
                backend=backend,
                active_users=active_users,
            )

        tasks.create_task(feed(123, "/ask Витрати?"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        await asyncio.wait_for(feed(123, "Кава 10 грн"), timeout=2)
        answer.assert_awaited_once_with(expenses.BUSY_REPLY)
        await asyncio.wait_for(feed(456, "/ask Витрати?"), timeout=2)
        assert active_users == {123}
        release.set()
    assert not active_users
    assert backend.ask_expenses.await_count == 2
    backend.process_text.assert_not_awaited()


@pytest.mark.asyncio
async def test_expense_updates_for_other_users_continue_while_one_user_is_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)

    async def recognize(user_id: int, text: str) -> TextExpenseResult:
        if user_id == 123:
            entered.set()
            await release.wait()
        return TextExpenseResult(result=recognized())

    backend = Mock(
        process_text=AsyncMock(side_effect=recognize),
        get_expense=AsyncMock(return_value=(detail(), TAG)),
    )
    router = dispatcher()
    active_users: set[int] = set()
    async with Bot(token=TOKEN) as bot, asyncio.TaskGroup() as tasks:

        async def feed(user_id: int, text: str) -> None:
            await router.feed_update(
                bot,
                update(user_id, text=text),
                backend=backend,
                active_users=active_users,
            )

        tasks.create_task(feed(123, "Перша"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        await asyncio.wait_for(feed(123, "Повтор"), timeout=2)
        await asyncio.wait_for(feed(456, "Інший користувач"), timeout=2)
        assert active_users == {123}
        release.set()
    assert not active_users
    assert [call.args for call in backend.process_text.await_args_list] == [
        (123, "Перша"),
        (456, "Інший користувач"),
    ]
    assert any(call.args == (expenses.BUSY_REPLY,) for call in answer.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("oversized", [False, True])
async def test_photo_download_is_bounded_in_memory(
    monkeypatch: pytest.MonkeyPatch,
    oversized: bool,
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    monkeypatch.setattr(expenses, "MAX_PHOTO_BYTES", 10)
    photo_bytes = b"x" * (11 if oversized else 10)

    async def download(bot: Bot, file: object, *, destination: BytesIO) -> BytesIO:
        assert file.file_id == "large"
        assert isinstance(destination, BytesIO)
        destination.write(photo_bytes)
        return destination

    monkeypatch.setattr(Bot, "download", download)
    backend = Mock(
        recognize_image=AsyncMock(return_value=recognized()),
        get_expense=AsyncMock(return_value=(detail(), TAG)),
    )
    photo = [
        {
            "file_id": "small",
            "file_unique_id": "s",
            "width": 10,
            "height": 10,
            "file_size": 8,
        },
        {"file_id": "large", "file_unique_id": "l", "width": 50, "height": 50},
        {
            "file_id": "too-large",
            "file_unique_id": "t",
            "width": 100,
            "height": 100,
            "file_size": 11,
        },
    ]
    async with Bot(token=TOKEN) as bot:
        await dispatcher().feed_update(
            bot, update(123, photo=photo), backend=backend, active_users=set()
        )
    if oversized:
        backend.recognize_image.assert_not_awaited()
        assert "завелике" in answer.await_args.args[0]
    else:
        backend.recognize_image.assert_awaited_once_with(123, photo_bytes)
        assert "01.12.2026 00:30" in answer.await_args.args[0]
        assert "1,25 кг | 12,50 UAH" in answer.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "chat_type", "action"),
    [
        (button(0), "private", "confirm"),
        (button(1), "private", "reject"),
        ("expense:confirm:2147483648", "private", None),
        ("expense:delete:25", "private", None),
        ("expense:confirm:25", "group", None),
    ],
)
async def test_expense_buttons_use_callback_sender_and_validate_action(
    monkeypatch: pytest.MonkeyPatch, data: str, chat_type: str, action: str | None
) -> None:
    ack, edit, answer = AsyncMock(), AsyncMock(), AsyncMock()
    monkeypatch.setattr(CallbackQuery, "answer", ack)
    monkeypatch.setattr(Message, "edit_reply_markup", edit)
    monkeypatch.setattr(Message, "answer", answer)
    backend = Mock(transition_expense=AsyncMock(), discard_expense=AsyncMock())
    router = dispatcher()
    async with Bot(token=TOKEN) as bot:
        for _ in range(2):
            await router.feed_update(
                bot,
                callback_update(data, chat_type=chat_type),
                backend=backend,
                active_users=set(),
            )
    assert ack.await_count == 2
    if action is None:
        backend.transition_expense.assert_not_awaited()
        backend.discard_expense.assert_not_awaited()
        edit.assert_not_awaited()
    elif action == "reject":
        backend.transition_expense.assert_not_awaited()
        assert [call.args for call in backend.discard_expense.await_args_list] == [
            (123, 25, TAG),
            (123, 25, TAG),
        ]
        assert answer.await_args.args == ("Чернетку витрати видалено.",)
    else:
        assert [call.args for call in backend.transition_expense.await_args_list] == [
            (123, 25, action),
            (123, 25, action),
        ]
        assert edit.await_count == 2
        assert answer.await_count == 2
        if action == "confirm":
            assert all(
                call.kwargs == {"if_match": TAG}
                for call in backend.transition_expense.await_args_list
            )


@pytest.mark.asyncio
async def test_discard_buttons_refresh_stale_and_handle_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(CallbackQuery, "answer", AsyncMock())
    monkeypatch.setattr(Message, "answer", answer)
    monkeypatch.setattr(Message, "edit_reply_markup", AsyncMock())
    backend = Mock(
        get_expense=AsyncMock(return_value=(detail(), NEW_TAG)),
        discard_expense=AsyncMock(
            side_effect=[
                ExpenseRequestFailed(ExpenseRequestError.STALE),
                None,
                ExpenseRequestFailed(ExpenseRequestError.NOT_FOUND),
            ]
        ),
    )
    async with Bot(token=TOKEN) as bot:
        router = dispatcher()
        for data in (
            "expense:reject:25",
            button(1),
            button(1, NEW_TAG),
            button(1, NEW_TAG),
        ):
            await router.feed_update(
                bot, callback_update(data), backend=backend, active_users=set()
            )
    assert [call.args for call in backend.discard_expense.await_args_list] == [
        (123, 25, TAG),
        (123, 25, NEW_TAG),
        (123, 25, NEW_TAG),
    ]
    assert backend.get_expense.await_count == 2
    assert answer.await_args.args == ("Витрату вже не знайдено.",)


@pytest.mark.asyncio
async def test_backend_client_requests_kyiv_time_and_pending_discard() -> None:
    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "DELETE":
            assert dict(request.url.params) == {
                "confirm": "true",
                "pending_only": "true",
            }
            return httpx.Response(204)
        assert request.headers["X-Expense-Display-Timezone"] == "Europe/Kyiv"
        return httpx.Response(
            200, json=detail().model_dump(mode="json"), headers={"ETag": TAG}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="http://backend"
    ) as transport:
        backend = BackendClient(transport, SecretStr("fake"))
        snapshot, _ = await backend.get_expense(123, 25)
        updated, _ = await backend.edit_expense(123, 25, TAG, "Зміни суму")
        await backend.discard_expense(123, 25, TAG)
    assert "01.12.2026 00:30 (Київ)" in expense_preview(snapshot)[0]
    assert "01.12.2026 00:30 (Київ)" in expense_preview(updated)[0]
    assert [request.method for request in requests] == ["GET", "POST", "DELETE"]
    assert all(request.headers["X-Telegram-User-Id"] == "123" for request in requests)
    assert all(request.headers["If-Match"] == TAG for request in requests[1:])


@pytest.mark.asyncio
async def test_confirmation_rate_error_leaves_buttons_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    edit, answer = AsyncMock(), AsyncMock()
    monkeypatch.setattr(CallbackQuery, "answer", AsyncMock())
    monkeypatch.setattr(Message, "edit_reply_markup", edit)
    monkeypatch.setattr(Message, "answer", answer)
    backend = Mock(
        transition_expense=AsyncMock(
            side_effect=ExpenseRequestFailed(ExpenseRequestError.RATE_UNAVAILABLE)
        )
    )
    async with Bot(token=TOKEN) as bot:
        await dispatcher().feed_update(
            bot,
            callback_update(button(0)),
            backend=backend,
            active_users=set(),
        )
    edit.assert_not_called()
    assert "Курс валюти" in answer.await_args.args[0]


@pytest.mark.asyncio
async def test_long_preview_keeps_telegram_limits_and_only_last_message_has_buttons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = recognized()
    result.expense.items = [
        result.expense.items[0].model_copy(update={"name": "🍎" * 2200})
    ]
    parts = expense_preview(result.expense)
    assert len(parts) > 1 and "Разом: 12,50 UAH" in parts[-1]
    assert all(
        len(part.encode("utf-16-le")) // 2 <= TELEGRAM_TEXT_LIMIT for part in parts
    )
    answer = AsyncMock()
    monkeypatch.setattr(Message, "answer", answer)
    message = update(123, text="Кава").message
    assert message is not None
    backend = Mock(get_expense=AsyncMock(return_value=(detail(result), TAG)))
    await expenses.send_recognition(message, result, backend)
    assert all(
        "reply_markup" not in call.kwargs for call in answer.await_args_list[:-1]
    )
    assert answer.await_args.kwargs["reply_markup"] == expense_keyboard(25, TAG)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_telegram_expense_edit_flow(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(CallbackQuery, "answer", AsyncMock())
    monkeypatch.setattr(Message, "answer", answer)
    backend = Mock(
        get_expense=AsyncMock(return_value=(detail(), TAG)),
        edit_expense=AsyncMock(
            return_value=(
                detail().model_copy(update={"merchant": "Новий магазин"}),
                NEW_TAG,
            )
        ),
        process_text=AsyncMock(),
    )
    router = dispatcher()
    active_users: set[int] = set()
    async with Bot(token=TOKEN) as bot:
        await router.feed_update(
            bot, callback_update(button(2)), backend=backend, active_users=active_users
        )
        await router.feed_update(
            bot,
            update(123, text="/cancel" if cancel else "Зміни магазин"),
            backend=backend,
            active_users=active_users,
        )
    backend.get_expense.assert_awaited_once_with(123, 25)
    backend.process_text.assert_not_awaited()
    if cancel:
        backend.edit_expense.assert_not_awaited()
        assert answer.await_args.args == ("Редагування скасовано.",)
    else:
        backend.edit_expense.assert_awaited_once_with(123, 25, TAG, "Зміни магазин")
        assert "Новий магазин" in answer.await_args.args[0]
        assert answer.await_args.kwargs["reply_markup"] == expense_keyboard(25, NEW_TAG)


@pytest.mark.asyncio
async def test_edit_prompt_has_inline_cancel_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(CallbackQuery, "answer", AsyncMock())
    monkeypatch.setattr(Message, "answer", answer)
    monkeypatch.setattr(Message, "edit_reply_markup", AsyncMock())
    backend = Mock(
        get_expense=AsyncMock(return_value=(detail(), TAG)),
        edit_expense=AsyncMock(),
        process_text=AsyncMock(),
    )
    router = dispatcher()
    active_users: set[int] = set()
    async with Bot(token=TOKEN) as bot:
        await router.feed_update(
            bot, callback_update(button(2)), backend=backend, active_users=active_users
        )
        prompt_markup = answer.await_args.kwargs["reply_markup"]
        cancel_button = prompt_markup.inline_keyboard[0][0]
        assert cancel_button.text == "Скасувати редагування"
        assert cancel_button.callback_data == button(2).replace(":e:", ":x:")

        await router.feed_update(
            bot,
            callback_update(cancel_button.callback_data),
            backend=backend,
            active_users=active_users,
        )

    backend.edit_expense.assert_not_awaited()
    backend.process_text.assert_not_awaited()
    assert answer.await_args.args == ("Редагування скасовано.",)


@pytest.mark.asyncio
async def test_old_confirmation_refreshes_without_confirming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = AsyncMock()
    monkeypatch.setattr(CallbackQuery, "answer", AsyncMock())
    monkeypatch.setattr(Message, "answer", answer)
    monkeypatch.setattr(Message, "edit_reply_markup", AsyncMock())
    backend = Mock(
        get_expense=AsyncMock(return_value=(detail(), NEW_TAG)),
        transition_expense=AsyncMock(
            side_effect=ExpenseRequestFailed(ExpenseRequestError.STALE)
        ),
    )
    async with Bot(token=TOKEN) as bot:
        router = dispatcher()
        for data in ("expense:confirm:25", button(0)):
            await router.feed_update(
                bot, callback_update(data), backend=backend, active_users=set()
            )
    backend.transition_expense.assert_awaited_once_with(
        123, 25, "confirm", if_match=TAG
    )
    assert answer.await_args.kwargs["reply_markup"] == expense_keyboard(25, NEW_TAG)
    assert (
        len(
            expense_keyboard(2**31 - 1, TAG)
            .inline_keyboard[0][0]
            .callback_data.encode()
        )
        == 64
    )
