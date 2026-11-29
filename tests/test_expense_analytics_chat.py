import asyncio
import json
from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, Mock

import pytest
from openai.types.responses import (
    Response,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from sqlalchemy.ext.asyncio import AsyncSession

from spend_mind.integrations.openai import OpenAIErrorKind, OpenAIRequestFailed
from spend_mind.schemas.expense_analytics_chat import ExpenseAnalyticsQuestion
from spend_mind.services import expense_analytics_chat as chat


def calls_response(*call_ids: str) -> Response:
    return Response.model_construct(
        status="completed",
        output=[
            ResponseFunctionToolCall(
                call_id=call_id,
                name="unknown_tool",
                arguments="{}",
                type="function_call",
            )
            for call_id in call_ids
        ],
    )


def answer_response(payload: dict) -> Response:
    return Response.model_construct(
        status="completed",
        output=[
            ResponseOutputMessage(
                id="msg_answer",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputText(
                        type="output_text", text=json.dumps(payload), annotations=[]
                    )
                ],
            )
        ],
    )


ANSWER = {
    "language": "en",
    "kind": "summary",
    "metric": "total_amount_uah",
    "result_refs": [1],
    "clarification": None,
}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": " "},
        {"question": "x" * 2001},
        {"question": "hello", "user_id": 1},
    ],
)
def test_question_is_bounded_and_cannot_supply_owner(payload: dict) -> None:
    with pytest.raises(ValueError):
        ExpenseAnalyticsQuestion.model_validate(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("forged", [{}, {"value": 123}, {"result_refs": [2]}])
async def test_model_cannot_answer_with_fabricated_or_unavailable_finances(
    forged: dict,
) -> None:
    session = Mock(spec=AsyncSession)
    client = Mock(
        create_tool_response=AsyncMock(return_value=answer_response(ANSWER | forged))
    )
    with pytest.raises(OpenAIRequestFailed) as caught:
        await chat.run_tool_loop(session, 11, client, "How much?", date(2026, 11, 29))
    assert caught.value.kind is OpenAIErrorKind.INVALID_OUTPUT


@pytest.mark.asyncio
async def test_round_limit_prevents_executing_calls_on_last_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = Mock(spec=AsyncSession)
    executor = AsyncMock(return_value=({"error": "unknown_tool"}, None))
    monkeypatch.setattr(chat, "execute_tool", executor)
    client = Mock(
        create_tool_response=AsyncMock(
            side_effect=[calls_response(f"call_{i}") for i in range(chat.MAX_ROUNDS)]
        )
    )
    response = await chat.run_tool_loop(
        session, 11, client, "How much?", date(2026, 11, 29)
    )
    assert response.outcome == "clarification_required"
    assert client.create_tool_response.await_count == chat.MAX_ROUNDS
    assert executor.await_count == chat.MAX_ROUNDS - 1


@pytest.mark.asyncio
async def test_over_limit_batch_is_not_partially_executed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = AsyncMock()
    monkeypatch.setattr(chat, "execute_tool", executor)
    client = Mock(
        create_tool_response=AsyncMock(
            return_value=calls_response(
                *(str(i) for i in range(chat.MAX_TOOL_CALLS + 1))
            )
        )
    )
    result = await chat.run_tool_loop(
        Mock(spec=AsyncSession), 1, client, "Total?", date(2026, 11, 29)
    )
    assert result.outcome == "clarification_required"
    executor.assert_not_awaited()


@pytest.mark.asyncio
async def test_oversized_result_replaced_with_safe_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(chat, "MAX_TOOL_RESULT_BYTES", 64)
    monkeypatch.setattr(
        chat,
        "execute_tool",
        AsyncMock(return_value=({"categories": [{"name": "private" * 100}]}, None)),
    )
    calls = 0

    async def respond(inputs: list[dict], **kwargs: object) -> Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return calls_response("call_1")
        assert inputs[-1]["call_id"] == "call_1"
        assert json.loads(inputs[-1]["output"]) == {"error": "result_too_large"}
        return answer_response(
            ANSWER
            | {
                "kind": "clarification",
                "metric": None,
                "result_refs": [],
                "clarification": "narrow_question",
            }
        )

    client = Mock(create_tool_response=AsyncMock(side_effect=respond))
    response = await chat.run_tool_loop(
        Mock(spec=AsyncSession), 1, client, "Total?", date(2026, 11, 29)
    )
    assert response.outcome == "clarification_required"


@pytest.mark.asyncio
async def test_total_timeout_cancels_provider_call_and_leaves_no_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = Mock(spec=AsyncSession)
    session.begin.return_value = AsyncMock()
    monkeypatch.setattr(chat, "TOTAL_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(
        chat.expense, "get_expense_owner_id", AsyncMock(return_value=11)
    )
    monkeypatch.setattr(
        chat.expense_repository,
        "get_kyiv_reference",
        AsyncMock(
            return_value=(datetime(2026, 11, 29, tzinfo=UTC), datetime(2026, 11, 29, 2))
        ),
    )
    cancelled = asyncio.Event()

    async def slow_response(*args: object, **kwargs: object) -> Response:
        session.begin.return_value.__aexit__.assert_awaited_once()
        try:
            await asyncio.sleep(10)
        finally:
            cancelled.set()
        raise AssertionError("Expected cancellation")

    client = Mock(create_tool_response=AsyncMock(side_effect=slow_response))
    with pytest.raises(chat.AnalyticsChatTimeout):
        await chat.ask_expense_analytics(session, 123, client, "Total?")
    assert cancelled.is_set()
