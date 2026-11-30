import asyncio
import re
from enum import StrEnum
from typing import Literal

import httpx
from pydantic import SecretStr, TypeAdapter

from spend_mind.schemas.expense import (
    ExpenseCount,
    ExpenseDetail,
    ExpenseTransitionResponse,
)
from spend_mind.schemas.expense_analytics_chat import (
    ExpenseAnalyticsAnswer,
    ExpenseAnalyticsQuestion,
)
from spend_mind.schemas.expense_extraction import (
    ExpenseClarification,
    ExpenseRecognized,
)
from spend_mind.schemas.text_message import TextMessageResult
from spend_mind.schemas.user import UserRegistrationRequest, UserResponse


class BackendRegistrationFailed(Exception):
    def __init__(self) -> None:
        super().__init__("backend_registration_failed")


class ExpenseRequestError(StrEnum):
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    NOT_REGISTERED = "not_registered"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    STALE = "stale"
    EDIT_CLARIFICATION = "edit_clarification"
    INVALID_INPUT = "invalid_input"
    IMAGE_TOO_LARGE = "image_too_large"
    INVALID_IMAGE = "invalid_image"
    RATE_UNAVAILABLE = "rate_unavailable"


class ExpenseRequestFailed(Exception):
    def __init__(self, kind: ExpenseRequestError) -> None:
        self.kind = kind
        super().__init__(kind.value)


ExpenseAction = Literal["confirm", "reject"]
TEXT_MESSAGE_RESULT = TypeAdapter(TextMessageResult)


def expense_response_error(
    response: httpx.Response, *, recognition: bool
) -> ExpenseRequestError:
    if response.status_code == 404:
        return (
            ExpenseRequestError.NOT_REGISTERED
            if recognition
            else ExpenseRequestError.NOT_FOUND
        )
    if response.status_code == 409:
        return ExpenseRequestError.CONFLICT
    if response.status_code == 412:
        return ExpenseRequestError.STALE
    if response.status_code == 413:
        return ExpenseRequestError.IMAGE_TOO_LARGE
    if response.status_code == 415:
        return ExpenseRequestError.INVALID_IMAGE
    if response.status_code in (422, 503):
        try:
            payload = response.json()
            detail = payload.get("detail") if isinstance(payload, dict) else None
        except ValueError:
            detail = None
        if detail in ("invalid_image", "invalid_image_multipart"):
            return ExpenseRequestError.INVALID_IMAGE
        if detail == "exchange_rate_unavailable":
            return ExpenseRequestError.RATE_UNAVAILABLE
        if detail == "expense_edit_clarification_required":
            return ExpenseRequestError.EDIT_CLARIFICATION
        if response.status_code == 422:
            return ExpenseRequestError.INVALID_INPUT
    return ExpenseRequestError.UNAVAILABLE


class BackendClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        internal_api_token: SecretStr,
        ai_timeout_seconds: float = 60,
        text_processing_timeout_seconds: float = 90,
    ) -> None:
        self._client = client
        self._internal_api_token = internal_api_token
        self._ai_timeout_seconds = ai_timeout_seconds
        self._text_processing_timeout_seconds = text_processing_timeout_seconds

    def _headers(self, telegram_user_id: int) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._internal_api_token.get_secret_value()}",
            "X-Telegram-User-Id": str(telegram_user_id),
        }

    async def register_user(self, telegram_user_id: int) -> bool:
        """Return whether the backend created a new user profile."""
        payload = UserRegistrationRequest(telegram_user_id=telegram_user_id)
        try:
            response = await self._client.post(
                "/internal/users/register",
                headers=self._headers(telegram_user_id),
                json=payload.model_dump(),
            )
            if response.status_code in (200, 201):
                user = UserResponse.model_validate_json(response.content)
                if user.telegram_user_id == telegram_user_id:
                    return response.status_code == 201
        except (httpx.HTTPError, ValueError):
            pass
        raise BackendRegistrationFailed

    async def recognize_text(
        self, telegram_user_id: int, text: str
    ) -> ExpenseRecognized | ExpenseClarification:
        return await self._recognize("text", telegram_user_id, message_text=text)

    async def process_text(self, telegram_user_id: int, text: str) -> TextMessageResult:
        timeout = self._text_processing_timeout_seconds
        try:
            async with asyncio.timeout(timeout):
                response = await self._client.post(
                    "/internal/expenses/process-text",
                    headers=self._headers(telegram_user_id)
                    | {"X-Expense-Display-Timezone": "Europe/Kyiv"},
                    json={"text": text},
                    timeout=timeout,
                )
            if response.status_code == 200:
                return TEXT_MESSAGE_RESULT.validate_json(response.content)
            kind = (
                ExpenseRequestError.TIMEOUT
                if response.status_code == 504
                else expense_response_error(response, recognition=True)
            )
        except (TimeoutError, httpx.TimeoutException):
            kind = ExpenseRequestError.TIMEOUT
        except (httpx.HTTPError, ValueError):
            kind = ExpenseRequestError.UNAVAILABLE
        raise ExpenseRequestFailed(kind)

    async def ask_expenses(
        self, telegram_user_id: int, question: ExpenseAnalyticsQuestion
    ) -> ExpenseAnalyticsAnswer:
        try:
            async with asyncio.timeout(self._ai_timeout_seconds):
                response = await self._client.post(
                    "/internal/expenses/ask",
                    headers=self._headers(telegram_user_id),
                    json=question.model_dump(),
                    timeout=self._ai_timeout_seconds,
                )
            if response.status_code == 200:
                result = ExpenseAnalyticsAnswer.model_validate_json(response.content)
                if result.answer.strip():
                    return result
                kind = ExpenseRequestError.UNAVAILABLE
            elif response.status_code == 504:
                kind = ExpenseRequestError.TIMEOUT
            elif response.status_code == 503:
                payload = response.json()
                kind = (
                    ExpenseRequestError.TIMEOUT
                    if isinstance(payload, dict)
                    and payload.get("detail") == "openai_timeout"
                    else ExpenseRequestError.UNAVAILABLE
                )
            else:
                kind = expense_response_error(response, recognition=True)
        except (TimeoutError, httpx.TimeoutException):
            kind = ExpenseRequestError.TIMEOUT
        except (httpx.HTTPError, ValueError):
            kind = ExpenseRequestError.UNAVAILABLE
        raise ExpenseRequestFailed(kind)

    async def recognize_image(
        self, telegram_user_id: int, image: bytes
    ) -> ExpenseRecognized | ExpenseClarification:
        return await self._recognize("image", telegram_user_id, image=image)

    async def _recognize(
        self,
        source: Literal["text", "image"],
        telegram_user_id: int,
        *,
        message_text: str | None = None,
        image: bytes | None = None,
    ) -> ExpenseRecognized | ExpenseClarification:
        try:
            async with asyncio.timeout(self._ai_timeout_seconds):
                response = await self._client.post(
                    f"/internal/expenses/recognize-{source}",
                    headers=self._headers(telegram_user_id)
                    | {"X-Expense-Display-Timezone": "Europe/Kyiv"},
                    json={"text": message_text} if message_text is not None else None,
                    files={"image": ("receipt.jpg", image, "application/octet-stream")}
                    if image is not None
                    else None,
                    timeout=self._ai_timeout_seconds,
                )
            if response.status_code == 200:
                return ExpenseClarification.model_validate_json(response.content)
            if response.status_code == 201:
                return ExpenseRecognized.model_validate_json(response.content)
            kind = expense_response_error(response, recognition=True)
        except (TimeoutError, httpx.TimeoutException):
            kind = ExpenseRequestError.TIMEOUT
        except (httpx.HTTPError, ValueError):
            kind = ExpenseRequestError.UNAVAILABLE
        raise ExpenseRequestFailed(kind)

    async def get_expense(
        self, telegram_user_id: int, expense_id: int
    ) -> tuple[ExpenseDetail, str]:
        return await self._expense_snapshot(telegram_user_id, expense_id)

    async def edit_expense(
        self, telegram_user_id: int, expense_id: int, etag: str, correction: str
    ) -> tuple[ExpenseDetail, str]:
        return await self._expense_snapshot(
            telegram_user_id, expense_id, edit=(etag, correction)
        )

    async def _expense_snapshot(
        self,
        telegram_user_id: int,
        expense_id: int,
        *,
        edit: tuple[str, str] | None = None,
    ) -> tuple[ExpenseDetail, str]:
        headers = self._headers(telegram_user_id) | {
            "X-Expense-Display-Timezone": "Europe/Kyiv"
        }
        path = f"/internal/expenses/{expense_id}"
        try:
            if edit is None:
                response = await self._client.get(path, headers=headers)
            else:
                tag, correction = edit
                async with asyncio.timeout(self._ai_timeout_seconds):
                    response = await self._client.post(
                        f"{path}/edit-from-text",
                        headers=headers | {"If-Match": tag},
                        json={"text": correction},
                        timeout=self._ai_timeout_seconds,
                    )
            if response.status_code == 200:
                result = ExpenseDetail.model_validate_json(response.content)
                tag = response.headers.get("ETag", "")
                if result.id == expense_id and re.fullmatch(r'"[0-9a-f]{64}"', tag):
                    return result, tag
                kind = ExpenseRequestError.UNAVAILABLE
            else:
                kind = expense_response_error(response, recognition=False)
        except (TimeoutError, httpx.TimeoutException):
            kind = ExpenseRequestError.TIMEOUT
        except (httpx.HTTPError, ValueError):
            kind = ExpenseRequestError.UNAVAILABLE
        raise ExpenseRequestFailed(kind)

    async def preview_expense_clear(self, telegram_user_id: int) -> tuple[int, str]:
        response = await self._expense_clear_request(telegram_user_id, None)
        tag = response.headers.get("ETag", "")
        if not re.fullmatch(r'"[0-9a-f]{64}"', tag):
            raise ExpenseRequestFailed(ExpenseRequestError.UNAVAILABLE)
        return self._read_expense_count(response), tag

    async def clear_expenses(self, telegram_user_id: int, etag: str) -> int:
        response = await self._expense_clear_request(telegram_user_id, etag)
        return self._read_expense_count(response)

    @staticmethod
    def _read_expense_count(response: httpx.Response) -> int:
        try:
            return ExpenseCount.model_validate_json(response.content).count
        except ValueError:
            raise ExpenseRequestFailed(ExpenseRequestError.UNAVAILABLE) from None

    async def _expense_clear_request(
        self, telegram_user_id: int, etag: str | None
    ) -> httpx.Response:
        path = "/internal/expenses"
        headers = self._headers(telegram_user_id)
        try:
            if etag is None:
                response = await self._client.get(
                    f"{path}/clear-preview", headers=headers
                )
            else:
                response = await self._client.delete(
                    path,
                    params={"confirm": "true"},
                    headers=headers | {"If-Match": etag},
                )
            if response.status_code == 200:
                return response
            kind = expense_response_error(response, recognition=True)
        except httpx.TimeoutException:
            kind = ExpenseRequestError.TIMEOUT
        except httpx.HTTPError:
            kind = ExpenseRequestError.UNAVAILABLE
        raise ExpenseRequestFailed(kind)

    async def discard_expense(
        self, telegram_user_id: int, expense_id: int, etag: str
    ) -> None:
        try:
            response = await self._client.delete(
                f"/internal/expenses/{expense_id}",
                params={"confirm": "true", "pending_only": "true"},
                headers=self._headers(telegram_user_id) | {"If-Match": etag},
            )
            if response.status_code == 204:
                return
            kind = expense_response_error(response, recognition=False)
        except httpx.TimeoutException:
            kind = ExpenseRequestError.TIMEOUT
        except httpx.HTTPError:
            kind = ExpenseRequestError.UNAVAILABLE
        raise ExpenseRequestFailed(kind)

    async def transition_expense(
        self,
        telegram_user_id: int,
        expense_id: int,
        action: ExpenseAction,
        *,
        if_match: str | None = None,
    ) -> ExpenseTransitionResponse:
        try:
            response = await self._client.post(
                f"/internal/expenses/{expense_id}/{action}",
                headers=self._headers(telegram_user_id)
                | ({"If-Match": if_match} if if_match is not None else {}),
            )
            if response.status_code == 200:
                result = ExpenseTransitionResponse.model_validate_json(response.content)
                expected = "confirmed" if action == "confirm" else "rejected"
                if result.id == expense_id and result.status == expected:
                    return result
                kind = ExpenseRequestError.UNAVAILABLE
            else:
                kind = expense_response_error(response, recognition=False)
        except httpx.TimeoutException:
            kind = ExpenseRequestError.TIMEOUT
        except (httpx.HTTPError, ValueError):
            kind = ExpenseRequestError.UNAVAILABLE
        raise ExpenseRequestFailed(kind)
