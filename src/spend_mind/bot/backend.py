import httpx
from pydantic import SecretStr

from spend_mind.schemas.user import UserRegistrationRequest, UserResponse


class BackendRegistrationFailed(Exception):
    def __init__(self) -> None:
        super().__init__("backend_registration_failed")


class BackendClient:
    def __init__(
        self, client: httpx.AsyncClient, internal_api_token: SecretStr
    ) -> None:
        self._client = client
        self._internal_api_token = internal_api_token

    async def register_user(self, telegram_user_id: int) -> bool:
        """Return whether the backend created a new user profile."""
        payload = UserRegistrationRequest(telegram_user_id=telegram_user_id)
        try:
            response = await self._client.post(
                "/internal/users/register",
                headers={
                    "Authorization": f"Bearer {self._internal_api_token.get_secret_value()}",
                    "X-Telegram-User-Id": str(telegram_user_id),
                },
                json=payload.model_dump(),
            )
            if response.status_code in (200, 201):
                user = UserResponse.model_validate_json(response.content)
                if user.telegram_user_id == telegram_user_id:
                    return response.status_code == 201
        except (httpx.HTTPError, ValueError):
            pass
        raise BackendRegistrationFailed
