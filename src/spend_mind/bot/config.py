from pydantic import AnyHttpUrl, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class BotSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env.bot", env_file_encoding="utf-8", hide_input_in_errors=True
    )

    telegram_bot_token: SecretStr
    internal_api_token: SecretStr
    bot_backend_url: AnyHttpUrl = AnyHttpUrl("http://127.0.0.1:8000")
    bot_backend_timeout_seconds: float = Field(default=5, gt=0, allow_inf_nan=False)
    bot_ai_timeout_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    bot_text_processing_timeout_seconds: float = Field(
        default=90, gt=0, allow_inf_nan=False
    )

    @field_validator("telegram_bot_token", "internal_api_token")
    @classmethod
    def require_nonblank_token(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("Token must not be blank")
        return value
