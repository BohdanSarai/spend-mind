import asyncio
from collections.abc import Awaitable
from enum import StrEnum
from json import JSONDecodeError
from typing import Annotated

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
    pydantic_function_tool,
)
from openai.types.responses import Response
from openai.types.responses.response_input_param import ResponseInputParam
from openai.types.responses.tool_param import ToolParam
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from spend_mind.config import Settings

EMBEDDING_DIMENSIONS = 1536


class _Embedding(BaseModel):
    model_config = ConfigDict(strict=True)

    index: Annotated[int, Field(ge=0, le=0)]
    embedding: Annotated[
        list[FiniteFloat],
        Field(min_length=EMBEDDING_DIMENSIONS, max_length=EMBEDDING_DIMENSIONS),
    ]


class _EmbeddingResponse(BaseModel):
    data: Annotated[list[_Embedding], Field(min_length=1, max_length=1)]


class OpenAIErrorKind(StrEnum):
    TIMEOUT = "openai_timeout"
    CONNECTION = "openai_connection_error"
    AUTHENTICATION = "openai_authentication_error"
    RATE_LIMIT = "openai_rate_limit"
    API = "openai_api_error"
    INCOMPLETE = "openai_incomplete"
    FAILED = "openai_failed"
    REFUSAL = "openai_refusal"
    INVALID_OUTPUT = "openai_invalid_output"


class OpenAIRequestFailed(Exception):
    def __init__(self, kind: OpenAIErrorKind, http_status: int | None = None) -> None:
        self.kind = kind
        self.http_status = http_status
        super().__init__(kind.value)


def strict_schema(model: type[BaseModel]) -> dict:
    parameters = pydantic_function_tool(model)["function"]["parameters"]
    # Strict tool schemas require every field. Defaults belong to local validation.
    for property_schema in parameters.get("properties", {}).values():
        property_schema.pop("default", None)
    return parameters


class OpenAIResponses:
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        total_timeout_seconds: float,
        *,
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        self._client = client
        self._model = model
        self._embedding_model = embedding_model
        self._total_timeout_seconds = total_timeout_seconds

    @classmethod
    def from_settings(cls, settings: Settings) -> "OpenAIResponses | None":
        secret = settings.openai_api_key
        if secret is None or not (api_key := secret.get_secret_value().strip()):
            return None
        client = AsyncOpenAI(
            api_key=api_key,
            timeout=settings.openai_timeout_seconds,
            max_retries=settings.openai_max_retries,
        )
        return cls(
            client,
            settings.openai_model,
            settings.openai_total_timeout_seconds,
            embedding_model=settings.openai_embedding_model,
        )

    async def _request[T](self, request: Awaitable[T]) -> T:
        http_status = None
        try:
            async with asyncio.timeout(self._total_timeout_seconds):
                return await request
        except (APITimeoutError, TimeoutError):
            kind = OpenAIErrorKind.TIMEOUT
        except APIConnectionError:
            kind = OpenAIErrorKind.CONNECTION
        except AuthenticationError:
            kind = OpenAIErrorKind.AUTHENTICATION
        except RateLimitError:
            kind = OpenAIErrorKind.RATE_LIMIT
        except APIStatusError as exc:
            kind = OpenAIErrorKind.API
            http_status = exc.status_code
        except APIError:
            kind = OpenAIErrorKind.API
        except (JSONDecodeError, ValidationError):
            kind = OpenAIErrorKind.INVALID_OUTPUT

        # SDK exceptions may retain the request and response. Keep only a safe code.
        raise OpenAIRequestFailed(kind, http_status)

    async def create_response(self, input_text: str) -> Response:
        response = await self._request(
            self._client.responses.create(
                model=self._model, input=input_text, store=False
            )
        )
        if response.status == "failed":
            raise OpenAIRequestFailed(OpenAIErrorKind.API)
        return response

    async def create_embedding(self, input_text: str) -> list[float]:
        if not input_text.strip():
            raise ValueError("Embedding input must not be blank")

        # Validate the wire payload before SDK model coercion.
        response = await self._request(
            self._client.embeddings.with_raw_response.create(
                model=self._embedding_model,
                input=input_text,
                dimensions=EMBEDDING_DIMENSIONS,
                encoding_format="float",
            )
        )
        try:
            vector = (
                _EmbeddingResponse.model_validate_json(response.http_response.content)
                .data[0]
                .embedding
            )
        except ValidationError:
            pass
        else:
            if any(vector):
                return vector
        raise OpenAIRequestFailed(OpenAIErrorKind.INVALID_OUTPUT)

    async def create_structured_response[T: BaseModel](
        self,
        input_text: str | ResponseInputParam,
        *,
        instructions: str,
        schema: type[T],
    ) -> T:
        # Keep strict schema generation, but inspect the response before parsing
        # the text so truncated JSON still reports an incomplete response.
        response = await self._request(
            self._client.responses.parse(
                model=self._model,
                input=input_text,
                instructions=instructions,
                text_format=schema,
                parse_as=None,
                store=False,
            )
        )
        if response.status == "failed":
            raise OpenAIRequestFailed(OpenAIErrorKind.FAILED)
        if response.status == "incomplete":
            raise OpenAIRequestFailed(OpenAIErrorKind.INCOMPLETE)

        content = [
            part
            for output in response.output or []
            if output.type == "message"
            for part in output.content or []
        ]
        if any(part.type == "refusal" for part in content):
            raise OpenAIRequestFailed(OpenAIErrorKind.REFUSAL)

        texts = [part.text for part in content if part.type == "output_text"]
        if response.status == "completed" and len(texts) == 1:
            try:
                return schema.model_validate_json(texts[0])
            except ValidationError:
                pass
        raise OpenAIRequestFailed(OpenAIErrorKind.INVALID_OUTPUT)

    async def close(self) -> None:
        await self._client.close()

    async def create_tool_response(
        self,
        inputs: ResponseInputParam,
        *,
        instructions: str,
        tools: list[ToolParam],
        output_format: dict,
        max_output_tokens: int,
    ) -> Response:
        response = await self._request(
            self._client.responses.create(
                model=self._model,
                input=inputs,
                instructions=instructions,
                tools=tools,
                tool_choice="auto",
                parallel_tool_calls=True,
                text={"format": output_format},
                include=["reasoning.encrypted_content"],
                max_output_tokens=max_output_tokens,
                store=False,
            )
        )
        if response.status == "failed":
            raise OpenAIRequestFailed(OpenAIErrorKind.FAILED)
        if response.status == "incomplete":
            raise OpenAIRequestFailed(OpenAIErrorKind.INCOMPLETE)
        if response.status != "completed":
            raise OpenAIRequestFailed(OpenAIErrorKind.INVALID_OUTPUT)
        return response
