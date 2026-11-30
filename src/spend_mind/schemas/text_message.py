from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from spend_mind.schemas.expense_analytics_chat import ExpenseAnalyticsAnswer
from spend_mind.schemas.expense_extraction import (
    ExpenseClarification,
    ExpenseRecognized,
)


class TextIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal["expense", "analytics", "unknown"]


class TextExpenseResult(BaseModel):
    intent: Literal["expense"] = "expense"
    result: Annotated[
        ExpenseRecognized | ExpenseClarification, Field(discriminator="outcome")
    ]


class TextAnalyticsResult(BaseModel):
    intent: Literal["analytics"] = "analytics"
    result: ExpenseAnalyticsAnswer


class UnknownTextResult(BaseModel):
    intent: Literal["unknown"] = "unknown"
    answer: str


type TextMessageResult = Annotated[
    TextExpenseResult | TextAnalyticsResult | UnknownTextResult,
    Field(discriminator="intent"),
]
