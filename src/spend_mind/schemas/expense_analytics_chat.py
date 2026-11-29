from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from spend_mind.schemas.expense_analytics import SearchText

Language = Literal["uk", "en"]
Metric = Literal[
    "total_amount_uah", "transaction_count", "average_transaction_amount_uah"
]
Clarification = Literal["period", "category", "metric", "narrow_question"]


class ExpenseAnalyticsQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[str, StringConstraints(min_length=1, max_length=2000)]

    @field_validator("question")
    @classmethod
    def validate_nonblank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be blank")
        return value


class CategorySearch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    search: SearchText | None = None


class AnalyticsAnswerPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    language: Language
    kind: Literal["summary", "groups", "comparison", "clarification"]
    metric: Metric | None
    result_refs: Annotated[list[int], Field(max_length=2)]
    clarification: Clarification | None


class ExpenseAnalyticsAnswer(BaseModel):
    outcome: Literal["answered", "clarification_required"]
    answer: str
