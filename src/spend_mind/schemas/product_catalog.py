from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator


class ProductCatalogDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    candidate_id: int | None
    product_type_id: int | None
    new_type_name: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
        ]
        | None
    )

    @model_validator(mode="after")
    def require_one_selection(self) -> Self:
        selections = (self.candidate_id, self.product_type_id, self.new_type_name)
        if sum(selection is not None for selection in selections) != 1:
            raise ValueError("Exactly one catalogue decision is required")
        return self
