"""Base class shared by every contract model."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

type NonNegativeInt = Annotated[int, Field(ge=0)]
type PositiveInt = Annotated[int, Field(gt=0)]
type Identifier = Annotated[str, Field(min_length=1)]


class ContractModel(BaseModel):
    """Immutable, strict model: no extra keys, no silent type coercion (e.g. "1" -> 1, True -> 1).

    Strict mode still accepts the natural JSON forms (strings for enums, arrays for tuples), so
    every record survives a JSON round trip unchanged. For the same reason inf and NaN are
    rejected: JSON has no such values and Pydantic would write them as null.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)
