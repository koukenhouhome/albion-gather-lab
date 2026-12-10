"""Base class shared by every contract model."""

from pydantic import BaseModel, ConfigDict


class ContractModel(BaseModel):
    """Immutable, strict model: no extra keys, no silent type coercion (e.g. "1" -> 1, True -> 1).

    Strict mode still accepts the natural JSON forms (strings for enums, arrays for tuples), so
    every record survives a JSON round trip unchanged.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
