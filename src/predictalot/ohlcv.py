"""Timestamped candle forecast input and output types."""

from datetime import datetime
from typing import Annotated, Final, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat, model_validator

KRONOS_BASE: Final = "kronos-base"
MAX_CONTEXT = 512
MAX_HORIZON = 128
MAX_SAMPLES = 16
Timestamp = Annotated[datetime, AwareDatetime]


class Candle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time: Timestamp
    open: FiniteFloat
    high: FiniteFloat
    low: FiniteFloat
    close: FiniteFloat
    volume: FiniteFloat | None = None
    amount: FiniteFloat | None = None


class OHLCVRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    model: Literal["kronos-base"] = KRONOS_BASE
    context: Annotated[list[Candle], Field(min_length=2, max_length=MAX_CONTEXT)]
    future_timestamps: Annotated[
        list[Timestamp], Field(alias="futureTimestamps", min_length=1, max_length=MAX_HORIZON)
    ]
    num_samples: Annotated[int, Field(alias="numSamples", ge=1, le=MAX_SAMPLES)] = 1
    unload: bool = False

    @model_validator(mode="after")
    def validate_series(self) -> "OHLCVRequest":
        times = [candle.time for candle in self.context] + self.future_timestamps
        if any(left >= right for left, right in zip(times, times[1:])):
            raise ValueError("candle and future timestamps must be strictly increasing")
        for candle in self.context:
            if (
                min(candle.open, candle.close) < candle.low
                or max(candle.open, candle.close) > candle.high
            ):
                raise ValueError("open and close must be inside the candle's low and high")
        for field in ("volume", "amount"):
            values = [getattr(candle, field) for candle in self.context]
            present = [value for value in values if value is not None]
            if present and (len(present) != len(values) or min(present) < 0):
                raise ValueError(f"{field} must be omitted or nonnegative on every candle")
        if self.context[0].amount is not None and self.context[0].volume is None:
            raise ValueError("amount requires volume")
        return self


class OHLCVResponse(BaseModel):
    model: str
    horizon: int
    forecast: list[Candle]
