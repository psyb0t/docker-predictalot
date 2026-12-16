"""Timestamped candle forecast input and output types."""

from datetime import datetime
from typing import Annotated, Final, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from pydantic.alias_generators import to_camel

KRONOS_BASE: Final = "kronos-base"
MAX_CONTEXT = 512
MAX_HORIZON = 128
MAX_SAMPLES = 16
MIN_CONTEXT = 2
MAX_BATCH_SIZE = 8
MIN_TEMPERATURE = 0.0001
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_K = 0
DEFAULT_TOP_P = 0.9
DEFAULT_CLIP = 5.0
MAX_FLOAT32 = 3.402823466e38
_WIRE_CONFIG = ConfigDict(alias_generator=to_camel, extra="forbid", populate_by_name=True)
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


class KronosSettings(BaseModel):
    """Options for the Kronos inference backend."""

    model_config = _WIRE_CONFIG

    temperature: Annotated[
        FiniteFloat, Field(ge=MIN_TEMPERATURE, description="Token sampling temperature.")
    ] = DEFAULT_TEMPERATURE
    top_k: Annotated[
        int, Field(ge=0, description="Keep the k most likely tokens. Zero disables this filter.")
    ] = DEFAULT_TOP_K
    top_p: Annotated[
        FiniteFloat, Field(gt=0, le=1, description="Nucleus sampling probability.")
    ] = DEFAULT_TOP_P
    clip: Annotated[
        FiniteFloat,
        Field(
            gt=0, le=MAX_FLOAT32, description="Clip normalized input at plus or minus this value."
        ),
    ] = DEFAULT_CLIP
    max_context: Annotated[
        int,
        Field(
            ge=MIN_CONTEXT, le=MAX_CONTEXT, description="Rolling token window during generation."
        ),
    ] = MAX_CONTEXT
    verbose: Annotated[bool, Field(description="Write generation progress to service logs.")] = (
        False
    )


class OHLCVForecastConfig(BaseModel):
    model_config = _WIRE_CONFIG

    context_length: Annotated[
        int | None,
        Field(ge=MIN_CONTEXT, le=MAX_CONTEXT, description="Keep at most this many recent candles."),
    ] = None
    extra: KronosSettings = Field(
        default_factory=KronosSettings, description="Backend-specific inference settings."
    )


class OHLCVSeries(BaseModel):
    model_config = _WIRE_CONFIG

    context: Annotated[list[Candle], Field(min_length=MIN_CONTEXT, max_length=MAX_CONTEXT)]
    future_timestamps: Annotated[list[Timestamp], Field(min_length=1, max_length=MAX_HORIZON)]

    @model_validator(mode="after")
    def validate_series(self) -> Self:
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


class OHLCVOptions(BaseModel):
    model_config = _WIRE_CONFIG

    model: Literal["kronos-base"] = KRONOS_BASE
    num_samples: Annotated[int, Field(ge=1, le=MAX_SAMPLES)] = 1
    unload: bool = False
    config: OHLCVForecastConfig = Field(default_factory=OHLCVForecastConfig)

    def validate_horizon(self, horizon: int) -> None:
        if horizon > self.config.extra.max_context:
            raise ValueError("the forecast horizon must fit inside config.extra.maxContext")


class OHLCVRequest(OHLCVSeries, OHLCVOptions):
    @model_validator(mode="after")
    def validate_horizon_length(self) -> "OHLCVRequest":
        self.validate_horizon(len(self.future_timestamps))
        return self


class OHLCVBatchRequest(OHLCVOptions):
    series: Annotated[list[OHLCVSeries], Field(min_length=1, max_length=MAX_BATCH_SIZE)]

    @model_validator(mode="after")
    def validate_batch(self) -> "OHLCVBatchRequest":
        horizon = len(self.series[0].future_timestamps)
        self.validate_horizon(horizon)
        if any(len(series.future_timestamps) != horizon for series in self.series):
            raise ValueError("all batch series must have the same forecast horizon")
        limit = self.config.context_length or MAX_CONTEXT
        lengths = {min(limit, len(series.context)) for series in self.series}
        if len(lengths) != 1:
            raise ValueError("all batch series must have the same effective context length")
        if len(self.series) * self.num_samples > MAX_SAMPLES:
            raise ValueError(f"batch size times numSamples must be at most {MAX_SAMPLES}")
        return self


class OHLCVResponse(BaseModel):
    model: str
    horizon: int
    forecast: list[Candle]


class OHLCVBatchResponse(BaseModel):
    model: str
    horizon: int
    forecasts: list[list[Candle]]
