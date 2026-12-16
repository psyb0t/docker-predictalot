"""Kronos-base point forecasts for timestamped market candles."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from copy import copy
from datetime import timezone
from pathlib import Path
from typing import Any

from .. import storage
from ..device import resolve_device
from ..ohlcv import (
    KRONOS_BASE,
    MAX_CONTEXT,
    Candle,
    OHLCVBatchRequest,
    OHLCVOptions,
    OHLCVRequest,
    OHLCVSeries,
)
from ..types import TYPE_OHLCV

SLUG = KRONOS_BASE
SUPPORTED_TYPES = frozenset({TYPE_OHLCV})
_PRICE_COLUMNS = ("open", "high", "low", "close")
_lock = asyncio.Lock()
_predictor: Any = None
_last_used: float | None = None


def loaded() -> bool:
    return _predictor is not None


def last_used_secs_ago() -> float | None:
    return None if _last_used is None else time.monotonic() - _last_used


def _load_sync(model_path: Path, tokenizer_path: Path) -> Any:
    from .._vendor.kronos import Kronos, KronosPredictor, KronosTokenizer

    model = Kronos.from_pretrained(str(model_path), local_files_only=True).eval()
    tokenizer = KronosTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True).eval()
    return KronosPredictor(model, tokenizer, device=resolve_device(), max_context=MAX_CONTEXT)


async def get_model() -> Any:
    global _predictor, _last_used
    async with _lock:
        if _predictor is None:
            paths = await asyncio.to_thread(storage.ensure_kronos_snapshots)
            _predictor = await asyncio.to_thread(_load_sync, *paths)
        _last_used = time.monotonic()
        return _predictor


async def unload() -> None:
    global _predictor, _last_used
    async with _lock:
        _predictor = None
        _last_used = None


def _prepare_series(
    series: OHLCVSeries, context_length: int | None
) -> tuple[Any, Any, Any, list[str]]:
    import pandas as pd

    context = series.context[-(context_length or MAX_CONTEXT) :]
    columns = [
        *_PRICE_COLUMNS,
        *(name for name in ("volume", "amount") if getattr(context[0], name) is not None),
    ]
    frame = pd.DataFrame([{name: getattr(candle, name) for name in columns} for candle in context])
    history = pd.Series(pd.to_datetime([candle.time for candle in context], utc=True))
    future = pd.Series(pd.to_datetime(series.future_timestamps, utc=True))
    return frame, history, future, columns


def _prediction_options(predictor: Any, request: OHLCVOptions) -> tuple[Any, dict[str, Any]]:
    settings = request.config.extra
    # The predictor holds shared weights. Request options only change its wrapper.
    configured = copy(predictor)
    configured.max_context = settings.max_context
    configured.clip = settings.clip
    return configured, {
        "T": settings.temperature,
        "top_k": settings.top_k,
        "top_p": settings.top_p,
        "sample_count": request.num_samples,
        "verbose": settings.verbose,
    }


def _forecast_candles(
    forecast: Any, columns: list[str], series: OHLCVSeries
) -> list[dict[str, Any]]:
    future = [stamp.astimezone(timezone.utc) for stamp in series.future_timestamps]
    values = forecast[columns].to_dict("records")
    if len(values) != len(future) or any(
        not math.isfinite(value) for row in values for value in row.values()
    ):
        raise RuntimeError("Kronos returned an invalid forecast")
    return [
        Candle(time=stamp, **row).model_dump(mode="json", exclude_none=True)
        for stamp, row in zip(future, values, strict=True)
    ]


def _predict_sync(predictor: Any, request: OHLCVRequest) -> dict[str, Any]:
    frame, history, future, columns = _prepare_series(request, request.config.context_length)
    configured, options = _prediction_options(predictor, request)
    forecast = configured.predict(
        df=frame,
        x_timestamp=history,
        y_timestamp=future,
        pred_len=len(future),
        **options,
    )
    return {
        "model": SLUG,
        "horizon": len(future),
        "forecast": _forecast_candles(forecast, columns, request),
    }


def _predict_batch_sync(predictor: Any, request: OHLCVBatchRequest) -> dict[str, Any]:
    frames, histories, futures, columns = zip(
        *(_prepare_series(series, request.config.context_length) for series in request.series),
        strict=True,
    )
    configured, options = _prediction_options(predictor, request)
    horizon = len(futures[0])
    forecasts = configured.predict_batch(
        df_list=list(frames),
        x_timestamp_list=list(histories),
        y_timestamp_list=list(futures),
        pred_len=horizon,
        **options,
    )
    return {
        "model": SLUG,
        "horizon": horizon,
        "forecasts": [
            _forecast_candles(forecast, selected_columns, series)
            for forecast, selected_columns, series in zip(
                forecasts, columns, request.series, strict=True
            )
        ],
    }


async def _run_prediction(operation: Callable[[Any], dict[str, Any]]) -> dict[str, Any]:
    global _last_used
    predictor = await get_model()
    async with _lock:
        # Keep the lifecycle lease until Torch exits, even if the request is cancelled.
        task = asyncio.create_task(asyncio.to_thread(operation, predictor))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.wait({task})
            if not task.cancelled():
                task.exception()
            raise
        finally:
            _last_used = time.monotonic()


async def predict_ohlcv(request: OHLCVRequest) -> dict[str, Any]:
    return await _run_prediction(lambda predictor: _predict_sync(predictor, request))


async def predict_ohlcv_batch(request: OHLCVBatchRequest) -> dict[str, Any]:
    return await _run_prediction(lambda predictor: _predict_batch_sync(predictor, request))
