"""Kronos-base point forecasts for timestamped market candles."""

from __future__ import annotations

import asyncio
import math
import time
from datetime import timezone
from pathlib import Path
from typing import Any

from .. import storage
from ..device import resolve_device
from ..ohlcv import KRONOS_BASE, MAX_CONTEXT, Candle, OHLCVRequest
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


def _predict_sync(predictor: Any, request: OHLCVRequest) -> list[Candle]:
    import pandas as pd

    columns = [
        *_PRICE_COLUMNS,
        *(name for name in ("volume", "amount") if getattr(request.context[0], name) is not None),
    ]
    frame = pd.DataFrame(
        [{name: getattr(candle, name) for name in columns} for candle in request.context]
    )
    future = [stamp.astimezone(timezone.utc) for stamp in request.future_timestamps]
    forecast = predictor.predict(
        df=frame,
        x_timestamp=pd.Series(pd.to_datetime([c.time for c in request.context], utc=True)),
        y_timestamp=pd.Series(pd.to_datetime(future, utc=True)),
        pred_len=len(future),
        sample_count=request.num_samples,
        verbose=False,
    )
    values = forecast[columns].to_dict("records")
    if len(values) != len(future) or any(
        not math.isfinite(value) for row in values for value in row.values()
    ):
        raise RuntimeError("Kronos returned an invalid forecast")
    return [Candle(time=stamp, **row) for stamp, row in zip(future, values, strict=True)]


async def predict_ohlcv(request: OHLCVRequest) -> dict[str, Any]:
    global _last_used
    predictor = await get_model()
    async with _lock:
        # Keep the lifecycle lease until Torch exits, even if the request is cancelled.
        task = asyncio.create_task(asyncio.to_thread(_predict_sync, predictor, request))
        try:
            forecast = await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.wait({task})
            if not task.cancelled():
                task.exception()
            raise
        finally:
            _last_used = time.monotonic()
    return {
        "model": SLUG,
        "horizon": len(forecast),
        "forecast": [candle.model_dump(mode="json", exclude_none=True) for candle in forecast],
    }
