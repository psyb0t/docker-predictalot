"""Kronos forecasts over named, timestamped market candles."""

import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from .. import dispatch, models, types
from ..auth import check_bearer
from ..ohlcv import OHLCVBatchRequest, OHLCVBatchResponse, OHLCVRequest, OHLCVResponse
from ._common import build_type_models_response

log = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/timeseries/ohlcv", tags=["ohlcv"])


@router.post(
    "/forecast",
    response_model=OHLCVResponse,
    response_model_exclude_none=True,
    dependencies=[Depends(check_bearer)],
)
async def post_forecast(body: OHLCVRequest) -> dict[str, Any]:
    try:
        return await dispatch.dispatch_ohlcv(body)
    except (RuntimeError, ValueError, OSError) as exc:
        log.exception("OHLCV forecast failed")
        raise HTTPException(status_code=503, detail="OHLCV forecast failed") from exc


@router.post(
    "/forecast/batch",
    response_model=OHLCVBatchResponse,
    response_model_exclude_none=True,
    dependencies=[Depends(check_bearer)],
)
async def post_forecast_batch(body: OHLCVBatchRequest) -> dict[str, Any]:
    try:
        return await dispatch.dispatch_ohlcv_batch(body)
    except (RuntimeError, ValueError, OSError) as exc:
        log.exception("OHLCV batch forecast failed")
        raise HTTPException(status_code=503, detail="OHLCV batch forecast failed") from exc


@router.get("/models", dependencies=[Depends(check_bearer)])
def list_models() -> dict[str, Any]:
    return build_type_models_response(types.TYPE_OHLCV, models)
