"""OHLCV request validation, dispatch, and lifecycle contract."""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from predictalot import config, storage
from predictalot.models import kronos

_HEADERS = {"Authorization": "Bearer testtoken"}
_FORECAST = "/v1/timeseries/ohlcv/forecast"
_FORECAST_BATCH = "/v1/timeseries/ohlcv/forecast/batch"
_MODELS = "/v1/timeseries/ohlcv/models"


def _request() -> dict:
    open_bar = {"open": 100, "high": 105, "low": 99, "close": 104}
    return {
        "context": [
            {"time": "2025-01-03T20:55:00Z", **open_bar},
            {"time": "2025-01-03T21:00:00Z", **open_bar},
        ],
        "futureTimestamps": ["2025-01-06T08:00:00Z"],
    }


def test_ohlcv_auth_and_listing(client: TestClient) -> None:
    assert client.post(_FORECAST, json=_request()).status_code == 401
    assert client.get(_MODELS).status_code == 401
    models = client.get(_MODELS, headers=_HEADERS).json()["models"]
    assert [row["slug"] for row in models] == ["kronos-base"]


def test_forecast_runs_kronos_and_unloads(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request()
    request["unload"] = True
    request["config"] = {
        "contextLength": 2,
        "extra": {"temperature": 0.6, "topK": 1, "topP": 0.8, "clip": 4, "maxContext": 10},
    }
    payload = {
        "model": "kronos-base",
        "horizon": 1,
        "forecast": [{**request["context"][0], "time": request["futureTimestamps"][0]}],
    }
    predict = AsyncMock(return_value=payload)
    unload = AsyncMock()
    monkeypatch.setattr(kronos, "predict_ohlcv", predict)
    monkeypatch.setattr(kronos, "unload", unload)
    monkeypatch.setattr(kronos, "loaded", lambda: True)
    response = client.post(_FORECAST, headers=_HEADERS, json=request)
    assert response.status_code == 200, response.text
    assert response.json() == payload
    predict.assert_awaited_once()
    config_sent = predict.await_args.args[0].config
    assert config_sent.context_length == 2
    assert config_sent.extra.model_dump() == {
        "temperature": 0.6,
        "top_k": 1,
        "top_p": 0.8,
        "clip": 4,
        "max_context": 10,
        "verbose": False,
    }
    unload.assert_awaited_once()


@pytest.mark.parametrize(
    "invalid",
    [
        {"model": "kronos-small"},
        {"futureTimestamps": ["2025-01-03T21:00:00Z"]},
        {"futureTimestamps": ["2025-01-06T08:00:00"]},
        {"numSamples": 17},
        {"config": {"contextLength": 1}},
        {"config": {"extra": {"typo": 1}}},
        {"config": {"extra": {"temperature": 0}}},
        {"config": {"extra": {"topK": -1}}},
        {"config": {"extra": {"topP": 1.01}}},
        {"config": {"extra": {"clip": 0}}},
        {"config": {"extra": {"clip": 1e100}}},
        {"config": {"extra": {"maxContext": 513}}},
        {"config": {"extra": {"maxContext": 0}}},
    ],
)
def test_bad_request_does_not_invoke_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, invalid: dict
) -> None:
    predict = AsyncMock()
    monkeypatch.setattr(kronos, "predict_ohlcv", predict)
    response = client.post(_FORECAST, headers=_HEADERS, json=_request() | invalid)
    assert response.status_code == 422
    predict.assert_not_awaited()


def test_batch_order_and_unload(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    first = _request()
    second = first | {"futureTimestamps": ["2025-01-06T09:00:00Z"]}
    result = {
        "model": "kronos-base",
        "horizon": 1,
        "forecasts": [
            [{**series["context"][0], "time": series["futureTimestamps"][0]}]
            for series in (first, second)
        ],
    }
    predict = AsyncMock(return_value=result)
    unload = AsyncMock()
    monkeypatch.setattr(kronos, "predict_ohlcv_batch", predict)
    monkeypatch.setattr(kronos, "unload", unload)
    monkeypatch.setattr(kronos, "loaded", lambda: True)
    request = {"series": [first, second], "unload": True}
    assert client.post(_FORECAST_BATCH, json=request).status_code == 401
    response = client.post(_FORECAST_BATCH, headers=_HEADERS, json=request)
    assert response.status_code == 200
    assert response.json() == result
    predict.assert_awaited_once()
    unload.assert_awaited_once()


def test_batch_rejects_mismatched_shapes_and_excess_samples(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _request()
    longer = first | {"futureTimestamps": ["2025-01-06T08:00:00Z", "2025-01-06T08:05:00Z"]}
    predict = AsyncMock()
    monkeypatch.setattr(kronos, "predict_ohlcv_batch", predict)
    for payload in (
        {"series": [first, longer]},
        {"series": [first, first], "numSamples": 9},
        {"series": []},
        {"series": [first] * 9},
    ):
        assert client.post(_FORECAST_BATCH, headers=_HEADERS, json=payload).status_code == 422
    predict.assert_not_awaited()


def test_prefetch_loads_both_kronos_snapshots(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    downloads = []

    def download(*, repo_id, local_dir, revision, allow_patterns):
        downloads.append((repo_id, revision, allow_patterns))
        target = tmp_path / local_dir
        for name in allow_patterns:
            (target / name).write_bytes(b"fixture")

    monkeypatch.setattr(config, "MODEL_DIR", tmp_path)
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    paths = storage.ensure_kronos_snapshots()
    assert paths == (
        tmp_path / "kronos-base",
        tmp_path / "kronos-tokenizer-base",
    )
    assert [repo for repo, _, _ in downloads] == [
        "NeoQuasar/Kronos-base",
        "NeoQuasar/Kronos-Tokenizer-base",
    ]
    assert all(len(revision) == 40 for _, revision, _ in downloads)
    assert all(files == ["config.json", "model.safetensors"] for _, _, files in downloads)
    assert storage.ensure_kronos_snapshots() == paths
    assert len(downloads) == 2
