---
description: Forecast OHLCV candles with Kronos Base using timestamped market data and future candle opening times you supply.
---

# OHLCV forecasts with Kronos Base

`POST /v1/timeseries/ohlcv/forecast` forecasts candles for one instrument. Each
input candle has an opening timestamp and named `open`, `high`, `low`, and
`close` fields. Supply the actual future candle opening times, including any
gaps in the trading schedule.

```json
{
  "model": "kronos-base",
  "context": [
    {"time": "2025-01-03T20:55:00Z", "open": 100, "high": 105, "low": 99, "close": 104},
    {"time": "2025-01-03T21:00:00Z", "open": 104, "high": 106, "low": 101, "close": 103}
  ],
  "futureTimestamps": ["2025-01-06T08:00:00Z"],
  "numSamples": 4,
  "config": {
    "contextLength": 128,
    "extra": {"temperature": 0.8, "topK": 12, "topP": 0.9}
  },
  "unload": false
}
```

Send 2 to 512 historical candles and 1 to 128 future timestamps. Timestamps
must carry a UTC offset and increase strictly across both arrays. Send
`volume` and `amount` as nonnegative values on every candle or omit them.
`amount` requires `volume`. Kronos uses zero for missing volume and estimates
missing amount from volume and mean price when volume is available. If your
feed only supplies tick counts, leave volume unset unless you've validated
those counts as an input on that feed.

The response contains `model`, `horizon`, and `forecast`. The output
timestamps are UTC and the forecast includes only the input channels you
provided. `numSamples` defaults to 1 and accepts up to 16. The response
contains the mean of the generated paths when you request more than one.

## Forecast settings

`context`, `futureTimestamps`, `numSamples`, `unload`, and `config.contextLength`
are shared request fields. Put Kronos-specific settings in `config.extra`, as with
the other forecast APIs. Omit `config` to use the original defaults. Unknown
settings inside `config.extra` return HTTP 422.

| Field | Default | Accepted values and effect |
| --- | --- | --- |
| `config.contextLength` | All supplied candles | 2 to 512. Retains the most recent candles before normalization. |
| `config.extra.temperature` | 1 | Finite number at least 0.0001. Lower values favor more likely tokens. |
| `config.extra.topK` | 0 | Nonnegative integer. Keeps only the most likely tokens. Zero disables the top-k filter and one selects the highest-probability token. |
| `config.extra.topP` | 0.9 | Greater than 0 and at most 1. Keeps tokens up to the cumulative probability cutoff. One disables the top-p filter. |
| `config.extra.clip` | 5 | Positive number representable as a 32-bit float. Clamps normalized inputs to this magnitude in either direction. |
| `config.extra.maxContext` | 512 | 2 to 512 tokens in Kronos's rolling generation window. It must cover the requested forecast horizon. |
| `config.extra.verbose` | false | Writes per-step inference progress to the server logs. |

For a greedy comparison use `numSamples: 1` and `config.extra: {"topK": 1, "topP": 1}`.
For stochastic forecasts with `numSamples > 1`, Kronos returns the mean path.

## Batch forecasts

Send `POST /v1/timeseries/ohlcv/forecast/batch` or call
`forecast_ohlcv_batch_kronos_base` over MCP. Put 1 to 8 objects in `series`.
Each object contains its own `context` and `futureTimestamps`. The top-level
`model`, `numSamples`, `config`, and `unload` apply to the entire batch.

Series must have the same forecast horizon and the same number of history
candles after applying `config.contextLength`. Their timestamps and
optional volume fields can differ. The number of series multiplied by
`numSamples` must be at most 16. The response contains `model`, `horizon`,
and `forecasts`, with one candle array per input series in the original order.

## Model lifecycle

Use `GET /v1/timeseries/ohlcv/models` to see runtime state.
`PREDICTALOT_PREFETCH=kronos-base` downloads both pinned snapshots, and
`PREDICTALOT_PRELOAD=kronos-base` loads the model on startup. By default
both happen on the first forecast. Idle unload and `unload: true` use the
same lifecycle as other foundation models.

Kronos Base is a 102.3M-parameter model. CPU and CUDA images use their existing
PyTorch runtime. The [checkpoint](https://huggingface.co/NeoQuasar/Kronos-base)
and [tokenizer](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) are MIT
licensed. Evaluate forecasts on held-out broker data before using them in
backtests or downstream decisions.
