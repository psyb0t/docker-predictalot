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
