---
title: predictalot
slug: /
description: Run zero-shot time-series forecasts and train tabular models with a self-hosted CPU or CUDA service, REST API, and MCP tools.
---

# predictalot

Run time-series forecasts and trained tabular models on your own machine. The CPU and CUDA images serve the same REST API. MCP clients can call foundation forecasts directly.

| If you want to | Start here |
| --- | --- |
| Forecast from a series of numbers without training | [Time-series forecasts](timeseries.md) |
| Forecast market candles at timestamps you supply | [OHLCV with Kronos Base](ohlcv.md) |
| Train and store a model on your own features | [Tabular models](tabular.md) |
| Call forecasts from an agent | [MCP tools](mcp.md) |
| Integrate from your application | [REST API](api.md) or [Python client](python-client.md) |

[Install Predictalot](install.md) and check `/healthz` to get started. The first request for a foundation model downloads its weights. Mount a persistent model directory to reuse them across container restarts.
