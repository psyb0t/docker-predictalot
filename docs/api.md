---
title: REST API
slug: /rest-api
description: Use bearer authentication, discover available models, and forecast a series from the Predictalot REST API. Download the OpenAPI contract.
---

# REST API

[Start your server](install.md), then run these examples in the same shell. The URLs assume the default local port. For a server behind a reverse proxy, use its HTTPS base URL.

Send `Authorization: Bearer <token>` to protected routes. The health endpoint is public. Clients without custom header support can use the legacy `apiToken` query parameter. Prefer the header because URLs can appear in request logs.

Set the base URL for snippets in the generated reference. When a snippet reads
`@request.json`, save a body that matches its request schema to that file.

```bash
export PREDICTALOT_URL=http://127.0.0.1:8080
```

## Find available models

```bash
curl -fsS http://127.0.0.1:8080/v1/timeseries/univariate/models \
  -H "Authorization: Bearer $PREDICTALOT_AUTH_TOKENS"
```

## Forecast a series

```bash
curl -fsS http://127.0.0.1:8080/v1/timeseries/univariate/forecast \
  -H "Authorization: Bearer $PREDICTALOT_AUTH_TOKENS" \
  -H 'Content-Type: application/json' \
  --data '{
    "model": "chronos-2",
    "context": [[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]],
    "config": {"horizon": 5}
  }'
```

The response contains the median forecast and quantiles for each input series. For candle forecasts, send named OHLC fields and future timestamps as shown in the [Kronos guide](ohlcv.md). To train a supervised model on your own input columns, follow the [tabular guide](tabular.md).

## Reference and downloads

Choose an operation under **REST API** in the sidebar for request fields, response schemas and curl examples. See the [error contract](errors.md) for runtime errors.

[Download OpenAPI JSON](https://psyb0t.github.io/docker-predictalot/reference/openapi.json) or use the [generated Python client](python-client.md). The [MCP guide](mcp.md) documents the separate tool protocol.
