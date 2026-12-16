---
title: Python client
description: Generate and install the Python client from Predictalot's OpenAPI document, then make an authenticated forecast against your server.
---

# Python client

The Python client and [REST reference](api.md) use the same [OpenAPI document](https://psyb0t.github.io/docker-predictalot/reference/openapi.json). The client runs separately from the service and needs only its HTTP and schema dependencies.

## Install

In a virtual environment, install the source distribution built by the documentation workflow.

```bash
uv pip install "predictalot-client @ https://psyb0t.github.io/docker-predictalot/reference/predictalot-client.tar.gz"
```

To build from a checkout, run `make python-client` in the [Predictalot repository](https://github.com/psyb0t/docker-predictalot). It validates the OpenAPI file, generates the client and writes a wheel and source distribution to `dist/python-client/`.

## Make a forecast

Start [Predictalot](install.md), export its token as `PREDICTALOT_AUTH_TOKENS`, and run the following.

```python
import os

from predictalot_client import (
    ApiClient,
    Configuration,
    ForecastConfig,
    UnivariateApi,
    UnivariateRequest,
)

settings = Configuration(
    host="http://127.0.0.1:8080",
    access_token=os.environ["PREDICTALOT_AUTH_TOKENS"],
)
request = UnivariateRequest(
    model="chronos-2",
    context=[[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]],
    config=ForecastConfig(horizon=5),
)

with ApiClient(settings) as client:
    forecast = UnivariateApi(client).forecast_univariate(request)
    print(forecast.median)
```

For remote deployments, set `host` to the server's base URL. The client sends the token in the bearer header.
