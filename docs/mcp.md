---
description: Connect an MCP client and discover the Predictalot foundation-model tools for quantiles, sample paths, and Kronos market candles.
---

# MCP — `/mcp`

Connect your MCP client to `http://127.0.0.1:8080/mcp` using streamable HTTP. Send the same bearer token you use for REST. Clients that cannot set headers can use the `apiToken` query parameter. Use the named tools below for foundation forecasts. The [tabular API](tabular.md) uses REST.

## Tool naming

- `forecast_<type>_<model>` — single-model forecast. Examples: `forecast_univariate_chronos_2`, `forecast_multivariate_moirai_2`, `forecast_samples_toto_1`.
- `forecast_<type>_ensemble` — per-type weighted ensemble. One per type (6 total).
- `list_<type>_models` — per-type runtime listing.
- `unload_models` — releases every resident foundation model and its runtime caches. It reports an error if a foundation forecast is active.

Model slug dashes/dots become underscores in the tool name (`sundial-base-128m` → `sundial_base_128m`, `timesfm-2.5` → `timesfm_2_5`).

## Per-type tool matrix

| Type | Per-model tools | Ensemble | List |
|---|---|---|---|
| univariate | `forecast_univariate_chronos_2`, `..._timesfm_2_5`, `..._moirai_2`, `..._toto_1`, `..._sundial_base_128m` | `forecast_univariate_ensemble` | `list_univariate_models` |
| multivariate | `forecast_multivariate_chronos_2`, `..._moirai_2`, `..._toto_1` | `forecast_multivariate_ensemble` | `list_multivariate_models` |
| covariates-past | `forecast_covariates_past_chronos_2`, `..._moirai_2` | `forecast_covariates_past_ensemble` | `list_covariates_past_models` |
| covariates-future | `forecast_covariates_future_chronos_2` | `forecast_covariates_future_ensemble` | `list_covariates_future_models` |
| covariates (past + future) | `forecast_covariates_both_chronos_2` | `forecast_covariates_both_ensemble` | `list_covariates_both_models` |
| samples | `forecast_samples_toto_1`, `forecast_samples_sundial_base_128m` | `forecast_samples_ensemble` | `list_samples_models` |
| OHLCV | `forecast_ohlcv_kronos_base`, `forecast_ohlcv_batch_kronos_base` | None | `list_ohlcv_models` |

## Args per tool

Args mirror the HTTP body, flattened to keyword arguments:

- **OHLCV** tools take a single `request` argument containing the [single-series or batch forecast body](ohlcv.md).

- **quantile types** (univariate / multivariate / all covariates variants):
  ```
  context, horizon, quantile_levels=None, context_length=None, unload=False
  ```
  (covariate variants add `past_covariates` and/or `future_covariates`)
- **samples**:
  ```
  context, horizon, num_samples=None, context_length=None, unload=False
  ```
- **every `forecast_<type>_ensemble`**: same args as the per-model tool minus `model`, plus `weights: dict[str, float] | None = None`.

> Named per-(type, model) tools (not one polymorphic `forecast(type=..., model=...)`) — LLM agents discover and pick named capabilities more reliably than they pick a pair of enum arguments.

## Why no MCP for tabular yet?

The tabular surface is stateful: you train under a `modelId` then forecast against it later. MCP's tool-discovery model assumes stateless tools, so tabular fits awkwardly until we ship either:

1. Session-scoped MCP state, or
2. A "submit features and a backend slug, get an inline one-shot direction/value/quantile prediction" composite endpoint.

Until then, point your MCP-enabled clients at the FM tools and use plain HTTP for tabular.
