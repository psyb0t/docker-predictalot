# predictalot

[![CI](https://github.com/psyb0t/docker-predictalot/actions/workflows/pipeline.yml/badge.svg?branch=main)](https://github.com/psyb0t/docker-predictalot/actions/workflows/pipeline.yml)
[![version](https://raw.githubusercontent.com/psyb0t/docker-predictalot/badges/version.svg)](https://github.com/psyb0t/docker-predictalot/releases)
[![license](https://raw.githubusercontent.com/psyb0t/docker-predictalot/badges/license.svg)](LICENSE)
[![Docker Pulls](https://img.shields.io/docker/pulls/psyb0t/predictalot?style=flat-square)](https://hub.docker.com/r/psyb0t/predictalot)

Self-hosted zero-shot time-series forecasting over REST and MCP. Forecast
timestamped OHLCV candles with Kronos Base, or train tabular models on your
own features and serve predictions through REST.

[Documentation site](https://psyb0t.github.io/docker-predictalot/) · [Browse the documentation source](docs/index.md) · [Changelog](CHANGELOG.md)

## Contents

- [Quick start](#quick-start)
- [Documentation](#documentation)
- [Agent integrations](#agent-integrations)
  - [Claude Code](#claude-code)
  - [Codex](#codex)
  - [OpenClaw](#openclaw)
- [Support](#support)
- [License](#license)

## Quick start

Set `PREDICTALOT_AUTH_TOKENS` in your shell, then start the CPU image.

```bash
mkdir -p "$HOME/predictalot-models"
docker run -d --name predictalot \
  -v "$HOME/predictalot-models:/models" \
  -e PREDICTALOT_AUTH_TOKENS \
  -e PREDICTALOT_DEVICE=cpu \
  -p 127.0.0.1:8080:8080 \
  psyb0t/predictalot:latest

curl -fsS http://127.0.0.1:8080/healthz
```

## Documentation

[Read the documentation](https://psyb0t.github.io/docker-predictalot/) for
CPU and CUDA setup, model selection, and working examples.

| Guide | What it covers |
| --- | --- |
| [REST API](https://psyb0t.github.io/docker-predictalot/rest-api/) | Authentication, requests, responses, and the OpenAPI download |
| [Python client](https://psyb0t.github.io/docker-predictalot/python-client/) | Install the generated Python package and run a forecast |
| [Time-series forecasts](https://psyb0t.github.io/docker-predictalot/timeseries/) | Forecast types, compatible backends, and ensembles |
| [Kronos OHLCV](https://psyb0t.github.io/docker-predictalot/ohlcv/) | Timestamped candle forecasts |
| [Tabular models](https://psyb0t.github.io/docker-predictalot/tabular/) | Train, store, predict, and combine supervised models |
| [MCP tools](https://psyb0t.github.io/docker-predictalot/mcp/) | Call foundation forecasts from MCP clients |

## Agent integrations

The [skill](.agents/skills/predictalot) works in any agent that reads `.agents/skills/` (such as [peen](https://github.com/psyb0t/peen)), and
installs natively in the clients below.

### Claude Code

```bash
claude plugin marketplace add psyb0t/agents
claude plugin install predictalot@psyb0t
```

Claude Code prompts for the predictalot URL and, if auth is enabled, the token — the token is
stored in your OS keychain.

### Codex

```bash
codex plugin marketplace add psyb0t/agents
codex plugin add predictalot@psyb0t
```

Installed via the marketplace, the skill invokes as `$predictalot:predictalot`. Codex also picks
the skill up automatically, with no install, in any repo containing `.agents/skills/` — there it
invokes as plain `$predictalot`.

### OpenClaw

The skill is published to ClawHub on every release:

```bash
openclaw skills install @psyb0t/predictalot
```

For MCP clients that speak local stdio, the [`@psyb0t/predictalot`](.agents/plugins/predictalot)
plugin bridges to predictalot's `/mcp` endpoint:

```bash
openclaw plugins install clawhub:@psyb0t/predictalot
```

Then set `PREDICTALOT_URL` (and `PREDICTALOT_AUTH_TOKENS` if the server requires one).

## Support

[GitHub Sponsors](https://github.com/sponsors/psyb0t) · [Monero](https://github.com/psyb0t/sponsors#monero-xmr)

<a href="https://www.buymeacoffee.com/psyb0t"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-blue.png" alt="Buy Me a Coffee" height="60" width="217"></a>

## License

Code: WTFPL (see `LICENSE`). The MCP plugin under `.agents/plugins/predictalot/` is MIT (its own LICENSE).
Foundation models retain their upstream licenses — chronos-2 / timesfm-2.5 / toto-1 / sundial-base-128m: Apache 2.0; moirai-2: CC-BY-NC-4.0 (non-commercial); Kronos code, Base weights and tokenizer: MIT. Tabular backends use their upstream licenses — lightgbm / xgboost / scikit-learn: permissive. Review each before commercial use.
