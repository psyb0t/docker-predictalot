# Predictalot

Predictalot serves zero-shot time-series forecasts and trained tabular models over HTTP. MCP exposes the foundation forecasts.

- Read [the architecture guide](docs/architecture.md) before changing model backends, storage, lifecycle, or deployment.
- Keep HTTP routes under `src/predictalot/routers/` and foundation model implementations under `src/predictalot/models/`.
- Run `make check` for lint and unit tests. Run `make test-integration` for Docker-backed inference with real weights.
- Update the API docs and changelog for user-visible changes. Keep upstream model and inference-code licenses with the backend.
