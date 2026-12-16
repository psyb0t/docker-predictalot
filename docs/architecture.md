---
description: See which processes serve forecasts, how Sundial runs with isolated dependencies, and when model weights load into memory.
---

# Architecture

## Multi-venv sidecar pattern

Chronos-2, TimesFM 2.5, Moirai-2, Toto-1, and Kronos Base live in the **main Python venv** at `/opt/venv`. They share `torch==2.4.1`, `transformers==4.57.6`, etc. — a single resolved dependency tree.

Sundial (`sundial-base-128m`) runs in its **own venv at `/opt/sundial-venv`** because Sundial's model code uses `transformers==4.40.1` internals (`DynamicCache.seen_tokens`, `get_max_length`, `get_usable_length`, plus a 4D-mask shape change) that were removed in transformers 4.42+. Shimming them from the outside breaks deeper inside transformers itself.

```
                  /tmp/predictalot/sundial.sock
                              │
┌──────────────────┐          │          ┌──────────────────┐
│ main predictalot │ ─────────┴────────► │ sundial worker   │
│ /opt/venv        │  httpx.AsyncClient  │ /opt/sundial-venv│
│ transformers 4.57│  (unix-domain HTTP) │ transformers 4.40│
│ chronos / timesfm│                     │ sundial deps     │
│ moirai / toto    │                     │ FastAPI worker   │
└──────────────────┘                     └──────────────────┘
        ▲                                          ▲
        │                                          │
   uvicorn :8080                              uvicorn --uds
   (public API)                            (internal only)
```

- The main service makes HTTP-over-UDS calls (`httpx.AsyncHTTPTransport(uds=...)`) to the sundial worker. From the main service's [`models/sundial.py`](https://github.com/psyb0t/docker-predictalot/blob/main/src/predictalot/models/sundial.py) it looks like any other backend (`get_model` waits for `/healthz`, `predict` POSTs to `/forecast`).
- The sundial worker is its own tiny FastAPI app ([`sundial_worker/server.py`](https://github.com/psyb0t/docker-predictalot/blob/main/sundial_worker/server.py)) — loads the model lazily, serves `/forecast`, exposes `/healthz`, and handles the bridge's internal `/unload` request by dropping its own weights and Torch caches.
- The container's entrypoint starts the sundial worker as a background process with an auto-restart loop. If the worker crashes (OOM, ImportError, whatever) the loop relaunches it within ~2 seconds; mid-restart requests get 503 until it's back.

**This pattern is reusable.** Any future model with version conflicts that can't be shimmed drops in the same way: create `/opt/<name>-venv` with its own deps, write `<name>_worker/server.py`, add a thin `models/<name>.py` in the main service that talks to it via httpx-over-UDS, register in the entrypoint's restart loop.

Trade-offs:
- ✅ Clean dep isolation — Python import conflicts are impossible across venvs.
- ✅ Reusable pattern for the next conflicted model.
- ❌ Image size: sundial venv is ~2GB on its own (its own torch + transformers + numpy). Couldn't share via symlinks because uv's resolver clobbers them on dep updates.
- ❌ Two processes per container — small operational complexity, visible in `ps`.

## Where each family lives

| Surface | Process | Venv | Deps |
|---|---|---|---|
| `/v1/timeseries/{univariate,multivariate,covariates*}` | main uvicorn | `/opt/venv` | torch, chronos-forecasting, timesfm, uni2ts (moirai), toto-ts |
| `/v1/timeseries/ohlcv` | main uvicorn | `/opt/venv` | torch and the bundled Kronos inference code |
| `/v1/timeseries/samples` (Toto path) | main uvicorn | `/opt/venv` | same |
| `/v1/timeseries/samples` (sundial path) | main uvicorn → sundial worker | bridge venv → `/opt/sundial-venv` | sundial pinned transformers 4.40 |
| `/v1/tabular/*` | main uvicorn | `/opt/venv` | lightgbm, xgboost, scikit-learn (lazy-imported) |
| `/mcp` | main uvicorn | `/opt/venv` | MCP Python SDK |

## Tabular backend lazy loading

Tabular backends are **lazy-imported** at first `/v1/tabular/forecast` (or `/train`) call:

- `predictalot.models.__init__` only eagerly imports the foundation-model modules. The 9 tabular backend modules are referenced by string in `_TABULAR_MODULE_NAMES`.
- On `get_tabular_backend(slug)`, `importlib.import_module()` imports the backend on demand and caches it for the process lifetime.
- This means a dev image that doesn't ship lightgbm / xgboost / sklearn can still `import predictalot.models` for unrelated tests. The production image installs the heavy ML stack and pays no extra cost.

## CPU vs CUDA images

| Image | Tag | Platforms | Notes |
|---|---|---|---|
| CPU | `psyb0t/predictalot:latest` | amd64 only | PyTorch CPU wheels (pytorch.org's CPU index has no manylinux aarch64 wheel at the pinned `torch==2.4.1+cpu`). |
| CUDA | `psyb0t/predictalot:latest-cuda` | amd64 only | PyTorch CUDA 12.4 wheels on CUDA 12.6 runtime base. Needs `--gpus all` + NVIDIA driver on host. CUDA on arm64 is a different stack (Jetson L4T / SBSA) and not on the menu. |

Both images are self-sufficient — same source, same API, same env vars. Pick the one that matches your host. The CUDA image also runs on CPU if `--gpus` isn't passed (useful for debugging).

## Foundation-model teardown

The main service owns the lifecycle lock for every foundation model. Explicit unload and idle cleanup only claim models with no active forecast. A per-request `unload: true` waits for every concurrent forecast using that same model before it tears down. Global Torch cleanup runs only after every foundation forecast is idle, so one model's teardown cannot disrupt another model's live request.

Dropping model memory means clearing model and wrapper references, running Python garbage collection, resetting Torch compiler caches, and releasing CUDA cache and IPC allocations. Python cannot safely unload the loaded Torch native extension from a live process. That extension contains runtime code, not retained model weights.

## Multi-stage build

- **Builder stage** — installs uv, syncs lightweight deps from `uv.lock` (frozen), installs the heavy ML stack from hash-locked `requirements-{cpu,cuda}.txt`, builds the sundial sidecar venv. Build-time only.
- **Runtime stage** — copies `/opt/venv` + `/opt/sundial-venv` + `src/` + entrypoint. No build tools, no source-only deps, no scratch directories. Strips ~1GB from the final image.

The hash-locked `requirements-{cpu,cuda}.txt` files are generated by `scripts/compile-deps.sh` and committed to the repo. The Docker build refuses to re-resolve at install time (`--require-hashes`) — every byte that lands in the image is verified against a committed hash. Pair this with the `[tool.uv] exclude-newer` age-gate in `pyproject.toml` and you get: pin-by-hash + age-gate at lockfile-generation time + hash-verify at install time. A registry that swaps the bytes under an existing version number fails the install, not the runtime.

## Image releases

The shared code workflow runs lint and tests on branch pushes and pull requests.
Default-branch pushes build and scan both images and publish commit SHA tags.
A version tag waits for the successful default-branch run for its commit and
promotes those CPU and CUDA images to versioned tags without rebuilding them.

## Healthcheck

`/healthz` is the only un-authenticated endpoint. Used by:
- Docker `HEALTHCHECK` directive
- Kubernetes liveness / readiness probes
- The integration test harness (waits for /healthz before proceeding)

Returns `{"status": "ok"}` once uvicorn has booted; doesn't say anything about which backends are loaded (use the per-type `/models` listings for that).
