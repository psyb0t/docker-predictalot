---
title: Install and run
description: Start the Predictalot CPU or CUDA image, keep model weights on disk, and make an authenticated request to your own server.
---

# Install and run

You need Docker and curl. Set a token before starting the service. In Bash, this reads it without putting it into shell history.

```bash
read -rsp 'Predictalot token: ' PREDICTALOT_AUTH_TOKENS
printf '\n'
export PREDICTALOT_AUTH_TOKENS
```

## CPU

```bash
mkdir -p "$HOME/predictalot-models"
docker run -d --name predictalot \
  -v "$HOME/predictalot-models:/models" \
  -e PREDICTALOT_AUTH_TOKENS \
  -e PREDICTALOT_DEVICE=cpu \
  -p 127.0.0.1:8080:8080 \
  psyb0t/predictalot:latest
```

## CUDA

On a host with an NVIDIA GPU and the NVIDIA Container Toolkit, start the CUDA image instead.

```bash
mkdir -p "$HOME/predictalot-models"
docker run -d --name predictalot \
  --gpus all \
  -v "$HOME/predictalot-models:/models" \
  -e PREDICTALOT_AUTH_TOKENS \
  -e PREDICTALOT_DEVICE=cuda \
  -p 127.0.0.1:8080:8080 \
  psyb0t/predictalot:latest-cuda
```

## Check the server

```bash
curl -fsS http://127.0.0.1:8080/healthz
```

Expect `{"ok":true}`. Continue with the [first REST forecast](api.md), or check [model prefetch, preload and idle timeout](configuration.md#model-memory-lifecycle).
