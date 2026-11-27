#!/bin/bash
# run-proxycache.sh — run the Go proxycache with this box's configuration.
#
# Drop-in replacement for my-ai-server/proxycache.sh (the Python service): same
# listen port, same backend, and the same META_DIR, so the KV cache entries the
# Python service already wrote stay reachable.
#
# Build the binary first:
#   go build -o proxycache-linux ./cmd/proxycache
#
# Every value below can be overridden from the environment, e.g.
#   PORT=9999 ./run-proxycache.sh
set -euo pipefail
cd "$(dirname "$0")"

BIN="${PROXYCACHE_BIN:-./proxycache-linux}"
if [ ! -x "$BIN" ]; then
    echo "error: $BIN not found — run: go build -o proxycache-linux ./cmd/proxycache" >&2
    exit 1
fi

# Port the proxy listens on (8181, as the Python service; llama-swap owns 8081).
export PORT="${PORT:-8181}"

# llama-swap in front of the local llama-server instances. cache_dir is the
# directory llama.cpp is started with (--slot-save-path); it must be a local
# path the proxy can read and write. (Kept in its own variable: bash would end
# a ${VAR:-default} expansion at the first unbalanced '}' in the JSON.)
DEFAULT_BACKENDS='[{"url":"http://127.0.0.1:8081","cache_dir":"/home/matt/code/my-ai-server/llama-cache"}]'
export BACKENDS="${BACKENDS:-$DEFAULT_BACKENDS}"

# llama-swap routing: slot save/restore go through /upstream/{model}/slots/{id}.
export BACKEND_MODE="${BACKEND_MODE:-llama-swap}"

# Default model ID for requests that omit one.
export MODEL_ID="${MODEL_ID:-deepseek-v4-flash}"

# Slot save/restore is fast; a chat completion can take many minutes.
export SLOT_TIMEOUT="${SLOT_TIMEOUT:-300}"
export REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-6000}"

# Parity with the Python service this replaces:
# - LCP_TH 0.2 (the Go default is 0.4, which would change cache-hit selection).
# - CACHE_SAVE_CTX_THRESHOLD 1.0: Python deliberately dropped the "skip saving
#   when the prompt is a large fraction of n_ctx" rule. The Go default (0.7)
#   would refuse to save exactly the long prompts that the shared Inkling cache
#   namespace exists to reuse.
export LCP_TH="${LCP_TH:-0.2}"
export CACHE_SAVE_CTX_THRESHOLD="${CACHE_SAVE_CTX_THRESHOLD:-1.0}"

# KV cache metadata. Point this at the directory the Python service used so its
# existing entries (including the inkling cache_group ones) remain usable.
export META_DIR="${META_DIR:-/home/matt/code/proxycache/kv_meta}"

# Size-based rerouting (see routing.go). A prompt that no longer fits a model's
# own context is served by its larger-context sibling instead of being rejected.
# Token counts come from the backend's /tokenize; the reserve is capped at 8192
# so a client sending max_tokens=32768 does not push a 230k-token prompt onto the
# long-context model. cache_group: both Inkling builds run the same weights with
# the same KV quantization, so they share one on-disk KV namespace — a rerouted
# request restores the prefix instead of re-prefilling it.
DEFAULT_ROUTE_RULES='{"inkling-2-mini": {"target": "inkling-2-mini-524k", "reserve_tokens": 8192, "cache_group": "inkling"}, "inkling-2-mini-524k": {"cache_group": "inkling"}}'
export ROUTE_RULES="${ROUTE_RULES:-$DEFAULT_ROUTE_RULES}"

exec "$BIN"
