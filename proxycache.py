# proxycache.py
# -*- coding: utf-8 -*-

"""
Uvicorn entry point.
"""

import os

import uvicorn

from app import app
from config import PORT, LOG_LEVEL

if __name__ == "__main__":
    # Graceful shutdown on Ctrl+C (SIGINT) / SIGTERM:
    # - First signal: uvicorn stops accepting new connections and waits for
    #   in-flight requests to finish (up to GRACEFUL_SHUTDOWN_TIMEOUT s). In-flight
    #   streams complete normally, so their KV caches still get saved before the
    #   app's lifespan shutdown handler runs.
    # - Second signal: uvicorn force-exits immediately (no drain, no cleanup).
    # - The timeout is the safety net for requests stuck waiting on a slot (the
    #   slot-acquire poll can block up to CACHE_HIT_WAIT_EMA_MAX_TIMEOUT s).
    #   Set to 0 to wait forever (default uvicorn behaviour).
    graceful = int(os.getenv("GRACEFUL_SHUTDOWN_TIMEOUT", "120"))
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT,
        log_level=LOG_LEVEL.lower(),
        timeout_graceful_shutdown=graceful if graceful > 0 else None,
    )
