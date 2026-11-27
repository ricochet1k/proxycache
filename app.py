# app.py

# -*- coding: utf-8 -*-

"""
KV Proxy for llama.cpp with disk save/restore:

- Big requests: LCP matching → restore from disk, then chat strictly in that slot, then save+meta.
- Small requests: free/oldest slot, no restore, no disk save/meta.
- Slot pinning is duplicated in root/options/query (via client).

Additionally:

- Slot acquisition is wrapped in a timeout to avoid hanging forever if a slot is never released.
- Streaming:
    * socket reads from llama.cpp run in a background task (reader),
      racing against a disconnect event;
    * reader pushes chunks into asyncio.Queue;
    * stream()'s finally calls _cleanup() — save (if _stream_complete),
      release, and puts a sentinel in the queue;
    * heartbeat task checks is_disconnected() every 0.5s.
- Slot pools are per-model with lazy discovery.
- Cache eviction via ring buffer in BackendSlotManager (age-first, then LRU).
"""

import asyncio
import json
import os
import time
import uuid
import logging
from enum import Enum
from typing import List, Dict, Optional, Any, Tuple

import httpx
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse

from config import (BACKENDS, WORDS_PER_BLOCK,
                    LCP_TH, MODEL_ID, PORT, DEFAULT_N_CTX,
                    ROUTE_RULES, ROUTE_RESERVE_TOKENS,
                    should_save_cache, should_skip_save_heuristic,
                    CACHE_HIT_WAIT_EMA_MIN_TIMEOUT, CACHE_HIT_WAIT_EMA_MAX_TIMEOUT,
                    CACHE_HIT_WAIT_EMA_INITIAL_TIMEOUT, CACHE_HIT_WAIT_MAX_PENDING_REQS)

import hashing as hs
import routing
from slot_manager import SlotManager, BackendSlotManager
from metrics import metrics, extract_prompt_preview
from llama_client import ResponsesTemplateUnsupported

log = logging.getLogger(__name__)

from backend_manager import backend_manager
from kv_meta_manager import kv_meta

ACQUIRE_TIMEOUT = 60.0
STREAM_QUEUE_SIZE = 16
STREAM_QUEUE_TIMEOUT = 5.0
RECOMPUTE_THRESHOLD_RATIO = 0.7

def _is_recompute(cached_tokens: int, llm_prompt_tokens: int, cache_n_tokens: int) -> bool:
    """Determine if the KV cache restore was partial/useless.

    Compares cached_tokens against min(cache_n_tokens, llm_prompt_tokens) so that
    a perfect prefix match on a shorter cache entry is not penalized.
    """
    if llm_prompt_tokens == 0:
        return False
    expected = min(cache_n_tokens, llm_prompt_tokens)
    if expected == 0:
        return False
    return cached_tokens < expected * RECOMPUTE_THRESHOLD_RATIO


class CacheHitType(str, Enum):
    """Explicit routing decision — tells downstream what to do with a slot."""
    DISK_RESTORE = "disk_restore"   # disk cache file found, restore from specific key
    SKIP = "skip"                    # pending slot hit, slot already has matching KV cache


app = FastAPI(title="Simple KV Proxy")


@app.on_event("startup")
async def startup():
    sm = SlotManager()
    await sm.init_from_disk()

    app.state.sm = sm
    app.state.executor = ThreadPoolExecutor(max_workers=2)
    log.info("Starting on port %d with %d backends: %s", PORT, len(BACKENDS), [be["url"] for be in BACKENDS])

    # Reconcile meta files on startup (remove corrupted/orphaned entries)
    backend_keys = list(backend_manager._backends.keys())
    reconciled = await kv_meta.reconcile(backend_keys)
    if reconciled > 0:
        log.info("Cleaned up %d orphaned/corrupted meta files at startup", reconciled)

    # Log startup sanity summary
    meta_count = sum(len(kv_meta.list_keys(k)) for k in backend_keys)
    cache_dirs = [k for k in backend_keys if backend_manager.get_cache_dir(k)]
    cache_files = sum(1 for k in cache_dirs for f in os.listdir(backend_manager.get_cache_dir(k)) if os.path.isfile(os.path.join(backend_manager.get_cache_dir(k), f)))
    log.info("After startup reconcile: %d meta files, %d cache files on disk", meta_count, cache_files)

    # Start liveness checker
    await backend_manager.start_liveness_checker()


@app.on_event("shutdown")
async def shutdown():
    """Lifespan shutdown, run after uvicorn's graceful drain of in-flight
    requests (so in-flight streams have already finished and saved their KV
    caches). Keep this fast and bounded: an unguarded httpx aclose() on a
    half-open connection can hang shutdown forever."""
    await backend_manager.stop_liveness_checker()
    executor = getattr(app.state, "executor", None)
    try:
        await asyncio.wait_for(backend_manager.close(), timeout=10.0)
    except asyncio.TimeoutError:
        log.warning("Timed out closing backend HTTP clients after 10s — forcing exit")
    if executor:
        executor.shutdown(wait=False)


@app.get("/v1/models")
async def models():
    discovered = backend_manager._discovered_models
    models_list = []
    for name, info in discovered.items():
        entry = {"id": name, "object": "model", "owned_by": "synthetic" if info.synthetic else "backend", "n_ctx": info.n_ctx}
        if info.alias_of:
            # Lets discovery clients apply the canonical model's metadata
            # (capabilities, context) to the alias instead of defaults.
            entry["alias_of"] = info.alias_of
        models_list.append(entry)
    min_ctx = min(m.n_ctx for m in discovered.values()) if discovered else DEFAULT_N_CTX
    models_list.append({"id": "any", "object": "model", "owned_by": "proxycache", "n_ctx": min_ctx})
    return {"data": models_list}


# ── Slot acquisition helpers (routing decision executed here) ──────────


async def _acquire_slot_for_request(
    sm: SlotManager,
    candidate_backends: list[tuple[str, str]],
    restore_backend: Optional[str],
    canonical_name: str,
    hit_type: Optional[CacheHitType],
    restore_key: Optional[str],
    backend_blocks: Dict[str, List[str]],
) -> Tuple[Tuple[str, str, int], Optional[bool], Dict, Optional[List[str]]]:
    """Acquire a slot, trying cache backend first then fallbacks.

    Orchestrates: slot refresh → cache backend (with poll) → retry loop with fallbacks.
    Returns (global_slot, restored, skip_restore_diag, old_kv).
    """
    # Refresh slot counts for the serving model only. In llama-swap mode, polling
    # a cold model's slots routes through /upstream/{model}/slots and forces llama-swap
    # to load that model (evicting the active one), so we must never fan out across
    # every discovered model.
    await sm.refresh_slot_counts({canonical_name})

    # Diagnostics dict populated by nested functions, included in metrics
    skip_restore_diag: Dict[str, Any] = {}

    # Previous KV state — restored on backend error so _slot_kv_state stays accurate
    old_kv: List[str] | None = None

    # Precompute: blocks to pass to cache backend based on hit type
    # DISK_RESTORE: blocks needed for skip-restore check + disk restore
    # SKIP: no blocks — slot already has matching KV cache
    if hit_type == CacheHitType.DISK_RESTORE and restore_backend:
        cache_blocks = backend_blocks.get(restore_backend)
    else:
        cache_blocks = None

    async def _do_restore_call(be_sm: BackendSlotManager, slot_id: int,
                                key: Optional[str], blocks: Optional[List[str]],
                                prev_blocks: Optional[List[str]] = None) -> Optional[bool]:
        """Execute restore logic for an acquired slot. Returns restored flag.

        prev_blocks: the slot's KV state *before* this request. If provided,
        should_skip_restore checks against this instead of whatever is currently
        in _slot_kv_state (which may have been pre-set to the request's own blocks).
        """
        restored: Optional[bool] = None

        # Flush previously skipped save
        skip_entry = be_sm.flush_save_skipped(slot_id)
        if skip_entry:
            if len(skip_entry) >= 6:
                save_key, save_blocks, save_n_tokens, _, skip_ratio, skip_recompute = skip_entry
                if should_save_cache(skip_ratio, skip_recompute):
                    await be_sm.save_after(canonical_name, slot_id, save_key, save_blocks, save_n_tokens)
                    log.info(
                        "Saved skipped cache for model '%s' on backend '%s' slot %d before restore",
                        canonical_name, be_sm.backend_id, slot_id,
                    )
            else:
                save_key, save_blocks, save_n_tokens = skip_entry[:3]
                await be_sm.save_after(canonical_name, slot_id, save_key, save_blocks, save_n_tokens)
                log.info(
                    "Saved skipped cache (legacy) for model '%s' on backend '%s' slot %d before restore",
                    canonical_name, be_sm.backend_id, slot_id,
                )

        if blocks:
            log.warning(
                "[diag] _do_restore_call: slot %d, blocks=%d, prev_blocks=%d, key=%s",
                slot_id, len(blocks), len(prev_blocks) if prev_blocks else 0,
                key[:16] if key else None,
            )
            if key:
                # We have a disk restore key. ALWAYS perform it — do not run the
                # skip-restore heuristic against the slot's tracked KV state. That
                # bookkeeping (_slot_kv_state) is only trustworthy while the SAME
                # process kept the KV resident; after a cold restart / model swap the
                # fresh process's slot is empty even though the tracked blocks look
                # identical, and skipping the restore would silently lose the warm
                # cache. A disk restore is cheap, correct across restarts, and is the
                # entire point of persisting the cache — so it must not be skipped.
                await be_sm.restore(slot_id, key, canonical_name, touch_ring=True)
                restored = True
            elif be_sm.should_skip_restore(slot_id, blocks, prev_blocks):
                # No disk key (pending-slot hit or cache miss): the slot's in-memory
                # KV is what we'd otherwise rely on, so skip-restore only makes sense
                # here, where the KV is genuinely resident in this process.
                log.info(
                    "Skipping restore for model '%s' on backend '%s' slot %d: slot cache already matches",
                    canonical_name, be_sm.backend_id, slot_id,
                )
                skip_restore_diag = {
                    "skipped": True,
                    "backend": be_sm.backend_id,
                    "slot_id": slot_id,
                    "old_kv_blocks": len(prev_blocks) if prev_blocks else 0,
                    "req_blocks": len(blocks) if blocks else 0,
                    "restore_key": key[:16] if key else None,
                }
                restored = False
            else:
                # No restore key — cache miss on this backend, no dynamic search needed
                # (routing scan already determined there's nothing useful here)
                log.info(
                    "No restore key for model '%s' on backend '%s' slot %d",
                    canonical_name, be_sm.backend_id, slot_id,
                )
                restored = False
        elif key:
            # No blocks but have a key (pending slot hit with key — shouldn't happen, but safe)
            await be_sm.restore(slot_id, key, canonical_name, touch_ring=True)
            restored = True
        else:
            # Pending slot hit: no blocks, no key — slot already has matching KV
            restored = None

        return restored

    async def _try_cache_backend() -> Optional[Tuple[Tuple[str, str, int], Optional[bool], Optional[List[str]]]]:
        """Try to acquire a slot on the cache backend and restore."""
        if not restore_backend:
            return None
        be_sm = sm.get(restore_backend)
        slot_id = be_sm.try_acquire(canonical_name)
        if slot_id is None:
            return None
        # Save old KV state before updating — skip-restore must check against previous state
        nonlocal old_kv
        old_kv = be_sm.get_kv_state(slot_id)
        log.warning(
            "[diag] _try_cache_backend: slot %d, old_kv blocks=%d, cache_blocks=%d",
            slot_id, len(old_kv) if old_kv else 0, len(cache_blocks) if cache_blocks else 0,
        )
        # Set KV state: use request blocks for disk restore, preserve existing for pending hit
        if cache_blocks:
            be_sm.set_kv_state(slot_id, cache_blocks)
        # For pending slot hit (cache_blocks is None), keep existing KV state intact
        restored = await _do_restore_call(be_sm, slot_id, restore_key, cache_blocks, old_kv)
        backend_manager.touch_backend(restore_backend)
        return (canonical_name, restore_backend, slot_id), restored, skip_restore_diag, old_kv

    # Phase 0: try cache backend; if busy, poll up to EMA timeout
    if restore_backend and hit_type:
        result = await _try_cache_backend()
        if result:
            return result[0], result[1], skip_restore_diag, result[3]

        # No free slot — poll every 5s up to EMA timeout
        pending = sm._cache_wait_pending.get(restore_backend, 0)
        if pending < CACHE_HIT_WAIT_MAX_PENDING_REQS:
            ema = sm.get(restore_backend).get_slot_duration_ema()
            wait_timeout = max(min(ema, CACHE_HIT_WAIT_EMA_MAX_TIMEOUT), CACHE_HIT_WAIT_EMA_MIN_TIMEOUT)
            log.info(
                "Cache backend '%s' busy for model '%s', polling up to %.1fs",
                restore_backend, canonical_name, wait_timeout,
            )
            try:
                sm._cache_wait_pending[restore_backend] = pending + 1
                elapsed = 0.0
                while elapsed < wait_timeout:
                    await asyncio.sleep(min(5.0, wait_timeout - elapsed))
                    elapsed += 5.0
                    result = await _try_cache_backend()
                    if result:
                        return result[0], result[1], skip_restore_diag, result[3]
            finally:
                sm._cache_wait_pending[restore_backend] -= 1

    # Retry loop: cache backend + fallbacks
    RETRY_COUNT = 11
    for attempt in range(RETRY_COUNT):
        # Phase 1: cache backend
        if restore_backend and hit_type:
            result = await _try_cache_backend()
            if result:
                return result[0], result[1], skip_restore_diag, result[3]

        # Phase 2: fallback backends
        for be_id, model_name in candidate_backends:
            if not model_name:
                continue
            be_sm = sm.get(be_id)
            slot_id = be_sm.try_acquire(model_name)
            if slot_id is None:
                continue
            # Cache miss: track blocks for this backend
            fb_blocks = backend_blocks.get(be_id)
            old_kv = be_sm.get_kv_state(slot_id)
            if fb_blocks:
                be_sm.set_kv_state(slot_id, fb_blocks)
            else:
                be_sm.set_kv_state(slot_id, [])
            log.warning(
                "[diag] fallback: slot %d, old_kv=%d, fb_blocks=%d",
                slot_id, len(old_kv) if old_kv else 0, len(fb_blocks) if fb_blocks else 0,
            )
            restored = await _do_restore_call(be_sm, slot_id, None, fb_blocks, old_kv)
            backend_manager.touch_backend(be_id)
            return (model_name, be_id, slot_id), restored, skip_restore_diag, old_kv

        if attempt < RETRY_COUNT - 1:
            backoff = (attempt + 1) * 5
            log.info("No slots available across all backends, retrying in %ds (attempt %d/%d)",
                     backoff, attempt + 1, RETRY_COUNT)
            await asyncio.sleep(backoff)

    raise RuntimeError(f"No slots available for candidate_backends={len(candidate_backends)}")


# ── Streaming ──────────────────────────────────────────────────────────


class StreamReader:
    def __init__(self, resp: httpx.Response, req: Request,
                 model_name: str, backend_id: str, slot_id: int,
                 key: str, n_tokens: int, blocks: List[str],
                 sm: SlotManager, best_ratio: float = 0.0,
                 hit_type: Optional[CacheHitType] = None,
                 restore_key: Optional[str] = None, restore_backend: Optional[str] = None,
                 t0: float = 0, request_json: Optional[Dict] = None,
                 request_id: Optional[str] = None, routing_reason: str = "cache_miss",
                 backend_cache_ratios: Optional[Dict[str, float]] = None,
                 dialect: str = "chat"):
        self.resp = resp
        self.req = req
        self.model_name = model_name
        self.backend_id = backend_id
        self.slot_id = slot_id
        self.key = key
        self.n_tokens = n_tokens
        self.blocks = blocks
        self.sm = sm
        self.best_ratio = best_ratio
        self._hit_type = hit_type
        self.restore_key = restore_key
        self.restore_backend = restore_backend
        self._backend_cache_ratios = backend_cache_ratios or {}
        self._dialect = dialect
        self._t0 = t0
        self._request_json = request_json
        self._request_id = request_id
        self._routing_reason = routing_reason
        self.queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue(maxsize=STREAM_QUEUE_SIZE)
        self._cancelled = False
        self._stream_complete = False
        self._task: asyncio.Task | None = None
        self._disconnect_event: asyncio.Event = asyncio.Event()
        self._cleaning_up = False
        self._raw_response_body: bytearray = bytearray()
        self._sse_line_buffer: str = ""
        self._sse_prompt_tokens: int = 0
        self._sse_cached_tokens: int = 0
        self._sse_error = False
        self.key_short = key[:16] if key else None

    def _log_response_info(self):
        try:
            status = self.resp.status_code
        except Exception:
            status = "?"
        try:
            headers = dict(self.resp.headers)
        except Exception:
            headers = "?"
        return status, headers

    async def _read_loop(self):
        status, headers = self._log_response_info()
        log.info("Stream started for model '%s' on backend '%s' slot %d (key %s): status %s",
                  self.model_name, self.backend_id, self.slot_id, self.key_short, status)
        log.info("Stream response headers for model '%s' on backend '%s' slot %d (key %s): %s",
                  self.model_name, self.backend_id, self.slot_id, self.key_short, headers)
        iterator = self.resp.aiter_raw()
        chunks_received = 0
        total_bytes = 0
        disconnect_wait = None
        try:
            while True:
                anext_task = asyncio.create_task(iterator.__anext__())
                disconnect_wait = asyncio.ensure_future(self._disconnect_event.wait())
                try:
                    done, pending = await asyncio.wait(
                        [anext_task, disconnect_wait],
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except asyncio.CancelledError:
                    log.warning("Reader loop cancelled for model '%s' on backend '%s' slot %d (key %s)",
                                self.model_name, self.backend_id, self.slot_id, self.key_short)
                    for t in [anext_task, disconnect_wait]:
                        if not t.done():
                            t.cancel()
                    raise
                if self._disconnect_event.is_set():
                    log.warning("Client disconnected while reading from model '%s' on backend '%s' slot %d (key %s)",
                                self.model_name, self.backend_id, self.slot_id, self.key_short)
                    for t in pending:
                        t.cancel()
                    self._disconnect_event.set()
                    break
                if anext_task in done:
                    try:
                        chunk = anext_task.result()
                    except StopAsyncIteration:
                        self._stream_complete = True
                        client_ip = self.req.client.host if self.req.client else "-"
                        status, headers = self._log_response_info()
                        log.info(
                            "Stream complete from client %s for model '%s' on backend '%s' slot %d (key %s): status %s, %d chunks, %d bytes",
                            client_ip, self.model_name, self.backend_id, self.slot_id, self.key_short,
                            status, chunks_received, total_bytes,
                        )
                        self._disconnect_event.set()
                        for t in pending:
                            t.cancel()
                        break
                    except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError,
                            httpx.StreamError, asyncio.IncompleteReadError,
                            ConnectionResetError, BrokenPipeError, OSError) as stream_err:
                        log.warning(
                            "Backend disconnected for model '%s' on backend '%s' slot %d (key %s): incomplete body (%d chunks, %d bytes), error=%s: %s",
                            self.model_name, self.backend_id, self.slot_id, self.key_short,
                            chunks_received, total_bytes, type(stream_err).__name__, stream_err,
                        )
                        self._disconnect_event.set()
                        for t in pending:
                            t.cancel()
                        break
                    if chunk:
                        total_bytes += len(chunk)
                        self._raw_response_body.extend(chunk)
                        sse_done = False
                        try:
                            text = chunk.decode("utf-8", errors="replace")
                            self._sse_line_buffer += text
                            while "\n" in self._sse_line_buffer:
                                line, self._sse_line_buffer = self._sse_line_buffer.split("\n", 1)
                                line = line.strip()
                                if line.startswith("data: "):
                                    data = line[6:].strip()
                                    if data == "[DONE]":
                                        sse_done = True
                                        break
                                    try:
                                        event = json.loads(data)
                                        usage = event.get("usage")
                                        if usage and isinstance(usage, dict):
                                            pt = usage.get("prompt_tokens")
                                            pt_details = usage.get("prompt_tokens_details") or {}
                                            ct = pt_details.get("cached_tokens", 0)
                                            if pt and not self._sse_prompt_tokens:
                                                self._sse_prompt_tokens = pt
                                            if ct and not self._sse_cached_tokens:
                                                self._sse_cached_tokens = ct
                                                log.info(
                                                     "Parsed SSE usage: model '%s' slot %d, cached_tokens=%d, prompt_tokens=%d",
                                                     self.model_name, self.slot_id, ct, pt,
                                                 )
                                        if self._dialect == "responses":
                                            # OpenAI Responses streaming: usage rides the final
                                            # response.completed event, and the stream closes
                                            # WITHOUT a [DONE] sentinel (llama-server emits the
                                            # empty output terminator for OAI_RESP).
                                            etype = event.get("type")
                                            if etype == "response.completed":
                                                resp_event = event.get("response") or {}
                                                rusage = resp_event.get("usage") or {}
                                                rpt = rusage.get("input_tokens")
                                                rdets = rusage.get("input_tokens_details") or {}
                                                rct = rdets.get("cached_tokens", 0)
                                                if rpt and not self._sse_prompt_tokens:
                                                    self._sse_prompt_tokens = rpt
                                                if rct and not self._sse_cached_tokens:
                                                    self._sse_cached_tokens = rct
                                                    log.info(
                                                        "Parsed Responses SSE usage: model '%s' slot %d, cached_tokens=%d, input_tokens=%d",
                                                        self.model_name, self.slot_id, rct, rpt,
                                                    )
                                                # Final event: forward the chunk, then finish
                                                # (mirrors the [DONE] handling below).
                                                sse_done = True
                                                break
                                            elif "error" in event:
                                                self._sse_error = True
                                    except (json.JSONDecodeError, ValueError):
                                        continue
                        except Exception:
                            pass

                        if sse_done:
                            log.info(
                                "SSE [DONE] received for model '%s' on backend '%s' slot %d (key %s)",
                                self.model_name, self.backend_id, self.slot_id, self.key_short,
                            )
                            # Forward the final chunk too. The backend (esp. llama-swap) often
                            # coalesces the last finish_reason event and the [DONE] sentinel into
                            # ONE network chunk; dropping it would swallow finish_reason and make
                            # streaming clients (pi/pi-ai, OpenAI SDK) report
                            # "Stream ended without finish_reason". [DONE] itself is harmless to
                            # forward — clients treat it as the standard end marker.
                            try:
                                self.queue.put_nowait(chunk)
                                chunks_received += 1
                            except asyncio.QueueFull:
                                log.warning("Stream queue full for model '%s' on backend '%s' slot %d (key %s)",
                                            self.model_name, self.backend_id, self.slot_id, self.key_short)
                                self._cancelled = True
                            self._stream_complete = True
                            self._disconnect_event.set()
                            for t in pending:
                                t.cancel()
                            break
                        try:
                            self.queue.put_nowait(chunk)
                            chunks_received += 1
                        except asyncio.QueueFull:
                            log.warning("Stream queue full for model '%s' on backend '%s' slot %d (key %s)",
                                        self.model_name, self.backend_id, self.slot_id, self.key_short)
                            self._cancelled = True
                            self._disconnect_event.set()
                            for t in pending:
                                t.cancel()
                            break
                        except asyncio.CancelledError:
                            log.warning("Stream reader cancelled while putting to queue for model '%s' on backend '%s' slot %d (key %s)",
                                        self.model_name, self.backend_id, self.slot_id, self.key_short)
                            raise
                else:
                    for t in pending:
                        t.cancel()
        finally:
            if disconnect_wait and not disconnect_wait.done():
                disconnect_wait.cancel()
            if anext_task and not anext_task.done():
                anext_task.cancel()

    async def _heartbeat(self):
        while True:
            await asyncio.sleep(0.5)
            try:
                disconnected = await self.req.is_disconnected()
            except Exception:
                disconnected = False
            if disconnected:
                log.warning("Client disconnected (heartbeat check) for model '%s' on backend '%s' slot %d (key %s)",
                            self.model_name, self.backend_id, self.slot_id, self.key_short)
                self._cancelled = True
                self._disconnect_event.set()
                break

    def _signal_done(self):
        self._cancelled = True
        self.queue.put_nowait(None)

    async def _save(self) -> tuple:
        be_sm = self.sm.get(self.backend_id)
        recompute_happened = False
        if self._hit_type and self.restore_backend:
            cached_tokens = self._sse_cached_tokens
            llm_prompt_tokens = self._sse_prompt_tokens or self.n_tokens
            log.info(
                "Recompute check for model '%s' slot %d: cached_tokens=%d, request_prompt_tokens=%d (llm=%d), ratio=%.3f",
                self.model_name, self.slot_id, cached_tokens, self.n_tokens, llm_prompt_tokens,
                self.best_ratio,
            )
            cache_meta = kv_meta.read_meta(self.restore_key, self.restore_backend) if self.restore_key else None
            cache_n_tokens = cache_meta.get("n_tokens", llm_prompt_tokens) if cache_meta else llm_prompt_tokens
            if _is_recompute(cached_tokens, llm_prompt_tokens, cache_n_tokens):
                recompute_happened = True
                log.warning(
                    "Recompute detected for model '%s' on backend '%s' slot %d (key %s): "
                    "cached_tokens=%d llm_prompt_tokens=%d cache_n_tokens=%d, "
                    "KV cache restore was partial/useless",
                    self.model_name, self.backend_id, self.slot_id, self.key_short,
                    cached_tokens, llm_prompt_tokens, cache_n_tokens,
                )
                if self.restore_key:
                    kv_meta.increment_recompute_penalty(self.restore_key, self.restore_backend)

        if not self.key or not self.blocks:
            log.info(
                "Skipping cache save for model '%s' on backend '%s' slot %d: no cache key (pass-through)",
                self.model_name, self.backend_id, self.slot_id,
            )
            return False, 0

        serving_be_ratio = self._backend_cache_ratios.get(self.backend_id, 0.0)
        if should_skip_save_heuristic(_heuristic_messages(self._request_json, self._dialect)):
            log.info(
                "Skipping cache save for model '%s' on backend '%s' slot %d (key %s): heuristic skip",
                self.model_name, self.backend_id, self.slot_id, self.key_short,
            )
            be_sm.mark_save_skipped(self.slot_id,
                                    (self.key, self.blocks, self.n_tokens, self._hit_type, serving_be_ratio, recompute_happened))
            return False, 0
        if not should_save_cache(serving_be_ratio, recompute_happened):
            log.info(
                "Skipping cache save for model '%s' on backend '%s' slot %d (key %s): "
                "restore ratio %.3f >= threshold (no recompute, cache was useful)",
                self.model_name, self.backend_id, self.slot_id, self.key_short,
                serving_be_ratio,
            )
            be_sm.mark_save_skipped(self.slot_id,
                                    (self.key, self.blocks, self.n_tokens, self._hit_type, serving_be_ratio, recompute_happened))
            return False, 0
        ok = False
        cache_size = 0
        try:
            ok, cache_size = await be_sm.save_after(
                self.model_name, self.slot_id,
                self.key, self.blocks, self.n_tokens,
            )
            log.info("SAVE: model_name='%s', key='%s', backend='%s', model_id_in_meta='%s'",
                     self.model_name, self.key[:16], self.backend_id, self.model_name)
        except asyncio.CancelledError:
            log.warning("Cache save cancelled for model '%s' on backend '%s' slot %d",
                        self.model_name, self.backend_id, self.slot_id)
        except Exception as e:
            log.warning("Cache save failed for model '%s' on backend '%s' slot %d: %s",
                        self.model_name, self.backend_id, self.slot_id, e)
        return ok, cache_size

    async def _cleanup(self):
        be_sm = self.sm.get(self.backend_id)
        log.info("Starting cleanup for model '%s' on backend '%s' slot %d (key %s): cancelled=%s, stream_complete=%s",
                  self.model_name, self.backend_id, self.slot_id, self.key_short, self._cancelled, self._stream_complete)
        try:
            await asyncio.wait_for(self.resp.aclose(), timeout=5.0)
            log.info("Response closed for model '%s' on backend '%s' slot %d (key %s)",
                      self.model_name, self.backend_id, self.slot_id, self.key_short)
        except asyncio.TimeoutError:
            log.warning("Response aclose() timed out for model '%s' on backend '%s' slot %d (key %s) — half-open connection",
                        self.model_name, self.backend_id, self.slot_id, self.key_short)
        except Exception as e:
            log.info("Error closing response for model '%s' on backend '%s' slot %d (key %s): %s",
                      self.model_name, self.backend_id, self.slot_id, self.key_short, e)
        ok = False
        cache_size = 0
        if self._stream_complete and not self._sse_error:
            log.info("Saving cache for model '%s' on backend '%s' slot %d (key %s)",
                      self.model_name, self.backend_id, self.slot_id, self.key_short)
            ok, cache_size = await self._save()
            log.info("Cache save completed for model '%s' on backend '%s' slot %d (key %s): %s, %d bytes",
                      self.model_name, self.backend_id, self.slot_id, self.key_short, ok, cache_size)
        else:
            log.info("Skipping cache save for model '%s' on backend '%s' slot %d (key %s): stream incomplete",
                      self.model_name, self.backend_id, self.slot_id, self.key_short)
            if self._sse_error:
                log.info("Backend error event — invalidating KV cache for model '%s' on backend '%s' slot %d (key %s)",
                         self.model_name, self.backend_id, self.slot_id, self.key_short)
                be_sm.invalidate(self.slot_id)
            elif self._cancelled:
                log.info("Request cancelled — invalidating KV cache for model '%s' on backend '%s' slot %d (key %s)",
                         self.model_name, self.backend_id, self.slot_id, self.key_short)
                be_sm.invalidate(self.slot_id)
            else:
                log.info("Backend disconnected — invalidating KV cache for model '%s' on backend '%s' slot %d (key %s)",
                         self.model_name, self.backend_id, self.slot_id, self.key_short)
                be_sm.invalidate(self.slot_id)

        be_sm.release(self.slot_id)
        log.info("Released slot %d for model '%s' on backend '%s' (key %s)", self.slot_id,
                  self.model_name, self.backend_id, self.key_short)

        # Record metrics for streaming requests
        if self._t0 > 0:
            recompute_happened = False
            if self._hit_type:
                cached_tokens = self._sse_cached_tokens
                llm_prompt_tokens = self._sse_prompt_tokens or self.n_tokens
                cache_meta = kv_meta.read_meta(self.restore_key, self.restore_backend) if self.restore_key else None
                cache_n_tokens = cache_meta.get("n_tokens", llm_prompt_tokens) if cache_meta else llm_prompt_tokens
                if _is_recompute(cached_tokens, llm_prompt_tokens, cache_n_tokens):
                    recompute_happened = True

            prompt_preview = extract_prompt_preview(self._request_json)
            if self._stream_complete:
                stream_status = "complete"
            elif self._cancelled:
                stream_status = "cancelled"
            else:
                stream_status = "backend_error"
            latency_ms = (time.time() - self._t0) * 1000
            metrics.record({
                "request_id": self._request_id,
                "t0": self._t0,
                "request_json": self._request_json or {},
                "model": self.model_name,
                "backend": self.backend_id,
                "slot_id": self.slot_id,
                 "cache_hit": self._hit_type is not None,
                 "restored": (True if self._hit_type == CacheHitType.DISK_RESTORE and self.restore_key
                              else (None if self._hit_type == CacheHitType.SKIP else False)),
                "recompute": recompute_happened,
                "saved": ok,
                "latency_ms": latency_ms,
                "n_tokens": self._sse_prompt_tokens or self.n_tokens,
                "cached_tokens": self._sse_cached_tokens or 0,
                "stream": True,
                "cache_size_bytes": cache_size,
                "prompt_preview": prompt_preview,
                "routing_reason": self._routing_reason,
                "status": stream_status,
            })
            backend_manager.update_backend_latency(self.backend_id, latency_ms)

        log.info("Stream reader finished for model '%s' on backend '%s' slot %d (key %s): saved=%s",
                  self.model_name, self.backend_id, self.slot_id, self.key_short, ok)

    async def _reader(self):
        try:
            await self._read_loop()
            try:
                self.queue.put_nowait(None)
            except asyncio.QueueFull:
                log.info("Stream queue still full, closing backend for model '%s' on backend '%s' slot %d (key %s)",
                         self.model_name, self.backend_id, self.slot_id, self.key_short)
                await self.resp.aclose()
        except asyncio.CancelledError:
            log.warning("Stream reader cancelled for model '%s' on backend '%s' slot %d (key %s)",
                        self.model_name, self.backend_id, self.slot_id, self.key_short)
        except Exception as e:
            log.exception("Stream reader error for model '%s' on backend '%s' slot %d (key %s): %s",
                          self.model_name, self.backend_id, self.slot_id, self.key_short, e)

    async def stream(self):
        self._task = asyncio.create_task(self._reader())
        heartbeat = asyncio.create_task(self._heartbeat())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(
                        self.queue.get(), timeout=STREAM_QUEUE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    try:
                        disconnected = await self.req.is_disconnected()
                    except Exception:
                        disconnected = False
                    if disconnected or self._task.done():
                        log.warning("Stream terminated for model '%s' on backend '%s' slot %d (key %s): disconnected=%s, reader_done=%s",
                                    self.model_name, self.backend_id, self.slot_id, self.key_short,
                                    disconnected, self._task.done())
                        self._signal_done()
                        self._task.cancel()
                        break
                    continue
                except asyncio.CancelledError:
                    log.warning("gen_cancelled, cancelling reader task")
                    self._signal_done()
                    self._task.cancel()
                    heartbeat.cancel()
                    break
                if item is None:
                    break
                yield item
        finally:
            if self._task and not self._task.done():
                if self._cleaning_up:
                    await self._task
                else:
                    self._cancelled = True
                    self._task.cancel()
                    try:
                        await asyncio.wait_for(self._task, timeout=5.0)
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        log.warning(
                            "Reader task did not finish after cancel for model '%s' on backend '%s' slot %d (key %s)",
                            self.model_name, self.backend_id, self.slot_id, self.key_short,
                        )
            if not heartbeat.done():
                heartbeat.cancel()
            await asyncio.shield(self._cleanup())


# ── Chat Completions + Responses (shared pipeline) ──────────────────


def _heuristic_messages(request_json: Optional[Dict], dialect: str) -> Optional[List[Dict]]:
    """Role list for the save-skip heuristic, dialect-aware.

    Chat requests already carry 'messages'. Responses bodies use 'input'
    (+ optional 'instructions'); map to a role-only message list (mirrors the
    llama.cpp responses->chat conversion closely enough for a role-count
    heuristic — only user/assistant counts matter).
    """
    if not request_json:
        return None
    if dialect == "chat":
        return request_json.get("messages")
    return _responses_pseudo_messages(request_json)


def _responses_pseudo_messages(request_json: dict) -> List[Dict[str, str]]:
    """Role-only view of an OpenAI Responses body."""
    out: List[Dict[str, str]] = []
    if request_json.get("instructions"):
        out.append({"role": "system"})
    inputs = request_json.get("input")
    if isinstance(inputs, str):
        out.append({"role": "user"})
    elif isinstance(inputs, list):
        for item in inputs:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            role = item.get("role")
            if itype == "function_call_output":
                out.append({"role": "tool"})
            elif itype == "function_call" or role == "assistant":
                out.append({"role": "assistant"})
            elif role in ("user", "system", "developer"):
                out.append({"role": role})
            elif itype == "reasoning":
                out.append({"role": "assistant"})
    return out


def _extract_usage(out: Dict, dialect: str) -> Tuple[int, int]:
    """Extract (prompt_tokens, cached_tokens) from a completion response.

    Chat completions report usage.prompt_tokens /
    usage.prompt_tokens_details.cached_tokens; the Responses API reports
    usage.input_tokens / usage.input_tokens_details.cached_tokens.
    """
    usage = out.get("usage") or {}
    if dialect == "responses":
        details = usage.get("input_tokens_details") or {}
        return usage.get("input_tokens", 0), details.get("cached_tokens", 0)
    details = usage.get("prompt_tokens_details") or {}
    return usage.get("prompt_tokens", 0), details.get("cached_tokens", 0)


@app.post("/v1/chat/completions")
async def chat(req: Request):
    t0 = time.time()
    raw_body = await req.body()
    request_json = json.loads(raw_body)
    stream = bool(request_json.get("stream", False))
    client_model = request_json.get("model") or MODEL_ID
    request_id = str(uuid.uuid4())

    messages: List[Dict] = request_json.get("messages") or []
    tools = request_json.get("tools")
    tool_choice = request_json.get("tool_choice")

    async def _prompt_provider(client, opt):
        return await client.apply_chat_template(
            messages, opt.name, tools=tools, tool_choice=tool_choice)

    return await _handle_generation(
        req, request_json, stream, client_model, request_id, t0,
        dialect="chat", prompt_provider=_prompt_provider,
    )


@app.post("/v1/responses")
async def responses(req: Request):
    """OpenAI Responses API with full KV disk caching.

    Tokenization/LCP matching is delegated to the backends' patched
    /apply-template (which converts Responses -> Chat with the exact same
    server_chat_convert_responses_to_chatcmpl call the real /v1/responses
    route uses), so cache keys derive from the backend's own rendered prompt —
    no duplicated conversion logic in the proxy. Backends that predate the
    patch degrade to pass-through (slot + in-memory cache_prompt reuse, no
    disk save/restore).
    """
    t0 = time.time()
    raw_body = await req.body()
    request_json = json.loads(raw_body)
    stream = bool(request_json.get("stream", False))
    client_model = request_json.get("model") or MODEL_ID
    request_id = str(uuid.uuid4())

    async def _prompt_provider(client, opt):
        return await client.render_responses_prompt(request_json, opt.name)

    return await _handle_generation(
        req, request_json, stream, client_model, request_id, t0,
        dialect="responses", prompt_provider=_prompt_provider,
    )


async def _handle_generation(
    req: Request,
    request_json: Dict,
    stream: bool,
    client_model: str,
    request_id: str,
    t0: float,
    dialect: str,
    prompt_provider,
) -> Any:
    """Shared generation pipeline for chat completions and the Responses API.

    The KV-cache machinery (template+tokenize -> LCP scan -> disk restore onto
    a pinned slot -> dispatch -> save-after) is dialect-agnostic: it operates
    on the token stream. `prompt_provider(client, opt)` yields the templated
    prompt text for a backend (chat: /apply-template with messages+tools;
    responses: /apply-template with the raw Responses body).
    """
    sm: SlotManager = app.state.sm
    client_ip = req.client.host if req.client else "-"
    data = request_json

    prompt_preview = extract_prompt_preview(request_json)
    try:
        metrics.record({
            "request_id": request_id,
            "request_json": request_json,
            "model": client_model,
            "stream": stream,
            "status": "incomplete",
            "prompt_preview": prompt_preview,
        })
    except Exception as e:
        log.warning("Failed to record request arrival for request_id=%s: %s", request_id, e)

    try:
        # 1. Resolve model name
        options = backend_manager.get_discovered_models(client_model)
        if not options:
            await backend_manager.discover_models()
            options = backend_manager.get_discovered_models(client_model)
            if not options:
                metrics.record({
                    "request_id": request_id,
                    "model": client_model,
                    "latency_ms": (time.time() - t0) * 1000,
                    "status": "backend_error",
                })
                return JSONResponse({"error": f"model '{client_model}' not found"}, status_code=400)

        # 2. Tokenize + scan for cache hits
        first_opt = options[0]
        first_client = backend_manager.get_client(first_opt.backends[0])
        unsupported_backends: set = set()
        templated = None
        first_token_ids: List[int] = []
        try:
            # In llama-swap mode these must be pinned to the model so they route via
            # /upstream/{model}/apply-template|tokenize (llama-swap 404s them at root).
            templated = await prompt_provider(first_client, first_opt)
            first_token_ids = await first_client.tokenize(
                templated, add_special=True, model_name=first_opt.name)
        except ResponsesTemplateUnsupported as e:
            unsupported_backends.add(first_opt.backends[0])
            log.warning("Backend %s cannot render %s prompts: %s",
                        first_opt.backends[0], dialect, e)
            for alt_opt in options[1:]:
                for be_id in alt_opt.backends:
                    alt_client = backend_manager.get_client(be_id)
                    try:
                        alt_templated = await prompt_provider(alt_client, alt_opt)
                        alt_token_ids = await alt_client.tokenize(
                            alt_templated, add_special=True, model_name=alt_opt.name)
                    except ResponsesTemplateUnsupported:
                        unsupported_backends.add(be_id)
                        continue
                    except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
                        continue
                    templated = alt_templated
                    first_token_ids = alt_token_ids
                    first_opt = alt_opt
                    first_client = alt_client
                    break
                if templated is not None:
                    break
            if templated is None:
                log.error(
                    "No backend supports %s prompt rendering for model '%s' — serving pass-through WITHOUT KV disk cache (%d unsupported: %s)",
                    dialect, client_model, len(unsupported_backends), sorted(unsupported_backends),
                )
                first_token_ids = []
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text or str(exc)
            log.warning("Backend %s returned %d for model '%s': %s",
                        first_opt.backends[0], exc.response.status_code, client_model, detail[:512])
            metrics.record({
                "request_id": request_id,
                "model": client_model,
                "latency_ms": (time.time() - t0) * 1000,
                "status": "backend_error",
            })
            return JSONResponse({"error": detail}, status_code=exc.response.status_code)
        except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
            log.error("Backend %s error for model '%s' from client %s",
                      first_opt.backends[0], client_model, client_ip)
            metrics.record({
                "request_id": request_id,
                "model": client_model,
                "latency_ms": (time.time() - t0) * 1000,
                "status": "backend_error",
            })
            return JSONResponse({"error": "backend unreachable"}, status_code=503)
        prompt_tokens = len(first_token_ids)
        canonical_name = first_opt.name
        cache_enabled = templated is not None

        # Size-based reroute (ROUTE_RULES): a prompt that no longer fits this
        # model's context is served by a larger-context sibling of the same
        # weights instead of being rejected with a 400. Decided here because the
        # backend's own token count is now known, and before the cache scan so
        # slots and restore keys follow the model that actually serves.
        reroute_target = routing.pick_target(
            client_model, canonical_name, prompt_tokens,
            request_json.get("max_tokens") or request_json.get("max_output_tokens"),
            getattr(first_opt, "n_ctx", 0),
            ROUTE_RULES, ROUTE_RESERVE_TOKENS)
        if reroute_target:
            target_options = backend_manager.get_discovered_models(reroute_target)
            if not target_options:
                await backend_manager.discover_models()
                target_options = backend_manager.get_discovered_models(reroute_target)
            if not target_options:
                log.warning("Reroute '%s' -> '%s' skipped: target model not discovered",
                            canonical_name, reroute_target)
            else:
                prev_state = (options, first_opt, first_client, templated,
                              first_token_ids, prompt_tokens, canonical_name,
                              cache_enabled)
                prev_ctx = getattr(first_opt, "n_ctx", 0)
                try:
                    first_opt = target_options[0]
                    first_client = backend_manager.get_client(first_opt.backends[0])
                    templated = await prompt_provider(first_client, first_opt)
                    first_token_ids = await first_client.tokenize(
                        templated, add_special=True, model_name=first_opt.name)
                except Exception as exc:  # noqa: BLE001 - fall back, never fail the request
                    log.warning("Reroute '%s' -> '%s' failed (%s); serving the requested model",
                                canonical_name, reroute_target, exc)
                    (options, first_opt, first_client, templated, first_token_ids,
                     prompt_tokens, canonical_name, cache_enabled) = prev_state
                else:
                    options = target_options
                    prompt_tokens = len(first_token_ids)
                    canonical_name = first_opt.name
                    cache_enabled = templated is not None
                    log.info("Rerouted '%s' -> '%s': %d prompt tokens no longer fit %d ctx",
                             client_model, canonical_name, prompt_tokens, prev_ctx)

        restore_key = None
        restore_backend = None
        best_ratio = 0.0
        hit_type: Optional[CacheHitType] = None

        scan_diagnostics: List[Dict[str, Any]] = []
        backend_cache_ratios: Dict[str, float] = {}
        backend_token_ids: Dict[str, List[int]] = {}
        backend_blocks: Dict[str, List[str]] = {}

        if cache_enabled:
            for opt in options:
                for be_id in opt.backends:
                    opt_client = backend_manager.get_client(be_id)
                    try:
                        opt_templated = await prompt_provider(opt_client, opt)
                        opt_token_ids = await opt_client.tokenize(
                            opt_templated, add_special=True, model_name=opt.name)
                    except ResponsesTemplateUnsupported as e:
                        unsupported_backends.add(be_id)
                        log.warning("Backend %s cannot render %s prompts (%s) — skipping for cache",
                                    be_id, dialect, e)
                        scan_diagnostics.append({
                            "model": opt.name, "backend": be_id,
                            "status": "responses_unsupported",
                        })
                        continue
                    except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
                        log.warning("Backend %s error, skipping for model '%s' from client %s",
                                    be_id, opt.name, client_ip)
                        scan_diagnostics.append({
                            "model": opt.name, "backend": be_id,
                            "status": "unreachable",
                        })
                        continue
                    opt_blocks = hs.block_hashes_from_tokens(opt_token_ids, WORDS_PER_BLOCK)
                    backend_token_ids[be_id] = opt_token_ids
                    backend_blocks[be_id] = opt_blocks
                    diag_entry: Dict[str, Any] = {
                        "model": opt.name, "backend": be_id,
                        "n_blocks": len(opt_blocks), "n_tokens": len(opt_token_ids),
                    }

                    # Skip cache-hit lookups for backends with cache disabled (cache_max_size_gb == 0)
                    if backend_manager.cache_enabled(be_id):
                        cand = kv_meta.find_best_restore_candidate(
                            opt_blocks, WORDS_PER_BLOCK, LCP_TH,
                            routing.cache_namespace(opt.name, ROUTE_RULES),
                            be_id, getattr(opt, "n_ctx", 0))
                        if cand:
                            diag_entry["cache_file_key"] = cand[0][:16]
                            diag_entry["cache_file_ratio"] = round(cand[1], 4)
                            if cand[1] > best_ratio:
                                best_ratio = cand[1]
                                restore_key = cand[0]
                                restore_backend = be_id
                                canonical_name = opt.name
                                hit_type = CacheHitType.DISK_RESTORE
                                log.info("Cache hit: key '%s' (model '%s', backend '%s', ratio %.3f) — replacing previous best",
                                         restore_key[:16], canonical_name, restore_backend, best_ratio)
                        else:
                            diag_entry["cache_file_ratio"] = None

                        # Check pending slots for cache hits. The tracked KV is
                        # only valid for the model process that produced it, so
                        # drop it first if llama-swap has swapped models behind
                        # this backend (e.g. a reroute to the long variant).
                        be_sm = sm.get(be_id)
                        be_sm.note_model(opt.name)
                        pending_ratios: List[Dict[str, Any]] = []
                        for slot_id, kv_blocks in be_sm.get_kv_states().items():
                            if len(opt_blocks) < len(kv_blocks):
                                pending_ratios.append({"slot": slot_id, "lcp_blocks": 0,
                                                      "slot_blocks": len(kv_blocks), "ratio": 0.0})
                                continue
                            lcp = hs.lcp_blocks(opt_blocks, kv_blocks)
                            ratio = lcp / len(opt_blocks)
                            pending_ratios.append({"slot": slot_id, "lcp_blocks": lcp,
                                                  "slot_blocks": len(kv_blocks), "ratio": round(ratio, 4)})
                            # A pending-slot hit means "the slot's KV is already in memory,
                            # so skip the disk restore". That is only reliable while the
                            # SAME model process (and its KV state) is still resident. On a
                            # cold restart the tracked slot KV is stale and the fresh process
                            # has nothing, so skipping restore would silently lose the cache.
                            # A disk restore, by contrast, works across process restarts and
                            # is strictly more robust. Prefer the disk restore: only let a
                            # pending slot override it when its ratio is STRICTLY higher than
                            # the disk match (a perfect in-memory slot beats a partial disk
                            # hit), never on a tie (both 1.0) where restoring from disk is the
                            # safe, restart-proof choice.
                            if ratio >= LCP_TH and ratio > best_ratio:
                                prev_best = best_ratio
                                best_ratio = ratio
                                restore_key = None
                                restore_backend = be_id
                                canonical_name = opt.name
                                hit_type = CacheHitType.SKIP
                                log.info("Pending slot cache hit: model '%s', backend '%s', slot %d, ratio %.3f (strictly > prev %.3f)",
                                         canonical_name, restore_backend, slot_id, ratio, prev_best)
                        diag_entry["pending_slots"] = pending_ratios
                    else:
                        diag_entry["cache_file_ratio"] = None
                        diag_entry["pending_slots"] = []
                    scan_diagnostics.append(diag_entry)
                    be_best = diag_entry.get("cache_file_ratio") or 0.0
                    for ps in diag_entry.get("pending_slots", []):
                        if ps["ratio"] > be_best:
                            be_best = ps["ratio"]
                    if be_best > 0:
                        backend_cache_ratios[be_id] = be_best
        else:
            log.error("KV disk caching disabled for %s model '%s' (no backend supports prompt rendering)",
                      dialect, client_model)

        log.info(
            "%s request from %s: model '%s', %d tokens, restore key=%s on backend %s",
            dialect, client_ip, client_model, prompt_tokens,
            restore_key[:16] if restore_key else None,
            restore_backend,
        )

        # 5. Build fallback candidate backends
        candidate_backends: list[tuple[str, str]] = []
        for opt in options:
            for be_id in opt.backends:
                if restore_backend and be_id == restore_backend:
                    continue
                if be_id in unsupported_backends:
                    continue
                candidate_backends.append((be_id, opt.name))

        candidate_backends.sort(
            key=lambda cb: (
                backend_cache_ratios.get(cb[0], 0.0),
                backend_manager.get_backend_last_used(cb[0]),
                sm.get(cb[0]).get_ring_size(),
                backend_manager.get_backend_latency_ema(cb[0]),
            ),
        )

        if not candidate_backends:
            log.warning(
                "No candidate backends for %s model '%s' — falling back to first option backend '%s' (pass-through)",
                dialect, client_model, first_opt.backends[0],
            )
            candidate_backends = [(first_opt.backends[0], first_opt.name)]

        # 6. Acquire slot (cache backend first, then fallbacks)
        g, restored, skip_restore_diag, prev_kv = await asyncio.wait_for(
            _acquire_slot_for_request(
                sm, candidate_backends, restore_backend, canonical_name,
                hit_type, restore_key, backend_blocks,
            ),
            timeout=ACQUIRE_TIMEOUT,
        )
    except (asyncio.TimeoutError, RuntimeError) as e:
        log.error("Could not acquire slot from client %s for model '%s': %s", client_ip, client_model, e)
        metrics.record({
            "request_id": request_id,
            "model": client_model,
            "latency_ms": (time.time() - t0) * 1000,
            "status": "backend_error",
        })
        return JSONResponse({"error": "all slots busy, please retry later"}, status_code=503)

    model_name, be_id, slot_id = g
    client = backend_manager.get_client(be_id)
    be_sm = sm.get(be_id)

    # Derive key and blocks from serving backend's tokenization
    serving_token_ids = backend_token_ids.get(be_id, first_token_ids)
    # Cache keys use the namespace, not the concrete model, so siblings that
    # share a cache_group (e.g. the 262k and 524k Inkling builds) can restore
    # each other's prefixes. Dispatch still uses the concrete model_name.
    cache_ns = routing.cache_namespace(model_name, ROUTE_RULES)
    key = hs.meta_key(cache_ns, serving_token_ids) if serving_token_ids else None
    blocks = hs.block_hashes_from_tokens(serving_token_ids, WORDS_PER_BLOCK) if serving_token_ids else None

    # Determine routing reason for metrics
    if hit_type == CacheHitType.SKIP and be_id == restore_backend:
        routing_reason = "pending_slot_hit"
    elif hit_type == CacheHitType.DISK_RESTORE and be_id == restore_backend:
        routing_reason = "cache_hit"
    elif hit_type is None:
        routing_reason = "no_cache_entry"
    else:
        routing_reason = "cache_backend_unavailable"

    if restore_key is None and restore_backend is None:
        log.info("No cache hit: using key '%s' for model '%s' (client model '%s')", key[:16] if key else None, model_name, client_model)

    log.info("Slot acquired: model '%s' on backend '%s' slot %d, restored=%s, save_key='%s', canonical_name='%s'",
             model_name, be_id, slot_id, restored, key[:16] if key else None, canonical_name)

    # Update arrival record with routing decision + diagnostics
    try:
        metrics.record({
            "request_id": request_id,
            "model": model_name,
            "backend": be_id,
            "slot_id": slot_id,
            "routing_reason": routing_reason,
            "cache_hit": hit_type is not None,
            "restored": restored,
            "status": "incomplete",
            "routing_diagnostics": {
                "best_ratio": round(best_ratio, 4),
                "restore_key": restore_key[:16] if restore_key else None,
                "restore_backend": restore_backend,
                "restore_info_backend": restore_backend,
                "candidate_backends": [cb[0] for cb in candidate_backends],
                "scan": scan_diagnostics,
                "skip_restore": skip_restore_diag,
            },
        })
    except Exception as e:
        log.warning("Failed to record routing decision for request_id=%s: %s", request_id, e)

    # Forward canonical name to backend
    body = dict(data)
    body["model"] = canonical_name
    opts = dict(body.get("options") or {})
    opts["slot_id"] = slot_id
    opts["id_slot"] = slot_id
    opts["n_keep"] = -1
    opts["cache_prompt"] = True
    body["options"] = opts
    body["n_keep"] = -1
    body["cache_prompt"] = True

    log.info(
        "Dispatching %s request from client %s: model '%s' on backend '%s' slot %d, restore=%s, restored=%s",
        dialect, client_ip, model_name, be_id, slot_id,
        restore_key[:16] if restore_key else None, restored,
    )

    completions = client.responses_completions if dialect == "responses" else client.chat_completions
    _reader_created = False
    _slot_released = False
    try:
        if stream:
            resp = await completions(
                body, slot_id=slot_id, stream=True,
            )
            if resp.status_code != 200:
                err_txt = await resp.aread()
                await resp.aclose()
                # Backend errored before processing — restore slot KV state to previous state
                if prev_kv is not None:
                    be_sm.set_kv_state(slot_id, prev_kv)
                    log.info(
                        "Backend %d error — restored slot %d KV state for model '%s' on backend '%s'",
                        resp.status_code, slot_id, model_name, be_id,
                    )
                metrics.record({
                    "request_id": request_id,
                    "model": model_name,
                    "backend": be_id,
                    "slot_id": slot_id,
                    "latency_ms": (time.time() - t0) * 1000,
                    "routing_reason": routing_reason,
                    "status": "backend_error",
                })
                return JSONResponse(
                    {"error": err_txt.decode("utf-8", "ignore")},
                    status_code=resp.status_code,
                )

            reader = StreamReader(resp, req, model_name, be_id, slot_id,
                                   key, prompt_tokens, blocks, sm, best_ratio,
                                   hit_type=hit_type,
                                   restore_key=restore_key, restore_backend=restore_backend,
                                   t0=t0, request_json=request_json,
                                   request_id=request_id, routing_reason=routing_reason,
                                   backend_cache_ratios=backend_cache_ratios,
                                   dialect=dialect)
            gen = reader.stream()
            _reader_created = True

            headers = {
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
            return StreamingResponse(
                gen, media_type="text/event-stream", headers=headers,
            )

        else:
            out = await completions(
                body, slot_id=slot_id, stream=False,
            )
            if not isinstance(out, dict):
                # Backend errored before processing — restore slot KV state to previous state
                if prev_kv is not None:
                    be_sm.set_kv_state(slot_id, prev_kv)
                    log.info(
                        "Backend non-JSON response — restored slot %d KV state for model '%s' on backend '%s'",
                        slot_id, model_name, be_id,
                    )
                metrics.record({
                    "request_id": request_id,
                    "model": model_name,
                    "backend": be_id,
                    "slot_id": slot_id,
                    "latency_ms": (time.time() - t0) * 1000,
                    "routing_reason": routing_reason,
                    "status": "backend_error",
                })
                return JSONResponse(
                    {"error": "provider non-JSON body"},
                    status_code=502,
                )

            ok = False
            recompute_happened = False
            llm_prompt_tokens = 0
            cached_tokens = 0
            if hit_type:
                llm_prompt_tokens, cached_tokens = _extract_usage(out, dialect)
                log.info(
                    "Recompute check for model '%s' slot %d: cached_tokens=%d, request_prompt_tokens=%d (llm=%d), ratio=%.3f",
                    model_name, slot_id, cached_tokens, prompt_tokens, llm_prompt_tokens,
                    best_ratio,
                )
                cache_meta = kv_meta.read_meta(restore_key, restore_backend) if restore_key else None
                cache_n_tokens = cache_meta.get("n_tokens", llm_prompt_tokens) if cache_meta else llm_prompt_tokens
                if _is_recompute(cached_tokens, llm_prompt_tokens, cache_n_tokens):
                    recompute_happened = True
                    log.warning(
                        "Recompute detected for model '%s' on backend '%s' slot %d (key %s): "
                        "cached_tokens=%d llm_prompt_tokens=%d cache_n_tokens=%d, "
                        "KV cache restore was partial/useless",
                        model_name, be_id, slot_id, key[:16] if key else None,
                        cached_tokens, llm_prompt_tokens, cache_n_tokens,
                    )
                    if restore_key and restore_backend:
                        kv_meta.increment_recompute_penalty(restore_key, restore_backend)

            save_ok = False
            cache_size = 0
            serving_be_ratio = backend_cache_ratios.get(be_id, 0.0)
            if key and blocks:
                if should_skip_save_heuristic(_heuristic_messages(request_json, dialect)):
                    be_sm.mark_save_skipped(slot_id,
                                            (key, blocks, prompt_tokens, hit_type, serving_be_ratio, recompute_happened))
                elif should_save_cache(serving_be_ratio, recompute_happened):
                    try:
                        ok, cache_size = await be_sm.save_after(
                            model_name, slot_id, key, blocks, prompt_tokens,
                        )
                        save_ok = ok
                    except asyncio.CancelledError:
                        log.warning("Cache save cancelled for model '%s' on backend '%s' slot %d",
                                    model_name, be_id, slot_id)
                    except Exception as e:
                        log.warning("Cache save failed for model '%s' on backend '%s' slot %d: %s",
                                    model_name, be_id, slot_id, e)
                else:
                    be_sm.mark_save_skipped(slot_id,
                                             (key, blocks, prompt_tokens, hit_type, serving_be_ratio, recompute_happened))
            else:
                log.info(
                    "Skipping cache save for model '%s' on backend '%s' slot %d: no cache key (pass-through)",
                    model_name, be_id, slot_id,
                )

            prompt_preview = extract_prompt_preview(request_json)
            latency_ms = (time.time() - t0) * 1000
            metrics.record({
                "request_id": request_id,
                "t0": t0,
                "request_json": request_json,
                "model": model_name,
                "backend": be_id,
                "slot_id": slot_id,
                "cache_hit": hit_type is not None,
                "restored": restored,
                "recompute": recompute_happened,
                "saved": save_ok,
                "latency_ms": latency_ms,
                "n_tokens": llm_prompt_tokens,
                "cached_tokens": cached_tokens,
                "stream": False,
                "cache_size_bytes": cache_size if ok else 0,
                "prompt_preview": prompt_preview,
                "routing_reason": routing_reason,
                "status": "complete",
            })
            backend_manager.update_backend_latency(be_id, latency_ms)

            return JSONResponse(content=out, status_code=200)

    except httpx.TimeoutException as e:
        log.exception("%s timeout for client %s, model '%s' on backend '%s' slot %d (key %s): %s",
                       dialect, client_ip, model_name, be_id, slot_id, key[:16] if key else None, e)
        # Timeout — request may have been partially processed, don't restore KV state
        metrics.record({
            "request_id": request_id,
            "model": model_name,
            "backend": be_id,
            "slot_id": slot_id,
            "latency_ms": (time.time() - t0) * 1000,
            "routing_reason": routing_reason,
            "status": "backend_error",
        })
        return JSONResponse({"error": str(e)}, status_code=504)
    except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError) as e:
        log.exception("Backend connection error for client %s, model '%s' on backend '%s' slot %d (key %s): %s",
                      client_ip, model_name, be_id, slot_id, key[:16] if key else None, e)
        # Connection error — request never reached backend, restore previous KV state
        if prev_kv is not None:
            be_sm.set_kv_state(slot_id, prev_kv)
            log.info(
                "Backend connection error — restored slot %d KV state for model '%s' on backend '%s'",
                slot_id, model_name, be_id,
            )
        be_sm.release(slot_id)
        _slot_released = True
        metrics.record({
            "request_id": request_id,
            "model": model_name,
            "backend": be_id,
            "slot_id": slot_id,
            "latency_ms": (time.time() - t0) * 1000,
            "routing_reason": routing_reason,
            "status": "backend_error",
        })
        return JSONResponse({"error": "backend connection failed"}, status_code=503)
    except Exception as e:
        log.exception("%s error for client %s, model '%s' on backend '%s' slot %d (key %s): %s",
                       dialect, client_ip, model_name, be_id, slot_id, key[:16] if key else None, e)
        # Generic error — request may or may not have reached backend, restore to be safe
        if prev_kv is not None:
            be_sm.set_kv_state(slot_id, prev_kv)
            log.info(
                "Generic error — restored slot %d KV state for model '%s' on backend '%s'",
                slot_id, model_name, be_id,
            )
        metrics.record({
            "request_id": request_id,
            "model": model_name,
            "backend": be_id,
            "slot_id": slot_id,
            "latency_ms": (time.time() - t0) * 1000,
            "routing_reason": routing_reason,
            "status": "backend_error",
        })
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        if not _reader_created and not _slot_released:
            be_sm.release(slot_id)


# ── Metrics & Dashboard Endpoints ────────────────────────────────────

@app.get("/metrics/summary")
async def metrics_summary():
    summary = metrics.get_summary()
    summary["backends"] = _get_backend_health()
    summary["slots"] = _get_slot_status()
    summary["cache"] = _get_cache_stats()
    backend_perf = {}
    for be_id in summary["backends"]:
        bp = metrics.get_performance(backend=be_id)
        if bp.get("total_requests", 0) > 0:
            backend_perf[be_id] = bp
    summary["backend_performance"] = backend_perf
    return summary


@app.get("/metrics/health")
async def metrics_health():
    return _get_backend_health()


@app.get("/metrics/slots")
async def metrics_slots():
    return _get_slot_status()


@app.get("/metrics/cache")
async def metrics_cache():
    return _get_cache_stats()


@app.get("/metrics/diagnostics")
async def metrics_diagnostics(request_id: str = None, liveness: bool = False, timeline: bool = False, liveness_diag: bool = False):
    if timeline:
        return {"timeline": metrics.get_timeline(limit=200)}
    if liveness_diag:
        return {"liveness_diagnostics": metrics.get_events(event_type="liveness_diag", limit=50)}
    if liveness:
        return {"liveness_events": metrics.get_events(event_type="liveness_change", limit=50)}
    if request_id:
        req = metrics.get_request_by_id(request_id)
        if req is None:
            return JSONResponse({"error": "Request not found"}, status_code=404)
        return {"request_id": request_id, "routing_diagnostics": req.get("routing_diagnostics")}
    requests = metrics.get_requests(limit=100)
    return {"diagnostics": [
        {"request_id": r.get("request_id"), "routing_diagnostics": r.get("routing_diagnostics")}
        for r in requests if r.get("routing_diagnostics")
    ]}


@app.get("/metrics/requests")
async def metrics_requests(limit: int = 100, offset: int = 0):
    requests = metrics.get_requests(limit=limit, offset=offset)
    return {"requests": requests, "total": metrics.get_total_count()}


@app.get("/metrics/request/{request_id}")
async def metrics_request_by_id(request_id: str):
    req = metrics.get_request_by_id(request_id)
    if req is None:
        return JSONResponse({"error": "Request not found"}, status_code=404)
    return req


@app.get("/metrics/performance")
async def metrics_performance(model: str = None, backend: str = None):
    perf = metrics.get_performance(model=model, backend=backend)
    return perf


@app.get("/dashboard")
async def dashboard():
    from config import DASHBOARD_ENABLED
    if not DASHBOARD_ENABLED:
        return JSONResponse({"error": "Dashboard disabled"}, status_code=404)
    dashboard_path = os.path.join(os.path.dirname(__file__), "dashboard.html")
    if os.path.exists(dashboard_path):
        with open(dashboard_path, "r") as f:
            return HTMLResponse(content=f.read())
    return JSONResponse({"error": "dashboard.html not found"}, status_code=404)


# ── Helper Functions for Metrics ─────────────────────────────────────


def _get_backend_health() -> dict:
    sm = app.state.sm if hasattr(app.state, "sm") else None
    result = {}
    for key in backend_manager.keys():
        be = backend_manager._backends.get(key)
        if be is None:
            continue
        info = {
            "url": be.client.base_url,
            "up": backend_manager._backend_state.get(key, False),
            "cache_dir": be.cache_dir,
            "has_agent": be.agent_client is not None,
            "models": {},
        }
        for model_name, model_info in backend_manager._discovered_models.items():
            if model_info.synthetic or key not in model_info.backends:
                continue
            in_use = 0
            total_slots = 0
            if sm and key in sm._backends:
                be_sm = sm.get(key)
                pool = be_sm.get_pool(model_name)
                if pool:
                    total_slots = len(pool)
                    for slot_id in pool:
                        if be_sm._in_use.get(slot_id, False):
                            in_use += 1
            refresh_key = (model_name, key)
            last_ts, _, _ = backend_manager._refresh_state.get(refresh_key, (0.0, True, 0))
            info["models"][model_name] = {
                "n_ctx": model_info.n_ctx,
                "total_slots": model_info.total_slots,
                "in_use": in_use,
                "last_discovered": model_info.last_discovered,
                "last_refresh": last_ts,
            }
        result[key] = info
    return result


def _get_slot_status() -> dict:
    sm = app.state.sm if hasattr(app.state, "sm") else None
    if not sm:
        return {}
    result = {}
    for backend_id, be_sm in sm._backends.items():
        if backend_id not in result:
            result[backend_id] = {"models": {}}
        for model_name, pool in be_sm._slot_pools.items():
            if model_name not in result[backend_id]["models"]:
                result[backend_id]["models"][model_name] = {"slots": {}}
            slots = result[backend_id]["models"][model_name]["slots"]
            for slot_id in pool:
                in_use = be_sm._in_use.get(slot_id, False)
                last_used = be_sm._last_used.get(slot_id, 0)
                kv_blocks = len(be_sm._slot_kv_state.get(slot_id, []))
                last_restore_key = None
                if slot_id in be_sm._slot_save_skipped:
                    skip_entry = be_sm._slot_save_skipped[slot_id]
                    if len(skip_entry) >= 3:
                        last_restore_key = skip_entry[0][:16] if skip_entry[0] else None
                slots[str(slot_id)] = {
                    "in_use": in_use,
                    "last_used": last_used,
                    "kv_blocks": kv_blocks,
                    "last_restore": last_restore_key,
                }
    return result


def _get_cache_stats() -> dict:
    sm = app.state.sm if hasattr(app.state, "sm") else None
    if not sm:
        return {}
    result = {}
    for backend_id in backend_manager.keys():
        be_sm = sm.get(backend_id) if backend_id in sm._backends else None
        if not be_sm:
            continue
        total_bytes = be_sm.get_total_bytes()
        max_gb = backend_manager.get_cache_max_size_gb(backend_id)
        max_bytes = max_gb * 1024**3
        utilization = (total_bytes / max_bytes * 100) if max_bytes > 0 else 0
        file_count = be_sm.get_ring_size()
        oldest = None
        newest = None
        if be_sm._cache_ring:
            oldest = be_sm._cache_ring[0][2]
            newest = be_sm._cache_ring[-1][2]
        cache_dir = backend_manager.get_cache_dir(backend_id)
        result[backend_id] = {
            "ring_size": file_count,
            "total_bytes": total_bytes,
            "total_gb": round(total_bytes / 1024**3, 2),
            "max_gb": max_gb,
            "utilization_pct": round(utilization, 1),
            "cache_dir": cache_dir,
            "oldest_entry": oldest,
            "newest_entry": newest,
        }
    return result
