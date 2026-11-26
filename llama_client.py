# llama_client.py

# -*- coding: utf-8 -*-

"""
HTTP client for llama.cpp: /v1/chat/completions + /v1/responses (stream/non-stream), /slots save/restore.

- stream: build_request+send(stream=True), raw bytes.
- non-stream: strict JSON parsing + fallback if content-type is not JSON.
- /slots: filename in JSON body (avoids 500 parse error on some builds).
- Slot pinning is duplicated in root/options/query.
"""

import asyncio
import httpx
import logging
from typing import Dict, Optional, Tuple
from urllib.parse import quote

from config import REQUEST_TIMEOUT, BACKEND_MODE, SLOT_TIMEOUT, DEFAULT_N_CTX, CLIENT_RECREATE_INTERVAL

log = logging.getLogger(__name__)


class ResponsesTemplateUnsupported(Exception):
    """Raised when a backend's /apply-template rejects an OpenAI Responses body.

    Signals that the llama-server build predates the patch teaching
    /apply-template to convert Responses bodies via
    server_chat_convert_responses_to_chatcmpl. The caller should degrade to
    pass-through (no KV disk cache) rather than fail the request.
    """


class LlamaClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self._request_count = 0
        self._connection_errors = 0
        self._create_client()
        log.info("Initialized HTTP client for %s (httpx %s)", base_url, httpx.__version__)

    def _create_client(self):
        limits = httpx.Limits(max_keepalive_connections=20, max_connections=100, keepalive_expiry=30)
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=REQUEST_TIMEOUT,
            limits=limits,
        )

    async def close(self):
        await self.client.aclose()

    def _maybe_recreate(self):
        """Recreate the httpx.AsyncClient periodically to avoid stale connections."""
        self._request_count += 1
        if self._request_count >= CLIENT_RECREATE_INTERVAL:
            log.info(
                "Recreating HTTP client for %s after %d requests, %d connection errors (interval=%d)",
                self.base_url, self._request_count, self._connection_errors, CLIENT_RECREATE_INTERVAL,
            )
            self._request_count = 0
            self._connection_errors = 0
            self._recreate_client()

    def _recreate_client(self):
        """Create a fresh client, dropping the old one. The old client's
        connections are released by GC — we deliberately don't await aclose()
        here because it can hang on half-open connections and block the
        event loop (making the app unresponsive to Ctrl+C)."""
        self._create_client()

    def _upstream_path(self, model_name: Optional[str], tail: str) -> str:
        """Build a path for a llama-server endpoint.

        In llama-swap mode llama-swap does not serve /apply-template, /tokenize, or
        /slots at its root (they 404). They only exist on each model's own
        llama-server, reachable by proxying through /upstream/{model}/<path>. The
        model is pinned in the path, so this MUST only be called with a model that
        is (or is about to be) loaded. In llama-cpp mode the path is used unmodified.
        """
        if BACKEND_MODE == "llama-swap" and model_name:
            return f"/upstream/{quote(model_name, safe='')}/{tail.strip('/')}"
        return f"/{tail.strip('/')}"

    async def apply_chat_template(self, messages: list, model_name: str = None,
                                  tools=None, tool_choice=None) -> str:
        self._maybe_recreate()
        body: Dict = {"messages": messages}
        # Tools render into the prompt (chat templates emit function
        # definitions), so the apply-template call MUST mirror the real request
        # or the token stream (and therefore cache keys) diverge whenever tools
        # are present.
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        resp = await self.client.post(
            self._upstream_path(model_name, "/apply-template"),
            json=body,
        )
        resp.raise_for_status()
        return resp.json().get("prompt", "")

    async def render_responses_prompt(self, body: dict, model_name: str = None) -> str:
        """Render the exact prompt a Responses request will process.

        Posts the RAW Responses body (input / instructions / tools ...) to
        /apply-template. Patched llama-server builds convert Responses -> Chat
        (server_chat_convert_responses_to_chatcmpl) before rendering, so the
        returned prompt matches byte-for-byte what POST /v1/responses will
        process — cache keys derived from it stay in lockstep with the backend.

        Raises ResponsesTemplateUnsupported when the backend's /apply-template
        rejects Responses bodies (pre-patch build: 400 "'messages' is required").
        """
        self._maybe_recreate()
        try:
            resp = await self.client.post(
                self._upstream_path(model_name, "/apply-template"),
                json=body,
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response is not None and exc.response.status_code == 400:
                text = (exc.response.text or "")
                if "'messages' is required" in text:
                    raise ResponsesTemplateUnsupported(
                        f"backend {self.base_url} /apply-template does not accept Responses bodies"
                    ) from exc
            raise
        return resp.json().get("prompt", "")
    async def tokenize(self, text: str, add_special: bool = False, model_name: str = None) -> list[int]:
        self._maybe_recreate()
        resp = await self.client.post(
            self._upstream_path(model_name, "/tokenize"),
            json={"content": text, "add_special": add_special},
        )
        resp.raise_for_status()
        return resp.json().get("tokens", [])

    @staticmethod
    def _with_slot_id(body: Dict, slot_id: Optional[int]) -> Tuple[Dict, Dict]:
        if slot_id is None:
            return body, {}

        new_body = dict(body)

        # root
        new_body["_slot_id"] = slot_id
        new_body["slot_id"] = slot_id
        new_body["id_slot"] = slot_id

        # options
        opts = dict(new_body.get("options") or {})
        opts["slot_id"] = slot_id
        opts["id_slot"] = slot_id
        new_body["options"] = opts

        # query
        query = {"slot_id": slot_id, "id_slot": slot_id}
        return new_body, query

    async def responses_completions(
        self,
        body: Dict,
        slot_id: Optional[int] = None,
        stream: bool = False,
    ):
        """Dispatch a request to the backend /v1/responses endpoint.

        Same slot-pinning machinery as chat_completions (body + query). The
        backend converts Responses -> Chat internally and runs the same KV
        cache slot pipeline, so slot_id / n_keep / cache_prompt apply as usual.
        """
        self._maybe_recreate()
        body2, query = self._with_slot_id(body, slot_id)

        log.info("Responses completions: stream=%s, body_stream=%s, has_input=%s",
                 stream, body2.get("stream", "MISSING"),
                 "input" in body2)

        if stream:
            req = self.client.build_request(
                "POST",
                "/v1/responses",
                json=body2,
                params=query,
            )
            resp = await self.client.send(req, stream=True)
            return resp

        resp = await self.client.post(
            "/v1/responses",
            json=body2,
            params=query,
        )
        resp.raise_for_status()

        ctype = resp.headers.get("content-type", "")
        if "application/json" not in ctype:
            raw = resp.text or ""
            log.error(
                "Non-JSON response from provider: content_type=%s, body length=%d",
                ctype,
                len(raw),
            )
            return {
                "object": "error",
                "message": "provider returned non-JSON",
                "raw": raw[:2048],
            }

        try:
            return resp.json()
        except Exception as e:
            raw = resp.text or ""
            log.error(
                "Failed to parse JSON response: status=%d, body length=%d, error=%s",
                resp.status_code,
                len(raw),
                e,
            )
            return {
                "object": "error",
                "message": "invalid json from provider",
                "raw": raw[:2048],
            }

    async def chat_completions(
        self,
        body: Dict,
        slot_id: Optional[int] = None,
        stream: bool = False,
    ):
        self._maybe_recreate()
        body2, query = self._with_slot_id(body, slot_id)

        log.info("Chat completions: stream=%s, body_stream=%s, %d messages",
                 stream, body2.get("stream", "MISSING"),
                 len(body2.get("messages") or []))

        if stream:
            req = self.client.build_request(
                "POST",
                "/v1/chat/completions",
                json=body2,
                params=query,
            )
            resp = await self.client.send(req, stream=True)
            return resp

        resp = await self.client.post(
            "/v1/chat/completions",
            json=body2,
            params=query,
        )
        resp.raise_for_status()

        ctype = resp.headers.get("content-type", "")
        if "application/json" not in ctype:
            raw = resp.text or ""
            log.error(
                "Non-JSON response from provider: content_type=%s, body length=%d",
                ctype,
                len(raw),
            )
            return {
                "object": "error",
                "message": "provider returned non-JSON",
                "raw": raw[:2048],
            }

        try:
            return resp.json()
        except Exception as e:
            raw = resp.text or ""
            log.error(
                "Failed to parse JSON response: status=%d, body length=%d, error=%s",
                resp.status_code,
                len(raw),
                e,
            )
            return {
                "object": "error",
                "message": "invalid json from provider",
                "raw": raw[:2048],
            }

    async def save_slot(self, slot_id: int, basename: str, model_name: str = None) -> Tuple[bool, int]:
        self._maybe_recreate()
        # JSON body: {"filename": "..."} — avoids 500 on some builds
        if BACKEND_MODE == "llama-swap" and model_name:
            path = f"/upstream/{quote(model_name, safe='')}/slots/{slot_id}"
        else:
            path = f"/slots/{slot_id}"

        try:
            resp = await self.client.post(
                path,
                params={"action": "save"},
                json={"filename": basename, "model": model_name},
            )
        except Exception as e:
            log.warning(
                "Save slot failed: slot=%d, file=%s, error=%s",
                slot_id, basename[:16], e,
            )
            return False, 0

        if resp.status_code == 500:
            log.warning(
                "Save slot returned 500: slot=%d, file=%s",
                slot_id,
                basename[:16],
            )
            return False, 0

        resp.raise_for_status()
        try:
            data = resp.json()
            n_written = data.get("n_written", 0)
        except Exception:
            n_written = 0
        return True, n_written

    async def wait_until_ready(self, model_name: str, timeout: float = None) -> bool:
        """Block until the model's llama-server is fully loaded and serving.

        In llama-swap mode a cold model reports `503 Loading model` on its
        /health while it is still being started. Restoring a KV cache into a
        slot of a still-loading process is wasted — the in-progress load wipes
        the slot. Callers that are about to restore a disk cache MUST wait here
        first so the restore lands on a ready, stable process.

        Returns True when the model reported ready (and the health endpoint poll
        is supported), False on timeout / unreachable so the caller can decide
        whether to proceed anyway. Non-llama-swap mode returns True immediately
        (the direct backend is assumed ready once a slot exists).
        """
        if BACKEND_MODE != "llama-swap" or not model_name:
            return True
        deadline = asyncio.get_event_loop().time() + (timeout or SLOT_TIMEOUT)
        # Mirror the health poll used by the liveness checker.
        while True:
            try:
                resp = await self.client.get(
                    f"/upstream/{quote(model_name, safe='')}/health",
                    timeout=5.0,
                )
                if resp.status_code == 200:
                    return True
            except (httpx.ConnectError, httpx.ReadError,
                    httpx.RemoteProtocolError, httpx.TimeoutException):
                pass
            if asyncio.get_event_loop().time() >= deadline:
                log.warning(
                    "Timed out waiting for model '%s' to be ready after %ds",
                    model_name, timeout or SLOT_TIMEOUT,
                )
                return False
            await asyncio.sleep(1.0)

    async def restore_slot(self, slot_id: int, basename: str, model_name: str = None) -> bool:
        self._maybe_recreate()
        # On a cold model, wait for it to finish loading before restoring, so the
        # restored KV cache is not wiped by the in-progress load. This is the piece
        # that makes warm restarts actually hold after a swap / eviction.
        if model_name:
            await self.wait_until_ready(model_name)
        if BACKEND_MODE == "llama-swap" and model_name:
            path = f"/upstream/{quote(model_name, safe='')}/slots/{slot_id}"
        else:
            path = f"/slots/{slot_id}"

        try:
            resp = await asyncio.wait_for(
                self.client.post(
                    path,
                    params={"action": "restore"},
                    json={"filename": basename, "model": model_name},
                ),
                timeout=SLOT_TIMEOUT,
            )
        except asyncio.TimeoutError:
            log.warning(
                "Restore slot timed out after %ds: slot=%d, file=%s",
                SLOT_TIMEOUT, slot_id, basename[:16],
            )
            return False

        if resp.status_code != 200:
            log.warning(
                "Restore slot failed: status=%d, slot=%d, file=%s",
                resp.status_code,
                slot_id,
                basename[:16],
            )
            return False

        return True

    async def get_slot_status(self, slot_id: int) -> Optional[dict]:
        """GET /slots/{slot_id} — returns slot status dict or None."""
        self._maybe_recreate()
        try:
            resp = await self.client.get(f"/slots/{slot_id}")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as e:
            log.warning("Failed to get slot status for slot %d: %s", slot_id, e)
            return None

    async def _parse_router_models(self) -> list:
        """
        GET /models — returns list of {id, status.value, status.args} for each
        child-process model.  Only models with status == 'loaded' are returned.
        Each entry has {'name': str, 'port': int}.
        """
        self._maybe_recreate()
        try:
            resp = await self.client.get("/models")
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as e:
            log.warning("Failed to parse router models from %s: %s", self.base_url, e)
            return []

        models_data = data.get("data") or []
        result = []
        for m in models_data:
            status_obj = m.get("status") or {}
            if status_obj.get("value") != "loaded":
                continue
            args = status_obj.get("args") or []
            port = None
            for i, arg in enumerate(args):
                if arg == "--port" and i + 1 < len(args):
                    try:
                        port = int(args[i + 1])
                    except ValueError:
                        pass
                    break
            if port is None:
                log.warning("Router model '%s' has no port in status args", m.get("id", "?"))
                continue
            result.append({"name": m.get("id", ""), "port": port})
        return result

    async def _get_child_slots(self, child_url: str) -> Optional[list]:
        """GET /slots on a child process, returns list or None."""
        self._maybe_recreate()
        try:
            resp = await self.client.get(f"{child_url}/slots")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as e:
            log.warning("Failed to get slots from child process %s: %s", child_url, e)
            return None

    async def get_slots_info(self, model_name: Optional[str] = None) -> Optional[list]:
        """GET /slots — returns list of slot dicts, or None on error.

        Fallback for router mode: when the main /slots endpoint returns
        HTTP 400 ("model name is missing from the request"), we query
        GET /models to find loaded child-process models, then call
        /slots on the relevant child's own port.

        If model_name is provided, only queries that model's child process.
        If model_name is None, queries all loaded child processes.
        """
        self._maybe_recreate()
        # llama-swap mode: llama-swap serves neither /slots at root nor /models;
        # the slots endpoint only exists on each model's own llama-server, reachable
        # via /upstream/{model}/slots. This MUST only ever be called with a model
        # that is (or is about to be) loaded — routing an idle/cold model's name here
        # would force llama-swap to load it and evict the active model.
        if BACKEND_MODE == "llama-swap" and model_name:
            try:
                resp = await self.client.get(
                    f"/upstream/{quote(model_name, safe='')}/slots"
                )
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPError as e:
                log.warning(
                    "Failed to get slots for model '%s' on %s: %s",
                    model_name, self.base_url, e,
                )
                return None
        # Fast path: normal (non-router) mode
        try:
            resp = await self.client.get("/slots")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400:
                log.info(
                    "Got 400 from /slots on %s — falling back to /models for router mode",
                    self.base_url,
                )
                return await self._get_slots_via_router_models(model_name)
            raise
        except httpx.HTTPError as e:
            log.warning("Failed to get slots info from %s: %s", self.base_url, e)
            return None

    async def _get_slots_via_router_models(self, model_name: Optional[str] = None) -> Optional[list]:
        """Query slots from loaded child processes via GET /models.

        If model_name is provided, only queries that model's child process.
        Otherwise queries all loaded child processes.
        """
        models = await self._parse_router_models()
        if not models:
            log.warning("No loaded models returned from /models on %s", self.base_url)
            return None

        # Filter to requested model if specified
        if model_name:
            matched = [m for m in models if m["name"] == model_name]
            if not matched:
                log.warning(
                    "Model '%s' not loaded, available models: %s",
                    model_name, [m["name"] for m in models],
                )
                return None
            models = matched

        all_slots = []
        for m in models:
            child_url = f"http://127.0.0.1:{m['port']}"
            slots = await self._get_child_slots(child_url)
            if slots and isinstance(slots, list):
                for s in slots:
                    s["_router_model"] = m["name"]
                    s["_router_port"] = m["port"]
                all_slots.extend(slots)
                log.warning(
                    "Child process %s:%d returned %d slots",
                    m["name"], m["port"], len(slots),
                )
            else:
                log.warning(
                    "Child process %s:%d returned no slots",
                    m["name"], m["port"],
                )

        if all_slots:
            return all_slots
        log.warning("No slots found from any child process on %s", self.base_url)
        return None

    async def discover_models(self) -> list[tuple[str, int]]:
        """Discover models served by this backend. Returns [(name, n_ctx)]."""
        self._maybe_recreate()

        # llama-swap mode: models are served by llama-swap's OpenAI /v1/models. It
        # lists every configured model regardless of load state (no per-model
        # status), with per-model n_ctx only when the config sets metadata (nested
        # under meta.llamaswap). Return ALL listed models so the backend can resolve
        # a requested model by name. Inventorising them is harmless — we never touch
        # a listed model's /upstream/... path merely because it appears here.
        if BACKEND_MODE == "llama-swap":
            return await self._discover_llama_swap_models()

        # Legacy llama.cpp router mode: GET /models returns only *loaded* models
        # with a status block. Fall back to /v1/models if unavailable.
        try:
            resp = await self.client.get("/models")
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
                models = []
                for entry in data["data"]:
                    status = entry.get("status") or {}
                    if status.get("value") != "loaded":
                        continue
                    name = entry.get("id", "")
                    n_ctx = DEFAULT_N_CTX
                    args = status.get("args") or []
                    for i, arg in enumerate(args):
                        if arg in ("-ctx", "-c", "--ctx-size") and i + 1 < len(args):
                            try:
                                n_ctx = int(args[i + 1])
                                break
                            except ValueError:
                                pass
                    if n_ctx == DEFAULT_N_CTX:
                        loaded = status.get("loaded_info") or {}
                        n_ctx = loaded.get("n_ctx") or loaded.get("n_ctx_train") or DEFAULT_N_CTX
                    if name:
                        models.append((name, int(n_ctx)))
                if models:
                    return models
                log.warning("Router /models returned no loaded models on %s", self.base_url)
        except httpx.HTTPError as e:
             log.warning("Router /models failed on %s: %s", self.base_url, e)

        # Generic /v1/models fallback (llama.cpp OpenAI endpoint): only the first
        # entry is needed in this mode.
        try:
            resp = await self.client.get("/v1/models")
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
                for entry in data["data"]:
                    meta = entry.get("meta")
                    name = entry.get("id", "")
                    n_ctx = DEFAULT_N_CTX
                    if meta and isinstance(meta, dict):
                        n_ctx = meta.get("n_ctx", DEFAULT_N_CTX)
                    if name:
                        return [(name, int(n_ctx))]
        except httpx.HTTPError as e:
              log.warning("Non-router /v1/models failed on %s: %s", self.base_url, e)

        log.warning("discover_models returned empty on %s (both router and non-router failed)", self.base_url)
        return []

    async def _discover_llama_swap_models(self) -> list[tuple[str, int]]:
        """Discover models from llama-swap's OpenAI /v1/models.

        Returns ALL listed models (n_ctx from meta.llamaswap.n_ctx when set). In
        llama-swap mode this endpoint always lists every configured model regardless
        of load state, so it cannot be used to infer what is currently loaded — callers
        must not slot-poll a discovered model unless it is the one being served.
        """
        try:
            resp = await self.client.get("/v1/models")
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as e:
            log.warning("llama-swap /v1/models discovery failed on %s: %s", self.base_url, e)
            return []

        models = []
        rows = data.get("data") if isinstance(data, dict) else None
        if isinstance(rows, list):
            for entry in rows:
                name = entry.get("id", "")
                if not name:
                    continue
                meta = entry.get("meta")
                if not isinstance(meta, dict):
                    meta = {}
                # llama-swap nests metadata under meta.llamaswap.<key>
                nested = meta.get("llamaswap") or {}
                n_ctx = nested.get("n_ctx") or meta.get("n_ctx")
                try:
                    n_ctx = int(n_ctx) if n_ctx else DEFAULT_N_CTX
                except (TypeError, ValueError):
                    n_ctx = DEFAULT_N_CTX
                models.append((name, n_ctx))
        if models:
            return models
        log.warning("llama-swap /v1/models returned no models on %s", self.base_url)
        return []
        return []
