# -*- coding: utf-8 -*-
"""Targeted tests for llama-swap mode paths in llama_client.py.

These verify the committed llama-swap handling:
- discovery reads llama-swap's /v1/models (all models, no per-model status) and
  returns ALL listed models (not just the first), using nested meta.llamaswap.n_ctx;
- the legacy router GET /models returning 404/empty (this llama-swap build) does
  NOT crash discovery — it falls through to /v1/models;
- /apply-template and /tokenize route through /upstream/{model}/... in llama-swap
  mode (llama-swap 404s them at root) and stay at root in llama-cpp mode;
- get_slots_info routes through /upstream/{model}/slots in llama-swap mode only.
"""
import asyncio, os, sys
from unittest.mock import AsyncMock, MagicMock
sys.path.insert(0, os.path.dirname(__file__))

import llama_client as lc
from llama_client import LlamaClient

def run(coro):
    return asyncio.run(coro)


def _set_mode(mode):
    import config
    config.BACKEND_MODE = mode
    lc.BACKEND_MODE = mode


def test_discover_llama_swap_reads_v1_models_all():
    """discovery returns ALL /v1/models entries with nested llama-swap n_ctx."""
    _set_mode("llama-swap")
    client = LlamaClient("http://127.0.0.1:9999")
    class Resp:
        def raise_for_status(self): pass
        def json(self):
            return {"data":[
                {"id":"gemma-4-26b-a4b-it"},
                {"id":"deepseek-v4-flash","meta":{"llamaswap":{"n_ctx":262144}}},
                {"id":"qwen3.6-27b","meta":{"n_ctx":8192}},
            ]}
    client.client.get = AsyncMock(return_value=Resp())
    got = run(client.discover_models())
    urls = [c[0][0] for c in client.client.get.call_args_list]
    assert urls == ["/v1/models"], urls
    d = dict(got)
    assert set(d) == {"gemma-4-26b-a4b-it", "deepseek-v4-flash", "qwen3.6-27b"}, d
    assert d["deepseek-v4-flash"] == 262144, d
    assert d["qwen3.6-27b"] == 8192, d
    print("PASS: discover llama-swap all models + nested n_ctx ->", got)


def test_discover_llama_cpp_router_404_falls_through():
    """llama-cpp router /models returning 404 (empty body) must NOT crash discovery."""
    _set_mode("llama-cpp")
    client = LlamaClient("http://127.0.0.1:9999")
    import httpx
    class RouterResp:
        status_code = 404
        def __init__(self):
            self.reason_phrase = "Not Found"
            if not hasattr(self, "request"):
                self.request = MagicMock()
        def raise_for_status(self):
            raise httpx.HTTPStatusError("404 Not Found", request=self.request, response=self)
        def json(self):
            return ""
    # /models returns 404 (compatible empty-body); /v1/models returns the list
    good = {"data":[{"id":"deepseek-v4-flash"}]}
    good_resp = MagicMock()
    good_resp.raise_for_status.return_value = None
    good_resp.json.return_value = good
    client.client.get = AsyncMock(side_effect=[RouterResp(), good_resp])
    got = run(client.discover_models())
    names = [n for n, _ in got]
    assert "deepseek-v4-flash" in names, names
    urls = [c[0][0] for c in client.client.get.call_args_list]
    assert urls == ["/models", "/v1/models"], urls
    print("PASS: llama-cpp router /models 404 falls through to /v1/models")


def test_get_slots_info_llama_swap_upstream_path():
    _set_mode("llama-swap")
    client = LlamaClient("http://127.0.0.1:9999")
    class Resp:
        def raise_for_status(self): pass
        def json(self): return [{"id":0}]
    client.client.get = AsyncMock(return_value=Resp())
    got = run(client.get_slots_info("deepseek-v4-flash"))
    assert got == [{"id":0}]
    assert str(client.client.get.call_args[0][0]) == "/upstream/deepseek-v4-flash/slots"
    print("PASS: get_slots_info llama-swap upstream path")


def test_tokenize_apply_template_llama_swap_upstream_urls():
    _set_mode("llama-swap")
    client = LlamaClient("http://127.0.0.1:9999")
    urls = []
    class Resp:
        def raise_for_status(self): pass
        def json(self): return {"tokens":[9],"prompt":"p"}
    async def fake_post(url, **k):
        urls.append(str(url)); return Resp()
    client.client.post = fake_post
    run(client.tokenize("x", add_special=False, model_name="deepseek-v4-flash"))
    run(client.apply_chat_template([{"role":"user","content":"x"}], "deepseek-v4-flash"))
    assert urls[0] == "/upstream/deepseek-v4-flash/tokenize", urls
    assert urls[1] == "/upstream/deepseek-v4-flash/apply-template", urls
    print("PASS: tokenize/apply-template llama-swap URLs ->", urls)


def test_llama_cpp_mode_unchanged():
    _set_mode("llama-cpp")
    client = LlamaClient("http://127.0.0.1:9999")
    urls = []
    class Resp:
        def raise_for_status(self): pass
        def json(self): return {"tokens":[5],"prompt":"p"}
    async def fake_post(url, **k):
        urls.append(str(url)); return Resp()
    client.client.post = fake_post
    run(client.tokenize("x", add_special=False, model_name="whatever"))
    run(client.apply_chat_template([{"role":"user","content":"x"}], "whatever"))
    assert urls == ["/tokenize","/apply-template"], urls
    class SlotsResp:
        def raise_for_status(self): pass
        def json(self): return [{"id":0}]
    client.client.get = AsyncMock(return_value=SlotsResp())
    run(client.get_slots_info("whatever"))
    assert str(client.client.get.call_args[0][0]) == "/slots"
    print("PASS: llama-cpp mode unchanged ->", urls)


if __name__ == "__main__":
    for f in [test_discover_llama_swap_reads_v1_models_all,
              test_discover_llama_cpp_router_404_falls_through,
              test_get_slots_info_llama_swap_upstream_path,
              test_tokenize_apply_template_llama_swap_upstream_urls,
              test_llama_cpp_mode_unchanged]:
        f()
    print("ALL llama-swap mode tests passed.")
