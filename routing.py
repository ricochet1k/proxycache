# routing.py
# -*- coding: utf-8 -*-

"""Size-based model rerouting for proxycache.

A request that no longer fits the context of the model the client asked for is
handed to a larger-context sibling of the same weights, instead of being
rejected by the backend with a 400. The decision happens after the backend
tokenizes the rendered prompt, so it uses the backend's own token count rather
than a character heuristic (a tokenizer estimate would be wrong across
languages and code).

Configuration (environment, JSON):

    ROUTE_RULES='{"inkling-2-mini": "inkling-2-mini-524k"}'

Keys are matched against the discovered canonical model name first, then the
name the client sent (so llama-swap aliases work). Values are either a target
model name or ``{"target": "...", "reserve_tokens": N, "cache_group": "..."}``.

``cache_group`` lets two models that run the *same weights with the same KV
quantization* share one on-disk KV cache namespace, so a request that reroutes
from the short-context model to the long-context one restores the prefix
instead of re-prefilling it. llama.cpp's sequence state is position/cell based
(see llama-kv-cache.cpp state_write/state_read), not stride based, so a slot
saved under one --ctx-size restores into another as long as the saved token
count fits the destination context. Both sides must carry the same group; a
group entry may omit ``target`` (it only names the namespace).

The trigger is::

    prompt_tokens + reserve > n_ctx(requested model)

where ``reserve`` is the request's ``max_tokens`` capped by
``reserve_tokens`` (default ``ROUTE_RESERVE_TOKENS``, 8192). Capping matters:
agent clients send max_tokens=32768 on every request, and reserving all of it
would push 230k-token prompts onto the slow long-context model even though the
answer is a few hundred tokens.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

DEFAULT_RESERVE_TOKENS = 8192


def parse_route_rules(raw: str) -> Dict[str, Dict[str, Any]]:
    """Parse the ROUTE_RULES env value into {model: {target, reserve_tokens}}.

    Never raises: a malformed value disables rerouting rather than taking the
    proxy down at import time.
    """
    if not raw or not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except ValueError as exc:
        log.error("ROUTE_RULES is not valid JSON (%s) — rerouting disabled", exc)
        return {}
    if not isinstance(data, dict):
        log.error("ROUTE_RULES must be a JSON object — rerouting disabled")
        return {}

    rules: Dict[str, Dict[str, Any]] = {}
    for model, spec in data.items():
        group = None
        if isinstance(spec, str):
            target, reserve = spec, None
        elif isinstance(spec, dict):
            target = spec.get("target")
            reserve = spec.get("reserve_tokens")
            group = spec.get("cache_group")
        else:
            log.error("ROUTE_RULES['%s'] must be a model name or object — ignoring", model)
            continue
        if group is not None and (not isinstance(group, str) or not group.strip()):
            log.error("ROUTE_RULES['%s'].cache_group must be a non-empty string — ignoring", model)
            continue
        if target is not None and (not isinstance(target, str) or not target.strip()):
            log.error("ROUTE_RULES['%s'].target must be a non-empty string — ignoring", model)
            continue
        if target is None and group is None:
            log.error("ROUTE_RULES['%s'] has neither target nor cache_group — ignoring", model)
            continue
        if reserve is not None:
            try:
                reserve = int(reserve)
            except (TypeError, ValueError):
                log.error("ROUTE_RULES['%s'].reserve_tokens is not an integer — ignoring", model)
                continue
            if reserve < 0:
                log.error("ROUTE_RULES['%s'].reserve_tokens is negative — ignoring", model)
                continue
        rules[str(model)] = {
            "target": target.strip() if isinstance(target, str) else None,
            "reserve_tokens": reserve,
            "cache_group": group.strip() if isinstance(group, str) else None,
        }
    return rules


def pick_target(
    requested_name: str,
    canonical_name: str,
    prompt_tokens: int,
    max_tokens: Any,
    n_ctx: int,
    rules: Dict[str, Dict[str, Any]],
    default_reserve: int = DEFAULT_RESERVE_TOKENS,
) -> Optional[str]:
    """Return the model to reroute to, or None to serve the request as asked.

    Pure function (no I/O) so the decision is unit-testable without backends.
    """
    if not rules or prompt_tokens <= 0 or n_ctx <= 0:
        return None

    rule = rules.get(canonical_name) or rules.get(requested_name)
    if not rule:
        return None

    target = rule.get("target")
    if not target or target in (canonical_name, requested_name):
        return None

    cap = rule.get("reserve_tokens")
    if cap is None:
        cap = default_reserve
    try:
        max_tokens = int(max_tokens)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        max_tokens = 0
    reserve = min(max_tokens, cap) if max_tokens > 0 else cap

    if prompt_tokens + reserve <= n_ctx:
        return None
    return target


def cache_namespace(model_name: str, rules: Dict[str, Dict[str, Any]]) -> str:
    """Cache key namespace for a model: its cache_group, or the model name.

    Only models explicitly configured into the same group share on-disk KV
    entries. Everything else keeps the historical per-model keying.
    """
    rule = rules.get(model_name)
    if rule and rule.get("cache_group"):
        return rule["cache_group"]
    return model_name
