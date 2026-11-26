#!/usr/bin/env python3
"""Size-based rerouting tests — no framework required.

Run with: python test_routing.py

These cover the pure decision helper (routing.py). The request-path wiring
(tokenize against the target, cache-scan ordering, fallback on failure) is
verified separately through a live proxycache instance.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import routing


def test_parse_simple_string_rule():
    rules = routing.parse_route_rules('{"inkling-2-mini": "inkling-2-mini-524k"}')
    assert rules == {"inkling-2-mini": {"target": "inkling-2-mini-524k",
                                        "reserve_tokens": None, "cache_group": None}}, rules


def test_parse_object_rule_with_reserve():
    rules = routing.parse_route_rules(
        '{"a": {"target": "b", "reserve_tokens": 512}}')
    assert rules == {"a": {"target": "b", "reserve_tokens": 512, "cache_group": None}}, rules


def test_parse_cache_group_only_rule():
    rules = routing.parse_route_rules('{"b": {"cache_group": "inkling"}}')
    assert rules == {"b": {"target": None, "reserve_tokens": None, "cache_group": "inkling"}}, rules
    # a namespace-only rule must never trigger a reroute
    assert routing.pick_target("b", "b", 300000, 0, 262144, rules) is None


def test_cache_namespace():
    rules = routing.parse_route_rules(
        '{"a": {"target": "b", "cache_group": "g"}, "b": {"cache_group": "g"}}')
    assert routing.cache_namespace("a", rules) == "g"
    assert routing.cache_namespace("b", rules) == "g"
    assert routing.cache_namespace("other", rules) == "other"
    assert routing.cache_namespace("a", {}) == "a"


def test_parse_malformed_disables_routing():
    assert routing.parse_route_rules("not json") == {}
    assert routing.parse_route_rules("[]") == {}
    assert routing.parse_route_rules('{"a": 42}') == {}
    assert routing.parse_route_rules('{"a": {"target": ""}}') == {}
    assert routing.parse_route_rules('{"a": {"target": "b", "reserve_tokens": "x"}}') == {}
    assert routing.parse_route_rules("") == {}


def test_routes_when_prompt_plus_reserve_exceeds_ctx():
    rules = {"m": {"target": "long", "reserve_tokens": None}}
    # 262144 ctx, 260k prompt, max_tokens 200 -> reserve 200, still fits
    assert routing.pick_target("m", "m", 260000, 200, 262144, rules) is None
    # 260k prompt + 8k reserve > 262144 -> reroute
    assert routing.pick_target("m", "m", 260000, 32768, 262144, rules) == "long"


def test_reserve_is_capped():
    rules = {"m": {"target": "long", "reserve_tokens": None}}
    # pi sends max_tokens=32768; the cap is 8192, so a 250k prompt still fits
    assert routing.pick_target("m", "m", 250000, 32768, 262144, rules) is None
    # ... but a 255k prompt with the cap does not
    assert routing.pick_target("m", "m", 255000, 32768, 262144, rules) == "long"


def test_unset_max_tokens_uses_cap():
    rules = {"m": {"target": "long", "reserve_tokens": None}}
    assert routing.pick_target("m", "m", 255000, None, 262144, rules) == "long"


def test_rule_matches_alias_or_canonical():
    rules = {"inkling-2-mini": {"target": "long", "reserve_tokens": None}}
    assert routing.pick_target("inkling", "inkling-2-mini", 300000, 0, 262144, rules) == "long"


def test_no_rule_no_reroute():
    assert routing.pick_target("m", "m", 300000, 32768, 262144, {}) is None
    assert routing.pick_target("other", "other", 300000, 32768, 262144,
                               {"m": {"target": "long", "reserve_tokens": None}}) is None


def test_no_self_reroute():
    rules = {"m": {"target": "m", "reserve_tokens": None}}
    assert routing.pick_target("m", "m", 300000, 32768, 262144, rules) is None
    rules = {"alias": {"target": "m", "reserve_tokens": None}}
    assert routing.pick_target("alias", "m", 300000, 32768, 262144, rules) is None


def test_degenerate_inputs():
    rules = {"m": {"target": "long", "reserve_tokens": None}}
    assert routing.pick_target("m", "m", 0, 0, 262144, rules) is None
    assert routing.pick_target("m", "m", 100, 0, 0, rules) is None
    assert routing.pick_target("m", "m", -5, 0, 262144, rules) is None


def test_per_rule_reserve_override():
    rules = {"m": {"target": "long", "reserve_tokens": 0}}
    # reserve 0 means "reroute only past ctx"
    assert routing.pick_target("m", "m", 262143, 0, 262144, rules, default_reserve=8192) is None
    assert routing.pick_target("m", "m", 262145, 0, 262144, rules, default_reserve=8192) == "long"


def main():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
