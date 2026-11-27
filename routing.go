// routing.go — size-based model rerouting and shared KV cache namespaces.
//
// A request that no longer fits the context of the model the client asked for
// is handed to a larger-context sibling of the same weights instead of being
// rejected by the backend. The decision happens after the backend tokenizes
// the rendered prompt, so it uses the backend's own token count rather than a
// character heuristic (a tokenizer estimate would be wrong across languages
// and code).
//
// Configuration (environment, JSON):
//
//	ROUTE_RULES='{"inkling-2-mini": "inkling-2-mini-524k"}'
//	ROUTE_RULES='{"inkling-2-mini": {"target": "inkling-2-mini-524k",
//	                                "reserve_tokens": 8192,
//	                                "cache_group": "inkling"}}'
//
// Keys are matched against the discovered canonical model name first, then the
// name the client sent (so llama-swap aliases work). Values are either a target
// model name or an object with target / reserve_tokens / cache_group.
//
// cache_group lets two models that run the same weights with the same KV
// quantization share one on-disk KV cache namespace, so a request that reroutes
// from the short-context model to the long-context one restores the prefix
// instead of re-prefilling it. llama.cpp's sequence state is position/cell
// based (state_write/state_read), not stride based, so a slot saved under one
// --ctx-size restores into another as long as the saved token count fits the
// destination context (the destination-side guard lives in kvmeta.go). Both
// sides must carry the same group; a group entry may omit target (it only
// names the namespace).
//
// The trigger is
//
//	prompt_tokens + reserve > n_ctx(requested model)
//
// where reserve is the request's max_tokens capped by reserve_tokens (default
// ROUTE_RESERVE_TOKENS, 8192). Capping matters: agent clients send
// max_tokens=32768 on every request, and reserving all of it would push
// 230k-token prompts onto the slow long-context model even though the answer
// is a few hundred tokens.

package proxycache

import (
	"encoding/json"
	"os"
	"strconv"
	"strings"
)

// DefaultRouteReserveTokens is the reserve held back from the model's context
// when neither the rule nor ROUTE_RESERVE_TOKENS says otherwise.
const DefaultRouteReserveTokens = 8192

// RouteRule is one parsed ROUTE_RULES entry.
type RouteRule struct {
	// Target is the larger-context model that takes over a prompt that no
	// longer fits. "" means the rule only names a cache namespace.
	Target string
	// ReserveTokens overrides RouteReserveTokens for this rule.
	ReserveTokens *int
	// CacheGroup is the shared KV cache namespace, "" for per-model keying.
	CacheGroup string
}

var (
	// RouteRules is the parsed ROUTE_RULES value. Empty disables rerouting and
	// leaves every model in its own cache namespace.
	RouteRules = ParseRouteRules(os.Getenv("ROUTE_RULES"))
	// RouteReserveTokens is the default number of tokens reserved for the
	// answer when deciding whether a prompt still fits.
	RouteReserveTokens = EnvInt("ROUTE_RESERVE_TOKENS", DefaultRouteReserveTokens)
)

// ParseRouteRules parses the ROUTE_RULES env value into {model: RouteRule}.
//
// Never panics: malformed JSON disables rerouting (empty map) with a log line,
// and one bad entry is ignored instead of taking the whole configuration down.
func ParseRouteRules(raw string) map[string]RouteRule {
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	var data any
	if err := json.Unmarshal([]byte(raw), &data); err != nil {
		logError("routing", "ROUTE_RULES is not valid JSON (%v) — rerouting disabled", err)
		return nil
	}
	obj, ok := data.(map[string]any)
	if !ok {
		logError("routing", "ROUTE_RULES must be a JSON object — rerouting disabled")
		return nil
	}
	rules := make(map[string]RouteRule, len(obj))
	for model, spec := range obj {
		rule, ok := parseRouteRule(model, spec)
		if !ok {
			continue
		}
		rules[model] = rule
	}
	return rules
}

// parseRouteRule validates one ROUTE_RULES entry. A false return drops the
// entry (with the reason logged); the rest of the configuration still applies.
func parseRouteRule(model string, spec any) (RouteRule, bool) {
	var target, group, reserve any
	switch s := spec.(type) {
	case string:
		target = s
	case map[string]any:
		target = s["target"]
		group = s["cache_group"]
		reserve = s["reserve_tokens"]
	default:
		logError("routing", "ROUTE_RULES['%s'] must be a model name or object — ignoring", model)
		return RouteRule{}, false
	}

	rule := RouteRule{}
	if target != nil {
		s, isStr := target.(string)
		s = strings.TrimSpace(s)
		if !isStr || s == "" {
			logError("routing", "ROUTE_RULES['%s'].target must be a non-empty string — ignoring", model)
			return RouteRule{}, false
		}
		rule.Target = s
	}
	if group != nil {
		s, isStr := group.(string)
		s = strings.TrimSpace(s)
		if !isStr || s == "" {
			logError("routing", "ROUTE_RULES['%s'].cache_group must be a non-empty string — ignoring", model)
			return RouteRule{}, false
		}
		rule.CacheGroup = s
	}
	if rule.Target == "" && rule.CacheGroup == "" {
		logError("routing", "ROUTE_RULES['%s'] has neither target nor cache_group — ignoring", model)
		return RouteRule{}, false
	}
	if reserve != nil {
		n, ok := routeInt(reserve)
		if !ok || n < 0 {
			logError("routing", "ROUTE_RULES['%s'].reserve_tokens must be a non-negative integer — ignoring", model)
			return RouteRule{}, false
		}
		rule.ReserveTokens = &n
	}
	return rule, true
}

// routeInt mirrors Python's int(): JSON numbers truncate toward zero and
// numeric strings parse. Booleans and everything else are rejected (Python
// would coerce True to 1; a boolean reserve is a configuration mistake).
func routeInt(v any) (int, bool) {
	switch x := v.(type) {
	case float64:
		return int(x), true
	case int:
		return x, true
	case string:
		if n, err := strconv.Atoi(strings.TrimSpace(x)); err == nil {
			return n, true
		}
	}
	return 0, false
}

// PickTarget returns the model that should serve the request, or "" to serve
// it as asked. Pure (no I/O) so the decision is unit-testable.
//
// requested is the name the client sent, canonical the discovered model it
// resolved to; rules are looked up by canonical name first, then by requested
// name.
func PickTarget(requested, canonical string, promptTokens int, maxTokens any, nCtx int, rules map[string]RouteRule, defaultReserve int) string {
	if len(rules) == 0 || promptTokens <= 0 || nCtx <= 0 {
		return ""
	}
	rule, ok := rules[canonical]
	if !ok {
		rule, ok = rules[requested]
	}
	if !ok || rule.Target == "" {
		return ""
	}
	if rule.Target == canonical || rule.Target == requested {
		return "" // already served by that model
	}

	capTok := defaultReserve
	if rule.ReserveTokens != nil {
		capTok = *rule.ReserveTokens
	}
	maxTok, ok := routeInt(maxTokens)
	if !ok || maxTok < 0 {
		maxTok = 0 // unset/unparseable max_tokens: reserve the whole cap
	}
	reserve := capTok
	if maxTok > 0 && maxTok < capTok {
		reserve = maxTok
	}

	if promptTokens+reserve <= nCtx {
		return ""
	}
	return rule.Target
}

// maxTokensFromRequest resolves the client's requested completion length the
// way the Python service does: max_tokens, falling back to max_output_tokens
// when the former is absent or zero. The raw value is passed through so
// PickTarget can treat unparseable values as "unset".
func maxTokensFromRequest(requestJSON map[string]any) any {
	if v, ok := requestJSON["max_tokens"]; ok && pyBool(v) {
		return v
	}
	if v, ok := requestJSON["max_output_tokens"]; ok && pyBool(v) {
		return v
	}
	return nil
}

// ResolveCacheNamespace maps a model name to its on-disk KV namespace: the
// model's cache_group when it has one, otherwise the model name itself. Only
// models explicitly configured into a group share entries; everything else
// keeps the historical per-model keying.
func ResolveCacheNamespace(modelName string, rules map[string]RouteRule) string {
	if rule, ok := rules[modelName]; ok && rule.CacheGroup != "" {
		return rule.CacheGroup
	}
	return modelName
}

// CacheNamespace resolves a model name's KV cache namespace with the
// configured RouteRules.
func CacheNamespace(modelName string) string {
	return ResolveCacheNamespace(modelName, RouteRules)
}
