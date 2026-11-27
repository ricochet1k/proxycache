package tests

import (
	"net/http"
	"proxycache"
	"reflect"
	"strconv"
	"testing"
)

// --- ROUTE_RULES parsing ---

func intp(n int) *int { return &n }

func withRouteRules(t *testing.T, raw string) map[string]proxycache.RouteRule {
	t.Helper()
	oldRules, oldReserve := proxycache.RouteRules, proxycache.RouteReserveTokens
	proxycache.RouteRules = proxycache.ParseRouteRules(raw)
	proxycache.RouteReserveTokens = proxycache.DefaultRouteReserveTokens
	t.Cleanup(func() {
		proxycache.RouteRules, proxycache.RouteReserveTokens = oldRules, oldReserve
	})
	return proxycache.RouteRules
}

func TestParseRouteRulesStringForm(t *testing.T) {
	got := proxycache.ParseRouteRules(`{"inkling-2-mini": "inkling-2-mini-524k"}`)
	want := map[string]proxycache.RouteRule{
		"inkling-2-mini": {Target: "inkling-2-mini-524k"},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("rules = %#v, want %#v", got, want)
	}
}

func TestParseRouteRulesObjectForm(t *testing.T) {
	got := proxycache.ParseRouteRules(`{"a": {"target": "b", "reserve_tokens": 512}}`)
	want := map[string]proxycache.RouteRule{"a": {Target: "b", ReserveTokens: intp(512)}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("rules = %#v, want %#v", got, want)
	}

	got = proxycache.ParseRouteRules(`{"inkling": {"target": " long ", "reserve_tokens": "1024", "cache_group": " inkling "}}`)
	want = map[string]proxycache.RouteRule{"inkling": {Target: "long", ReserveTokens: intp(1024), CacheGroup: "inkling"}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("trimmed rules = %#v, want %#v", got, want)
	}

	got = proxycache.ParseRouteRules(`{"m": {"target": null, "cache_group": "g"}}`)
	want = map[string]proxycache.RouteRule{"m": {CacheGroup: "g"}}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("null-target rules = %#v, want %#v", got, want)
	}
}

func TestParseRouteRulesGroupOnly(t *testing.T) {
	rules := proxycache.ParseRouteRules(`{"b": {"cache_group": "inkling"}}`)
	want := map[string]proxycache.RouteRule{"b": {CacheGroup: "inkling"}}
	if !reflect.DeepEqual(rules, want) {
		t.Fatalf("rules = %#v, want %#v", rules, want)
	}
	// A namespace-only rule must never trigger a reroute.
	if got := proxycache.PickTarget("b", "b", 300000, 0, 262144, rules, 8192); got != "" {
		t.Errorf("PickTarget with group-only rule = %q, want no reroute", got)
	}
}

func TestParseRouteRulesMalformed(t *testing.T) {
	cases := []struct {
		name string
		raw  string
	}{
		{"empty", ""},
		{"blank", "   "},
		{"not json", "not json"},
		{"array", "[]"},
		{"number entry", `{"a": 42}`},
		{"empty target", `{"a": {"target": ""}}`},
		{"blank target", `{"a": {"target": "  "}}`},
		{"non-string target", `{"a": {"target": 7}}`},
		{"non-int reserve", `{"a": {"target": "b", "reserve_tokens": "x"}}`},
		{"negative reserve", `{"a": {"target": "b", "reserve_tokens": -1}}`},
		{"bool reserve", `{"a": {"target": "b", "reserve_tokens": true}}`},
		{"blank cache group", `{"a": {"cache_group": " "}}`},
		{"neither target nor group", `{"a": {"reserve_tokens": 5}}`},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if rules := proxycache.ParseRouteRules(c.raw); len(rules) != 0 {
				t.Errorf("ParseRouteRules(%q) = %#v, want empty", c.raw, rules)
			}
		})
	}
}

func TestParseRouteRulesOneBadEntryKeepsTheRest(t *testing.T) {
	rules := proxycache.ParseRouteRules(`{"a": 42, "b": "c", "d": {"target": "", "cache_group": "g"}}`)
	want := map[string]proxycache.RouteRule{"b": {Target: "c"}}
	if !reflect.DeepEqual(rules, want) {
		t.Errorf("rules = %#v, want %#v", rules, want)
	}
}

// --- Reroute trigger ---

func TestPickTargetFitsWithoutReserve(t *testing.T) {
	rules := map[string]proxycache.RouteRule{"m": {Target: "long"}}
	// 262144 ctx, 260k prompt, max_tokens 200 -> reserve 200, still fits.
	if got := proxycache.PickTarget("m", "m", 260000, 200, 262144, rules, 8192); got != "" {
		t.Errorf("PickTarget = %q, want no reroute", got)
	}
	// max_tokens 32768 caps at 8192: 260k + 8k > 262144 -> reroute.
	if got := proxycache.PickTarget("m", "m", 260000, 32768, 262144, rules, 8192); got != "long" {
		t.Errorf("PickTarget = %q, want long", got)
	}
}

func TestPickTargetReserveIsCapped(t *testing.T) {
	rules := map[string]proxycache.RouteRule{"m": {Target: "long"}}
	// pi sends max_tokens=32768; the cap is 8192, so a 250k prompt still fits.
	if got := proxycache.PickTarget("m", "m", 250000, 32768, 262144, rules, 8192); got != "" {
		t.Errorf("PickTarget(250k) = %q, want no reroute", got)
	}
	// ... but a 255k prompt with the cap does not.
	if got := proxycache.PickTarget("m", "m", 255000, 32768, 262144, rules, 8192); got != "long" {
		t.Errorf("PickTarget(255k) = %q, want long", got)
	}
	// max_tokens below the cap is honored as-is.
	if got := proxycache.PickTarget("m", "m", 262000, 100, 262144, rules, 8192); got != "" {
		t.Errorf("PickTarget(under cap) = %q, want no reroute", got)
	}
	if got := proxycache.PickTarget("m", "m", 262100, 100, 262144, rules, 8192); got != "long" {
		t.Errorf("PickTarget(over ctx) = %q, want long", got)
	}
}

func TestPickTargetUnsetMaxTokensUsesCap(t *testing.T) {
	rules := map[string]proxycache.RouteRule{"m": {Target: "long"}}
	for _, maxTokens := range []any{nil, float64(0), "", "x", false} {
		if got := proxycache.PickTarget("m", "m", 255000, maxTokens, 262144, rules, 8192); got != "long" {
			t.Errorf("PickTarget(max_tokens=%#v) = %q, want long", maxTokens, got)
		}
	}
	// Numeric strings parse, like Python's int().
	if got := proxycache.PickTarget("m", "m", 260000, "32768", 262144, rules, 8192); got != "long" {
		t.Errorf("PickTarget(max_tokens=\"32768\") = %q, want long", got)
	}
}

func TestPickTargetRuleMatchesAliasOrCanonical(t *testing.T) {
	rules := map[string]proxycache.RouteRule{"inkling-2-mini": {Target: "long"}}
	// The client sent the llama-swap alias; the rule is keyed by canonical name.
	if got := proxycache.PickTarget("inkling", "inkling-2-mini", 300000, 0, 262144, rules, 8192); got != "long" {
		t.Errorf("canonical-name match = %q, want long", got)
	}
	// Canonical name wins over an alias key when both have rules.
	both := map[string]proxycache.RouteRule{
		"inkling":        {Target: "alias-target"},
		"inkling-2-mini": {Target: "long"},
	}
	if got := proxycache.PickTarget("inkling", "inkling-2-mini", 300000, 0, 262144, both, 8192); got != "long" {
		t.Errorf("canonical precedence = %q, want long", got)
	}
	// The requested name is used when the canonical one has no rule.
	aliasOnly := map[string]proxycache.RouteRule{"inkling": {Target: "long"}}
	if got := proxycache.PickTarget("inkling", "inkling-2-mini", 300000, 0, 262144, aliasOnly, 8192); got != "long" {
		t.Errorf("requested-name match = %q, want long", got)
	}
}

func TestPickTargetNoRuleNoReroute(t *testing.T) {
	if got := proxycache.PickTarget("m", "m", 300000, 32768, 262144, nil, 8192); got != "" {
		t.Errorf("no rules = %q, want no reroute", got)
	}
	rules := map[string]proxycache.RouteRule{"m": {Target: "long"}}
	if got := proxycache.PickTarget("other", "other", 300000, 32768, 262144, rules, 8192); got != "" {
		t.Errorf("unrelated model = %q, want no reroute", got)
	}
}

func TestPickTargetNoSelfReroute(t *testing.T) {
	same := map[string]proxycache.RouteRule{"m": {Target: "m"}}
	if got := proxycache.PickTarget("m", "m", 300000, 32768, 262144, same, 8192); got != "" {
		t.Errorf("self target = %q, want no reroute", got)
	}
	// Rule keyed by the alias, target equal to the resolved canonical model.
	viaCanonical := map[string]proxycache.RouteRule{"alias": {Target: "m"}}
	if got := proxycache.PickTarget("alias", "m", 300000, 32768, 262144, viaCanonical, 8192); got != "" {
		t.Errorf("target==canonical = %q, want no reroute", got)
	}
}

func TestPickTargetDegenerateInputs(t *testing.T) {
	rules := map[string]proxycache.RouteRule{"m": {Target: "long"}}
	if got := proxycache.PickTarget("m", "m", 0, 0, 262144, rules, 8192); got != "" {
		t.Errorf("zero prompt = %q, want no reroute", got)
	}
	if got := proxycache.PickTarget("m", "m", 100, 0, 0, rules, 8192); got != "" {
		t.Errorf("zero ctx = %q, want no reroute", got)
	}
	if got := proxycache.PickTarget("m", "m", -5, 0, 262144, rules, 8192); got != "" {
		t.Errorf("negative prompt = %q, want no reroute", got)
	}
}

func TestPickTargetPerRuleReserveOverride(t *testing.T) {
	rules := map[string]proxycache.RouteRule{"m": {Target: "long", ReserveTokens: intp(0)}}
	// Reserve 0 means "reroute only past ctx".
	if got := proxycache.PickTarget("m", "m", 262143, 0, 262144, rules, 8192); got != "" {
		t.Errorf("fits = %q, want no reroute", got)
	}
	if got := proxycache.PickTarget("m", "m", 262145, 0, 262144, rules, 8192); got != "long" {
		t.Errorf("over ctx = %q, want long", got)
	}
	// The per-rule reserve replaces the default, not the max_tokens cap.
	if got := proxycache.PickTarget("m", "m", 200000, 32768, 262144, rules, 8192); got != "" {
		t.Errorf("reserve 0 with large max_tokens = %q, want no reroute", got)
	}
}

// --- Cache namespaces ---

func TestResolveCacheNamespace(t *testing.T) {
	rules := proxycache.ParseRouteRules(
		`{"a": {"target": "b", "cache_group": "g"}, "b": {"cache_group": "g"}}`)
	if got := proxycache.ResolveCacheNamespace("a", rules); got != "g" {
		t.Errorf("namespace(a) = %q, want g", got)
	}
	if got := proxycache.ResolveCacheNamespace("b", rules); got != "g" {
		t.Errorf("namespace(b) = %q, want g", got)
	}
	if got := proxycache.ResolveCacheNamespace("other", rules); got != "other" {
		t.Errorf("namespace(other) = %q, want other", got)
	}
	if got := proxycache.ResolveCacheNamespace("a", nil); got != "a" {
		t.Errorf("namespace(a, no rules) = %q, want a", got)
	}
}

func TestMetaKeyUsesCacheNamespace(t *testing.T) {
	tokens := []int{1, 2, 3}
	withRouteRules(t, `{"inkling-2-mini": {"target": "inkling-2-mini-524k", "cache_group": "inkling"}, "inkling-2-mini-524k": {"cache_group": "inkling"}}`)
	if got, want := proxycache.MetaKey("inkling-2-mini-524k", tokens), proxycache.MetaKey("inkling-2-mini", tokens); got != want {
		t.Errorf("sibling keys differ: %s != %s", got, want)
	}
	withRouteRules(t, "")
	if proxycache.MetaKey("inkling-2-mini", tokens) == proxycache.MetaKey("inkling-2-mini-524k", tokens) {
		t.Error("keys of different models collide without a cache_group")
	}
}

func TestCacheGroupSharesMetaEntries(t *testing.T) {
	withTempMetaDir(t)
	withRouteRules(t, `{"inkling-2-mini": {"target": "inkling-2-mini-524k", "cache_group": "inkling"}, "inkling-2-mini-524k": {"cache_group": "inkling"}}`)
	be := "127.0.0.1-8081"
	tokens := []int{7, 8, 9}
	blocks := proxycache.BlockHashesFromTokens(tokens, proxycache.WordsPerBlock)
	// Saved while serving the short-context model, under the shared namespace.
	proxycache.GetKVMeta().WriteMeta(proxycache.MetaKey("inkling-2-mini", tokens), len(tokens), blocks,
		proxycache.WordsPerBlock, proxycache.CacheNamespace("inkling-2-mini"), be, "", 4096)

	if v := proxycache.CacheNamespace("inkling-2-mini"); v != "inkling" {
		t.Fatalf("CacheNamespace = %q, want inkling", v)
	}
	// The long-context sibling finds it: same namespace, same prefix.
	mc := proxycache.GetKVMeta().FindBestCandidates(blocks, proxycache.WordsPerBlock, 0.4, "inkling-2-mini-524k", be, "", 524288)
	if !mc.BestFound {
		t.Fatalf("sibling lookup found no entry under the shared namespace")
	}
	// A model outside the group does not.
	if other := proxycache.GetKVMeta().FindBestCandidates(blocks, proxycache.WordsPerBlock, 0.4, "other-model", be, "", 524288); other.BestFound {
		t.Errorf("unrelated model matched a grouped entry: %#v", other)
	}
}

func TestFindBestRestoreCandidateSkipsOversizedEntries(t *testing.T) {
	withTempMetaDir(t)
	be := "be1"
	req := []string{"b1", "b2", "b3"}
	proxycache.GetKVMeta().WriteMeta("fits", 50, req, 100, "m", be, "", 0)
	proxycache.GetKVMeta().WriteMeta("too-big", 5000, req, 100, "m", be, "", 0)

	// maxTokens = destination context: the 5000-token entry cannot be restored
	// into a 100-token slot, so it must not be offered.
	k, _, ok := proxycache.GetKVMeta().FindBestRestoreCandidate(req, 100, 0.4, "m", be, 100)
	if !ok || k != "fits" {
		t.Errorf("FindBestRestoreCandidate(maxTokens=100) = (%q, ok=%v), want fits", k, ok)
	}
	// An entry exactly at the bound is allowed.
	proxycache.GetKVMeta().WriteMeta("exact", 100, req, 100, "m", be, "", 0)
	if k, _, ok := proxycache.GetKVMeta().FindBestRestoreCandidate(req, 100, 0.4, "m", be, 100); !ok || (k != "fits" && k != "exact") {
		t.Errorf("FindBestRestoreCandidate(exact bound) = (%q, ok=%v), want an entry with n_tokens<=100", k, ok)
	}
	// maxTokens = 0 disables the guard.
	if _, _, ok := proxycache.GetKVMeta().FindBestRestoreCandidate(req, 100, 0.4, "m", be, 0); !ok {
		t.Error("FindBestRestoreCandidate(maxTokens=0) found nothing, want any entry")
	}
}

func TestFindBestCandidatesSkipsOversizedEntries(t *testing.T) {
	withTempMetaDir(t)
	be := "be1"
	req := []string{"b1", "b2", "b3"}
	proxycache.GetKVMeta().WriteMeta("small", 10, req, 100, "m", be, "conv-1", 0)
	proxycache.GetKVMeta().WriteMeta("huge", 9000, req, 100, "m", be, "conv-1", 0)

	mc := proxycache.GetKVMeta().FindBestCandidates(req, 100, 0.4, "m", be, "conv-1", 1000)
	if !mc.BestFound || mc.BestKey != "small" {
		t.Errorf("best = (%q, ok=%v), want small", mc.BestKey, mc.BestFound)
	}
	if !mc.ConvFound || mc.ConvKey != "small" {
		t.Errorf("conversation best = (%q, ok=%v), want small", mc.ConvKey, mc.ConvFound)
	}
}

// --- Reroute wiring through the chat pipeline ---

const (
	shortModel = "inkling-2-mini"
	longModel  = "inkling-2-mini-524k"
	shortCtx   = 262144
	longCtx    = 524288
	// routeRuleJSON is the deployment shape: reroute the short model to its
	// long-context sibling and share one cache namespace between them.
	routeRuleJSON = `{"inkling-2-mini": {"target": "inkling-2-mini-524k", "reserve_tokens": 8192, "cache_group": "inkling"}, "inkling-2-mini-524k": {"cache_group": "inkling"}}`
)

// newReroutePair starts a short- and a long-context mock backend, both deriving
// the same token stream from the prompt, and returns them with their keys.
func newReroutePair(t *testing.T, tokens []int) (*mockLlama, *mockLlama, string, string) {
	t.Helper()
	short := newMockLlama(t, shortModel, shortCtx, tokens, 1)
	long := newMockLlama(t, longModel, longCtx, tokens, 1)
	withTestBackend(t, []map[string]any{
		{"url": short.srv.URL, "cache_dir": t.TempDir()},
		{"url": long.srv.URL, "cache_dir": t.TempDir()},
	})
	markBackendsUp(proxycache.GetBackendManager())
	return short, long, backendKeyFromURL(short.srv.URL), backendKeyFromURL(long.srv.URL)
}

func reroutedBody(maxTokens int) string {
	return `{"model": "` + shortModel + `", "max_tokens": ` + strconv.Itoa(maxTokens) +
		`, "messages": [{"role": "user", "content": "hello"}]}`
}

func TestChatReroutesWhenPromptNoLongerFits(t *testing.T) {
	withTempMetaDir(t)
	withRouteRules(t, routeRuleJSON)
	short, long, _, longKey := newReroutePair(t, seq(260000))

	w := postChat(t, reroutedBody(32768))
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (%s)", w.Code, w.Body.String())
	}
	if short.chatCount() != 0 {
		t.Errorf("short-context backend chat count = %d, want 0", short.chatCount())
	}
	if long.chatCount() != 1 {
		t.Fatalf("long-context backend chat count = %d, want 1", long.chatCount())
	}
	if got := long.lastChatModel(); got != longModel {
		t.Errorf("forwarded model = %q, want %s", got, longModel)
	}
	// The cold save lands under the shared namespace, not the concrete model.
	metas := proxycache.GetKVMeta().ScanAllMeta(longKey)
	if len(metas) != 1 {
		t.Fatalf("saved metas on long backend = %d, want 1", len(metas))
	}
	if got := metas[0]["model_id"]; got != "inkling" {
		t.Errorf("saved model_id = %v, want the cache_group 'inkling'", got)
	}
}

func TestChatDoesNotRerouteWhenPromptFits(t *testing.T) {
	withTempMetaDir(t)
	withRouteRules(t, routeRuleJSON)
	short, long, _, _ := newReroutePair(t, seq(260000))

	// 260000 + 200 <= 262144: the reserve is honored, no reroute.
	w := postChat(t, reroutedBody(200))
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (%s)", w.Code, w.Body.String())
	}
	if short.chatCount() != 1 || long.chatCount() != 0 {
		t.Errorf("chat counts short/long = %d/%d, want 1/0", short.chatCount(), long.chatCount())
	}
	if got := short.lastChatModel(); got != shortModel {
		t.Errorf("forwarded model = %q, want %s", got, shortModel)
	}
}

func TestChatRerouteServesPromptLongerThanRequestedCtx(t *testing.T) {
	withTempMetaDir(t)
	withRouteRules(t, routeRuleJSON)
	short, long, _, _ := newReroutePair(t, seq(300000))

	// 300k tokens no longer fit the requested model at all: the reroute must
	// happen before the prompt-too-long rejection.
	w := postChat(t, reroutedBody(4096))
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (%s)", w.Code, w.Body.String())
	}
	if short.chatCount() != 0 || long.chatCount() != 1 {
		t.Errorf("chat counts short/long = %d/%d, want 0/1", short.chatCount(), long.chatCount())
	}
}

func TestChatRerouteFailureServesRequestedModel(t *testing.T) {
	withTempMetaDir(t)
	withRouteRules(t, `{"inkling-2-mini": {"target": "not-deployed"}}`)
	short, long, _, _ := newReroutePair(t, seq(260000))

	w := postChat(t, reroutedBody(32768))
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (%s)", w.Code, w.Body.String())
	}
	if short.chatCount() != 1 || long.chatCount() != 0 {
		t.Errorf("chat counts short/long = %d/%d, want 1/0", short.chatCount(), long.chatCount())
	}
}

func TestChatRerouteRestoresSharedPrefix(t *testing.T) {
	withTempMetaDir(t)
	withRouteRules(t, routeRuleJSON)
	tokens := seq(260000)
	_, long, _, longKey := newReroutePair(t, tokens)

	// The short-context model already saved this prefix under the group
	// namespace; the rerouted request must restore it instead of re-prefilling.
	blocks := proxycache.BlockHashesFromTokens(tokens, proxycache.WordsPerBlock)
	proxycache.GetKVMeta().WriteMeta(proxycache.MetaKey(shortModel, tokens), len(tokens), blocks,
		proxycache.WordsPerBlock, proxycache.CacheNamespace(shortModel), longKey, "", 4096)

	w := postChat(t, reroutedBody(32768))
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (%s)", w.Code, w.Body.String())
	}
	if long.chatCount() != 1 {
		t.Fatalf("long-context backend chat count = %d, want 1", long.chatCount())
	}
	if len(long.restores) != 1 {
		t.Errorf("long-context backend restore count = %d, want 1 (shared prefix not restored)", len(long.restores))
	}
}

func TestChatRerouteIgnoresCacheEntryTooLargeForTarget(t *testing.T) {
	withTempMetaDir(t)
	withRouteRules(t, routeRuleJSON)
	tokens := seq(260000)
	_, long, _, longKey := newReroutePair(t, tokens)

	// An entry saved with more tokens than the destination context can hold
	// must not be offered: llama.cpp would refuse the restore.
	blocks := proxycache.BlockHashesFromTokens(tokens, proxycache.WordsPerBlock)
	proxycache.GetKVMeta().WriteMeta(proxycache.MetaKey(shortModel, tokens), longCtx+1, blocks,
		proxycache.WordsPerBlock, proxycache.CacheNamespace(shortModel), longKey, "", 4096)

	w := postChat(t, reroutedBody(32768))
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (%s)", w.Code, w.Body.String())
	}
	if len(long.restores) != 0 {
		t.Errorf("long-context backend restore count = %d, want 0 (oversized entry offered)", len(long.restores))
	}
}

func TestChatRerouteInvalidatesStalePendingSlotKV(t *testing.T) {
	withTempMetaDir(t)
	withRouteRules(t, routeRuleJSON)
	tokens := seq(260000)
	_, long, _, longKey := newReroutePair(t, tokens)

	// llama-swap served the short-context model on this backend before the
	// reroute, so the slot's tracked KV (and prompt cache) belongs to the other
	// model. The matching prefix must not be mistaken for a warm slot.
	blocks := proxycache.BlockHashesFromTokens(tokens, proxycache.WordsPerBlock)
	proxycache.GetKVMeta().WriteMeta(proxycache.MetaKey(shortModel, tokens), len(tokens), blocks,
		proxycache.WordsPerBlock, proxycache.CacheNamespace(shortModel), longKey, "", 4096)
	beSm := proxycache.GetSlotManager().Get(longKey)
	beSm.EnsurePool(longModel, 1)
	beSm.NoteModel(shortModel)
	beSm.SetKVState(0, blocks)
	t.Cleanup(func() { beSm.NoteModel("") })

	w := postChat(t, reroutedBody(32768))
	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200 (%s)", w.Code, w.Body.String())
	}
	if long.chatCount() != 1 {
		t.Fatalf("long-context backend chat count = %d, want 1", long.chatCount())
	}
	if len(long.restores) != 1 {
		t.Errorf("long-context backend restore count = %d, want 1 (stale pending KV hid the disk cache)", len(long.restores))
	}
}
