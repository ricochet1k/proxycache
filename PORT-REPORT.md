# Porting the Python routing features to the Go implementation — report

Branch: `port-routing-from-python` in `proxycache-go` (based on `origin/main`,
`bab573d`). Reference read-only from `proxycache` @ `python-routing`.

## What was ported

1. **Size-based rerouting** (`ROUTE_RULES`, `ROUTE_RESERVE_TOKENS`).
2. **Shared KV cache namespace** (`cache_group`), including the
   destination-context guard for oversized entries.
3. **`alias_of` in `/v1/models`** and **stale pending-slot KV invalidation**
   when the model behind a backend changes.

`/v1/responses` was **not** ported (unused on this box, out of scope).

## Commits

| Commit | Subject |
|--------|---------|
| `aa870b6` | feat(routing): size-based rerouting and shared KV cache namespaces |
| `3ae8990` | feat(models): expose alias_of for synthetic prefix aliases |
| `58ac713` | fix(slotmanager): invalidate pending slot KV when the backend's model changes |
| (this commit) | chore: add Linux launcher with this box's configuration and the port report |

Each commit compiles, is `gofmt`/`go vet` clean, and passes `go test ./...`.

## Files changed

| File | Change |
|------|--------|
| `routing.go` (new) | `RouteRule`, `ParseRouteRules`, `PickTarget`, `ResolveCacheNamespace`/`CacheNamespace`, `maxTokensFromRequest`; `RouteRules`/`RouteReserveTokens` env vars |
| `matcher.go` | reroute block after prompt sizing (re-render/re-tokenize on the target, fallback on failure), prompt-too-long check moved after it; `sizingBackend`/`sizeOnTarget`/`approximatePromptTokens` helpers; `FindBestCandidates` now gets the namespace + destination ctx; `NoteModel` call in the pending-slot scan; migration rescan passes the destination ctx |
| `hashing.go` | `MetaKey` keys on the cache namespace |
| `kvmeta.go` | `FindBestRestoreCandidate`/`FindBestCandidates` resolve the namespace internally and take `maxTokens` (skip oversized entries); `WriteMeta` parameter is the resolved namespace, documented |
| `slotmanager.go` | `SaveAfter`/`SweepConversationEntries` use the namespace; `NoteModel` + `kvStateModel` invalidation |
| `processor.go` | skipped-save flush coverage check passes the destination ctx |
| `backendmanager.go` | `DiscoveredModel.AliasOf`, computed as lowest `n_ctx` then name; copied in `SnapshotModels` |
| `app.go` | `/v1/models` emits `alias_of` for aliases only |
| `tests/routing_test.go` (new) | routing parse/decision, namespace, oversized-entry and pipeline reroute tests |
| `tests/slotmanager_test.go` | `NoteModel` invalidation test |
| `tests/backendmanager_test.go`, `tests/app_test.go` | `alias_of` discovery + endpoint tests |
| `tests/kvmeta_test.go` | call sites updated for the new `maxTokens` argument |
| `run-proxycache.sh` (new) | Linux launcher with this box's environment |
| `.gitignore` | ignores the Linux binaries |
| `AGENTS.md` | architecture row for `routing.go` + four gotcha bullets |

## New / changed environment variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `ROUTE_RULES` | `""` | JSON `{model: "target"}` or `{model: {"target": …, "reserve_tokens": N, "cache_group": "…"}}`. Malformed JSON disables rerouting (log line); one bad entry is ignored. |
| `ROUTE_RESERVE_TOKENS` | `8192` | Default reserve held back from the context; per-rule `reserve_tokens` overrides it. |

No other env var changed. `META_DIR`, `BACKEND_MODE`, `SLOT_TIMEOUT`,
`REQUEST_TIMEOUT`, `MODEL_ID`, `PORT`, `BACKENDS` are used as before.

## Tests

`go build ./...`, `go vet ./...` clean. `go test -count=1 ./...`:
**169 passed, 10 skipped** (the skips are the pre-existing P2P tests that need
the standalone `cache-agent` binary; they skip without it, as before).

New coverage (all passing):

- rule parsing: string form, object form (`reserve_tokens`, numeric string,
  trimming), group-only, `target: null`, and eight malformed shapes
  (invalid JSON, array, non-object entry, empty/blank/non-string target,
  non-int/negative/bool reserve, blank group, neither field) plus
  "one bad entry keeps the rest";
- trigger arithmetic, reserve cap, unset/zero/string `max_tokens`, per-rule
  reserve override (0), degenerate inputs;
- alias/canonical matching (canonical precedence, alias fallback) and
  no-self-reroute (direct and via alias);
- namespace resolution, key/namespace sharing across siblings, meta-entry
  sharing under a group, and a non-grouped model *not* matching;
- oversized-entry guard for both `FindBestRestoreCandidate` and
  `FindBestCandidates` (bound inclusive, `0` disables);
- pipeline: reroute on reserve overflow, no reroute when it fits, reroute of a
  prompt longer than the requested context (previously a 400), fallback when
  the target is not deployed, restore of a shared prefix, oversized entry not
  offered, stale pending-slot KV invalidated so the disk restore still happens;
- `alias_of` in discovery (lowest ctx) and in `/v1/models`.

One full-suite run during development reported a single `--- FAIL` that was not
reproduced in seven subsequent full runs; the test name was not captured. All
affected areas have since run green repeatedly, but it is recorded here rather
than silently dropped. Separately, the suite is not re-runnable in one process:
`go test -count=2 ./...` fails `TestNoImmediateMigrationForPendingOnlyHit`
because the dispatcher's global round-robin index survives between repeats.
That failure reproduces unchanged at the base commit `bab573d`, so it is
pre-existing test isolation, not this change; `-count=1` is the supported run.

## Behaviour that differs from the Python service

- **Prompt-too-long is decided after the reroute attempt.** Go previously
  rejected `prompt_tokens >= n_ctx` in the matcher; that check now runs after
  the reroute, against the (possibly replaced) model set. Python has no such
  early rejection at all (llama.cpp returns the 400). Net effect: a prompt that
  only fits the target is rerouted instead of rejected.
- **`reserve_tokens` must be numeric.** Python's `int()` also accepts booleans
  (`True` → 1); Go rejects a boolean reserve and drops the entry with a log
  line. A numeric string (`"512"`) and float truncation behave like Python.
- **Cache-less reroute targets are sized approximately.** Python always has a
  `/tokenize` endpoint; Go's cache-less backends (e.g. ninfer,
  `cache_max_size_gb: 0`) do not, so a reroute onto one is sized from the
  raw-message block estimate — the same approximation the initial scan uses.
  Python has no equivalent path.
- **`NoteModel` also runs for cache-less backends.** Python calls it only for
  cache-enabled backends; Go tracks per-slot KV for cache-less backends too
  (approximate blocks), so the same staleness applies there.
- **Conversation supersede is namespace-aware.** Go-only feature: the
  one-entry-per-(conversation, model) sweep now compares the cache namespace,
  so a grouped pair keeps the invariant per group. Python has no conversation
  supersede.
- **`FindRestoreCandidate` (explicit key) has no `maxTokens` guard**, matching
  Python, which only added the guard to the best-candidate lookup.
- Internal only: `WriteMeta` takes an already-resolved namespace (the P2P
  transfer path copies the source entry's `model_id` verbatim); every other
  entry point resolves the name itself.

## Known limitations (found in independent review, not fixed)

- **The oversized-entry guard is applied at scan time, per scanned model.** A
  cross-model fallback — an `any` request whose best disk key was found for one
  model's namespace and whose selected candidate is a different, smaller-context
  model — can still offer that key, as can any scan where the model's `n_ctx`
  is unknown (`0` disables the guard). llama.cpp rejects such a restore and the
  worker falls back to recompute, so the cost is a wasted restore (and, across
  backends, a wasted P2P transfer), not an error. Closing it fully needs the
  bound checked at the point of use, against the serving model's per-backend
  context.
- **`n_tokens` counts prompt tokens, not saved cells.** The slot is saved after
  the response, so its state also contains generated tokens; an entry whose
  prompt fits the destination but whose prompt+generation does not can still be
  offered and rejected. This is the Python meta semantics (the field is also
  used for recompute detection), so it was not changed.
- **`NoteModel` is called when a model is scanned, not when the backend actually
  swaps.** A request for model B scanned on a backend still running A clears
  A's tracked KV and any pending skipped save, even if B is routed elsewhere or
  queues. Cost only (lost pending hits / a recompute), never wrong output.
- **A scan and a late-finishing worker can still interleave.** `NoteModel` now
  also runs at worker dispatch for the model that worker serves, which removes
  the case the review found (a worker storing blocks after a scan for another
  model had relabelled the backend), but model identity is still a per-backend
  field rather than attached to each slot's tracked state, so a narrow window
  remains. The consequence is a skipped restore (full prefill), not a wrong
  answer.

## Operational notes

- **Binary**: `proxycache-linux` (ELF x86-64, built from this branch with
  `go build -o proxycache-linux ./cmd/proxycache`). Not committed — ignored by
  `.gitignore` alongside `cache-agent-linux`.
- **Launcher**: `./run-proxycache.sh` sets `PORT=8181`, `BACKENDS` →
  `http://127.0.0.1:8081` with
  `cache_dir=/home/matt/code/my-ai-server/llama-cache`, `BACKEND_MODE=llama-swap`,
  `MODEL_ID=deepseek-v4-flash`, `SLOT_TIMEOUT=300`, `REQUEST_TIMEOUT=6000`,
  `META_DIR=/home/matt/code/proxycache/kv_meta` and the `ROUTE_RULES` above.
  Every value is overridable from the environment. It mirrors
  `my-ai-server/proxycache.sh` (the Python service): same port, same backend, same
  META_DIR, so it is a drop-in swap behind the existing client config.
- **Why `META_DIR` points at the Python repo's directory**: that is where the
  running Python service wrote its cache metadata, including the existing
  `model_id: "inkling"` group entries. Pointing elsewhere starts from an empty
  cache index (the cache files themselves remain on disk but are unreachable).
- **Existing per-model entries** (`model_id: "inkling-2-mini"`) are not
  reachable by a grouped model, because keys and meta ids now use the group.
  They become reachable again only if the group is removed; otherwise they stay
  on disk, unreachable, and are only reclaimed by the normal ring eviction
  (budget/age) or orphan pruning — nothing deletes them up front. The Python
  service behaves identically with the same `ROUTE_RULES`.
- No live requests were made to `127.0.0.1:8081/8181`, no services or units were
  touched, and no GPU was used; verification is `go test` only.

## Follow-up: llama-swap mode parity (found by live testing)

Running the port against the real llama-swap exposed three gaps that the
upstream Go tree never hit (it was written for direct llama-server / ninfer
backends). Without them the Go service cannot replace the Python one here:

1. `DiscoverModels` in llama-swap mode ignored the listing: it tried the router
   `/models` endpoint (loaded-only) and then returned only the *first*
   `/v1/models` entry with `meta.n_ctx` (llama-swap nests it under
   `meta.llamaswap.n_ctx`). `llama-swap` now returns **all** configured models,
   loaded or not, with the served context. (`fix(llamaclient)`)
2. `/apply-template`, `/tokenize` and `/slots` were requested at the backend
   root; llama-swap serves them only under `/upstream/{model}/...` (root → 404).
   Added `upstreamPath()` and pinned every call to the model.
3. Slot polling fanned out to every discovered model. In llama-swap that GET
   force-loads the model and evicts the active one (the Python service had the
   same bug and fixed it). Discovery now records `status.value` per
   model+backend, unscoped refreshes poll **warm models only**, and the request
   path calls `RefreshSlotCountsFor([]string{model})`.

Live verification (Go binary, real llama-swap, temp cache/meta):
- `/v1/models`: 18 entries, correct `n_ctx`, `alias_of` on synthetic aliases.
- 16,924-token prompt on the 262k model → 393 t/s prefill, cache saved under
  namespace `inkling`.
- Forced reroute → `Rerouted 'inkling-2-mini' -> 'inkling-2-mini-524k'`,
  `Invalidating pending slot KV state … model changed`, disk restore ok,
  follow-up `prompt_n=30`, correct answer. No cross-model prefill.
