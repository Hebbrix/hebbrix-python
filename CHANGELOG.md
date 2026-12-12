# Changelog

## 2.12.6 — 2026-12-12 (say why it worked, read replies as outcomes)

For accounts on the memory engine (server 1.4.69); other accounts answer 422 to `note`, 404 to `read_reply`. Nothing that existed changes.

- `record_outcome(..., note="...")`: why it worked or did not, in words ("the cache was stale; clearing it fixed it"). A policy with a `{"type": "text"}` context field reads these notes when it sorts that field's texts into kinds.
- `proofloop.read_reply(decision_id, text)`: what the person the decision acted for wrote back, read as the decision's outcome. Worked or failed when the reply says so plainly enough; counted at its confidence, at most 0.9 of a reported outcome; never over an outcome you reported. A reply that says neither records nothing. `reply_reading` in the response says what it was read as, how sure, the words it rests on and whether it counted. The same text (or `idempotency_key`) again is read once.
- Two configuration keys, passed in the dicts you already send: `learner={"mode": "auto", "read_replies": True}` reads the user's messages saved with `memories.process` as replies to their open decisions; a text context field takes `"kinds": [{"name": ..., "description": ...}, ...]` (2 to 12) naming the kinds of text you already know, and any field takes a `"description"`.

## 2.12.5 — 2026-12-11 (teach a policy your past decisions, read what it learned)

For accounts on the memory engine (server 1.4.67); others answer 404. Nothing that existed changes.

- `proofloop.add_past_decisions(policy_key, decisions)`: decisions your own system made, with how they came out, so that a policy starts from your history. Up to 1000 a call; `past_decisions(policy_key)` counts them and `delete_past_decisions(policy_key)` takes them out again.
- `proofloop.policy_lessons(policy_key)`: what a policy learned, in sentences. `learner={"mode": "auto", "save_lessons": True}` in its configuration also keeps them as memories that search finds.
- `proofloop.policy_text_kinds(policy_key)`: what a `{"type": "text"}` context field (a ticket's text, say) is read as.

## 2.12.4 — 2026-12-09 (one agent's outcomes, rules a decision must respect, what really ran)

For accounts on the memory engine (server 1.4.64); other accounts answer 422 to these arguments, 404 to the environment-change calls. Each is optional and sent only when given; without them requests are unchanged.

- `agent_id` on every Outcome Memory method that takes `user_id` (`decide`, `decide_with_advice`, `setup_policy`, `configure_policy`, `register_context_schema`, `define_metric`, `evaluate_policy`, `confirm_capture`, `register_verifier`, `create_episode`, `assess_experience`, and the reads `policy_advice`, `policy_insights`, `learning_report`, `policy_configuration`, `context_schema`, `list_metrics`): the agent whose decisions and outcomes these are, as a scope of its own. With it only that agent's are read and learned from; without it only those logged without one. `decide_batch` items take it too. `action_advice` does not: it weighs memories.
- `evidence_agent_id` on `experience_context` and `experiences.register`: the agent whose decisions are the evidence; `agent_id` there stays the agent whose memories are used. `ExperienceRequest` binds it with the rest of the scope: evidence of another agent than `expected_scope` names is refused.
- `respect_rules_and_corrections=True` on `decide`: an action that a rule or correction stored in exactly that scope forbids here is never chosen; `rules_check` in the response names what was left out and what could not be settled, and `chosen_action_key` is None when nothing is left or the check could not run.
- `executed_action_key` and `override_reason` on `record_outcome` and `record_execution`: the action that ran in place of the one the decision chose, to which the outcome is credited. `record_execution` then no longer needs `actual_action_key`.
- `report_environment_change(policy_key, reason=...)` and `environment_changes(policy_key)`: say that what works has changed (a migration, a new release), so decisions explore again at once, and list those reports with whether outcomes since bear them out.
- Fixed: `evaluate_policy()` without a `limit` asked for 5,000 decisions, which the API refuses (422; at most 2,000). It now asks for 500, the API's default.
- `include_conversations=True` on `search()` and `search_with_proof()`: also return related passages of earlier conversations, after the memories and flagged `low_confidence`.

## 2.12.3 — 2026-12-05 (partial answers, targeted known_memories)

- `should_answer`: a page that supports only some parts of a question ("Rowan's, Rowen's and Rowland's aliases" with `limit: 1`; a cap and a quote with the quote missing) is now told apart from a complete one. `AnswerDecision` gains `complete` (True, False, or None when the response does not measure its parts: a fast search, a one-part question, an older server) and `missing_parts` (each `{"asks", "status", "beyond_limit"}`: `status` `missing` or `not_set`; `beyond_limit` when the server found the part's support but `limit` cut it). Read from `answer_coverage` (server 1.4.61 sent it beside `coverage_status: "not_applicable"`), else from `coverage_status` / `facet_evidence`. 2.12.2 answered such a page with nothing saying it was partial.
- `should_answer(..., require_complete=True)` (also on `usable_memories` and `answer_context`): declines a partial page with reason `partial_answer` and action `raise_limit` (a missing part's support was cut by `limit`: search again with a `limit` of at least the number of parts) or `say_unknown`; the supported rows are in `decision.context`. Off by default: a partial page is answered from the parts it supports, as before, and `answer_context` now ends the memories section with the parts the model must say it does not know (or that the memories say were never set). `answer_status` keeps its seven values.
- `KnownMemories.request(memory_ids)`: names only the held memories you pass (typically those whose text your model already has), so the search returns every other row in full. A held row your model never read that comes back as evidence in `known_unchanged` is rendered from your copy by `answer_context(..., known=held)`.
- `MemoryRow.flag_reason` (server 1.4.62): why a returned row is flagged, in one stable word to branch on (`unverified`, `related`, `other_entity`, `not_current`, `other_occasion`, `hypothetical`, `ruled_out`, `conflicting`, `pending`); null when the row is evidence. `low_confidence_reason` keeps the finer code.
- Learning API: `record_outcome(..., expected_outcome_revision=n)` (0: no outcome yet) makes a report 409 `outcome_revision_conflict` unless the decision is still at revision `n`; a report that changes an outcome already recorded comes back with `revised: true` and the previous value. The execution call takes `idempotency_key`: a retry with the same key returns the first execution (`replayed: true`), the same key with a different execution is 409. Both are sent only when given; without them the request body is the previous release's.

## 2.12.2 — 2026-12-05 (searches that say what you already hold)

- `known_memories` on `search()`, `search_with_proof()` and the sync client's equivalents (server 1.4.61): the memories you already hold, each with the ETag you hold (at most 500, each id once; a list the server would refuse raises before sending). Sent only when given, `[]` included (it asks for each row's `etag`); omitted, the request body is byte-for-byte the previous release's. The page is decided as without it; rows you hold at the version shown come back in `known_unchanged` (`memory_id`, `rank`, `score`, `evidence_role`, `low_confidence`, `low_confidence_reason`) instead of `results`, returned rows carry `etag` and `known_status` (`new`, `changed`, `same`), and `known_outdated` lists held memories no longer current (`status` `changed` / `ended` / `superseded` / `deleted`, `replaced_by`, `current_memory_id`). Accounts on the previous engine accept the field and return every row, without these keys. Types: `KnownMemory`, `KnownUnchanged`, `KnownOutdated`, and `etag` / `known_status` on `MemoryRow`.
- Fix: a page whose every row you hold (`results` empty, `no_match: false`) was turned into a no-match (`no_evidence_rows`) by the envelope check, and `should_answer` returned `malformed_response`; a page with some rows held could answer only from the rest. `results` + `known_unchanged` is now the page, and every envelope rule applies to the whole page: held evidence rows must be bound to `evidence_ids`, held evidence beside `no_match` fails closed, and a page with nothing on either list still fails closed as before (`no_evidence_rows`) whatever `evidence_ids` names: an id is counted as held only when it is in `known_unchanged`. New fail-closed reasons for malformed held lists: `invalid_known_unchanged`, `duplicate_known_unchanged` (an id held twice or both held and returned), `invalid_known_outdated`. On a no-match page, held closest matches stay context (`total` counts them).
- `should_answer`: `AnswerDecision` gains `held_memories` (the held rows to answer from, empty unless `answer`) and `held_context` (the other held rows). A page answered only from held rows answers with `memories` empty. A returned row with `known_status` `same` (a history row you hold) is never current evidence; with `history=True` it reads as history, as before. `answer_context` renders held rows in page order from your copies (`known=held`, a `KnownMemories` or a mapping of id to row), or by id without text; a held row's support basis is left out, since the page does not send it.
- `KnownMemories`: the set you hold, with your copy of each. `update(response)` holds each current row returned at its `etag`, keeps the confirmed ones, drops each memory in `known_outdated` and each held memory returned as history, and returns the dropped ids mapped to `current_memory_id`; `request()` renders at most 500 entries, the most recently returned or confirmed.
- A response without `known_unchanged` / `known_outdated` (or with them null) is checked and decided exactly as before.

## 2.12.1 — 2026-12-05 (closest matches beside no_match)

- Fix: `search_with_proof()` no longer discards a response that matched nothing but returns the closest memories about the same subject (server 1.4.53 and later: `no_match: true`, `answer_status: "no_relevant_memory"`, `confidence_reason: "closest_match_not_an_answer"`, each row `low_confidence: true` with `low_confidence_reason: "closest_match_not_an_answer"`). 2.12.0 rejected it (`rows_not_bound_to_evidence_ids`), dropped the rows, and `should_answer` returned `malformed_response` / `abstain`. The rows are now kept with their labels, and `should_answer` returns reason `no_relevant_memory`, action `say_unknown`, those rows in `decision.context` and never in `memories`. `reason()` applies the same rule to its `sources`.
- The envelope rule, precisely: a row with `low_confidence: true` is a candidate and may be absent from `evidence_ids`; every other row (including one that does not state `low_confidence`) is evidence and must still be bound to `evidence_ids`. `no_match: true` may carry rows only when every row is a candidate and `evidence_ids` is empty; `no_match: true` beside an evidence row, or a non-empty `evidence_ids`, still fails closed as before. Because `search()` returns `search_with_proof()`'s rows, it now returns those closest matches too (it returned none before), each flagged `low_confidence: true`: filter on `low_confidence` to keep only answers, as the API documents. Nothing else in the validator or in `should_answer` changed.

## 2.12.0 — 2026-11-18 (values and value conflicts)

- Types: search rows (`MemoryRow`) gain `values` (server 1.4.45) and `value_conflicts` (server 1.4.46), and now also type `applies_to` and `entity_match`. `values` lists the codes a memory gives as values: a field's value (`customs_form='EXP-7'`) or a code a rule requires ("need customs form EXP-7"); a value never scopes a memory away from the task. `value_conflicts` lists `{"value", "query_value"}` objects (new type `ValueConflict`), set when the query or task names a different value of the same kind than one the memory requires. Both are optional: rows from older servers omit them, and unknown keys are kept as before.
- Behaviour change: `answer_context` renders `applies_to` as what the memory is about (`about: Acme, order 5531`) instead of `names …`, so a rule's required code no longer reads as a name; it renders `values` as `requires or gives: EXP-7` (a code listed in both appears once, as a value), and states each value conflict on its own line before the memory's text: `Conflicts with the task: task says EXP-9, memory requires EXP-7.` A row without `values` or `value_conflicts` renders exactly as in 2.11.0 apart from `about:` replacing `names`.

## 2.11.0 — 2026-11-13 (service failures, answer finality)

- `answer_status` `"unavailable"` (server 1.4.30): a service the evidence depends on failed for this request and nothing answers. `should_answer` declines it with action `retry`; never tell the user the fact is absent. Earlier versions declined it as `malformed_response`.
- Types: search and Reason responses gain `answer_finality` (`final`, `provisional`, `none`): whether an answerable response covers the whole scope (index ready) or only the evidence indexed so far. An agent acting on an answer, or any action with side effects, waits for `final`.

## 2.10.0 — 2026-11-12 (applicable rules, consistent abstention flags)

- An `unverified` search response whose rows include `evidence_role: "applicable_rule"` (server 1.4.27) returns reason `applicable_rule` and action `use_as_context`, those rules first in `decision.context`: policy that speaks to the asked case but that the API has not verified decides it. Let your model apply it, or call `reason`. A rule is never an authorization; `authorization_not_verifiable` still comes first.
- `history=True` no longer overrides an explicit abstention flag on an `answerable` response: a response marked `answerable` that also sets `no_match`, `abstain_recommended` or `decision_abstained` contradicts itself and is declined in every mode, with that flag as the reason. History mode still answers a `superseded` response from its earlier versions (its flags concern the present), never one with `no_match`.

## 2.9.0 — 2026-11-11 (high-stakes readiness, history and suggestions)

- `should_answer(response, require_ready=True)` (also on `usable_memories` and `answer_context`): for high-stakes flows, holds the answer with action `retry` and reason `index_not_ready` until `indexing.status` is `ready` and `indexing.answer_risk` is `none`. A response that does not report its indexing is not ready.
- Behaviour change: `history=True` now applies only when the server answered or marked the response `superseded`; it no longer overrides `unverified`, `no_relevant_memory` or `indexing`.
- A Reason result for a suggestion or plan (`grounding.answerability: "context_only"`) returns action `use_as_context` with its memories in `context`; `answer_context` lists them as context that is neither an established fact nor permission to act.
- `answer_context` says when recent writes could not be reflected in the profile (`projection.status: "failed"`, server 1.4.25).

## 2.8.0 — 2026-11-11 (answer decisions and answer context)

- New `hebbrix.should_answer(response)`: decides in code whether a `search_with_proof()` or `reason()` response may be answered from, returning an `AnswerDecision` with `action` (`answer`, `say_unknown`, `abstain`, `verify_authorization`, `ask_user`, `retry` or `say_no_longer_current`), `reason`, the usable `memories` and the `context` rows never to answer from. `history=True` counts superseded and historical versions for questions about the past.
- New `hebbrix.answer_context(response, decision)`: renders the end user's standing profile (facts with category, confidence and date, topics to avoid, scope, and whether it is still being projected or unavailable) beside the rows the decision allows, each with its date, memory type, subject and support.
- New `hebbrix.usable_memories(response)` and the response types `AnswerStatus`, `RevisionStatus`, `MemoryRow`, `MemoryStatus` and `ScopeIndexing`.
- `MemoryClient.search_with_proof()` accepts `include_profile` and `include_superseded`, as the synchronous client and `search()` already did.
- Docs: `memories.create()` stores verbatim unless `infer=True`, while `POST /v1/memories` extracts by default; examples pass `infer` and `wait_for_index` explicitly.

## 2.7.0 — 2026-10-19 (compact responses, entity scope, chat answers)

- Behaviour change: `search()` and `search_with_proof()` now request `view="compact"` by default (rows keep content, identity, score, rank, timestamps, `low_confidence` and entity scope; the safety envelope and proof context are unchanged; ranking diagnostics need `debug=True`). Pass `view="full"` for the previous per-row metadata. `search()` returns rows only and no longer requests the unused ProofLoop token unless `include_proof_context=True`.
- `reason()` now requests `view="compact"` by default: the answer, abstention fields (`decision_abstained`, `abstain_reason`), cited sources and safety envelope are kept and the internal decision diagnostics are omitted. Pass `view="full"` or `debug=True` for the full response.
- Add `prefer_entity_match` (both search methods) and `include_profile` (`search_with_proof`), sent only when enabled; type `query_entities`, `profile` and `view` on the search envelope.
- `MemoryChat.send()` and `send_with_context()` accept optional `answer_style` (`"natural"`, the server default, or `"quote"`) and `no_information_reply`; they are sent only when set.
- Requires the server release of 2026-10-19 for the `/search/reason` compact view; the other options are accepted by current servers.

## 2.6.3 — 2026-10-14 (candidate memory_ids)

- Candidates may carry optional `memory_ids` (at most 50 ids of 1-255 characters) naming the exact memories that action applies; when the candidate becomes the decision's action, its outcome is credited to those memories.
- The advisor input snapshot (`decide_with_advice`) admits and validates `memory_ids` before any evidence read, callback or write; `proofloop.decide` documents the candidate shape.
- Requires the server release that credits outcomes only to memories bound to the action taken; a `proof_context` attests what was retrieved and no longer earns per-memory outcome credit by itself.

## 2.6.2 — 2026-10-06 (compact advice, batches and confirmation)

- Correct canonical documentation metadata and simplify the stable three-call guide.
- Add optional compact search/advice, bounded independently committed decision/outcome batches, and explicit caller-confirmation transports.
- Add bounded chat-learning wait options while preserving the original job receipt.
- Keep historical confidence scope aliases, ACT-as-advice and protected outcome boundaries intact.
- Requires a matching server release; no benchmark superiority, latency SLA or automatic execution is implied.

## 2.6.1 — 2026-10-04 (advisory horizon helpers)

- Carry optional remaining_decisions and max_pilot_decisions through evidence reads and the once-only advisor callback.
- Keep actual caller distribution validation, owner scope and observe-mode logging unchanged.
- New backend v3 controls remain explicit experimental opt-ins; these helpers do not execute actions or establish performance, calibration or superiority.

## 2.6.0 — 2026-10-04 (stable SDK)

- Bound runtime HTTPX to `>=0.25.0,<1`, excluding incompatible 1.x prereleases.
- Add sync/async atomic setup options for explicit policy configuration and built-in success-minus-cost metrics.
- Keep advisor input/probability validation, scope and protected evidence transports unchanged.
- Backend v3 learning methods remain explicit experimental opt-ins. Stable packaging does not establish performance, calibrated confidence or execution permission.

## 2.6.0rc5 — 2026-10-03 (prerelease)

- Snapshot advisor context/candidates and reject scope overrides or mutable identities.
- Validate the complete finite logging distribution against original candidates before writing.
- Invoke the callback once; preserve caller probabilities without normalization or retries.
- Caller probabilities are not authenticated randomization; no execution authority or measured learning-performance gain is claimed.

## 2.6.0rc4 — 2026-10-02 (prerelease)

- Correct both HTTP User-Agent version strings and add a source-version parity
  check. The previously published rc3 remains unchanged; helper behavior is
  otherwise identical.

## 2.6.0rc3 — 2026-10-02 (prerelease)

- Add scoped one-call policy setup and descriptive learning-report helpers.
- Add bounded advisor callbacks that log the caller's actual chosen action and
  supplied behavior distribution; advice never executes or authorizes an action.
- These helpers require the October 2 outcome-followup backend release or a
  compatible successor. Check `/v1/release` before using the new endpoints.
- Learning performance and reliable model compliance with feedback are not
  established. This release makes no superiority or benchmark claim.

## 2.6.0rc2 — 2026-10-01 (prerelease)

- Add sync/async context enrollment, revision-checked policy configuration,
  scoped evidence cards and exact action-advice helpers.
- Preserve collection/end-user scope and JSON context. ACT remains advisory;
  callers must independently authorize external actions.
- Policy configuration/advice requires backend `e5f6g7h8i868` or a compatible
  successor. Existing protected workflow transports are unchanged.

## 2.6.0rc1 — 2026-09-09 (prerelease)

- Add sync/async native experience programs, reflection jobs, reviewed lesson
  revisions and one-use execution-permission transports.
- Bind complete model requests and tool invocations, retain uncertain delivery,
  and prevent automatic retries of potentially completed side effects.
- Add the optional bounded OpenAI reflection adapter and `hebbrix-reflect` CLI.
- Require separately scoped worker/reviewer/executor credentials and the matching
  `b5c6d7e8f959` backend. That backend is not yet deployed to public production;
  stable 2.5.0 remains the production recommendation. No autonomous actions are
  enabled by installing this package.

## 2.5.0 — 2026-09-07

- Add matching synchronous and asynchronous Evidence Loop methods: owner-managed verifiers, durable episodes, actual-execution claims, protected outcome delivery and evidence assessments.
- Preserve scope, replay, incomplete-outcome and permission receipts without converting recommendations into execution authority or falling back to caller-reported outcomes.
- Reject malformed, ambiguous or unknown evidence contracts before exposing unsupported synthesis; retain valid degraded evidence with its abstention signal.
- Protected ledger methods require the connected Evidence Loop backend. Separate verifier credentials and an independent execution/outcome check remain required; these methods do not execute actions.

## 2.4.1 — 2026-08-27

- Make every async and sync readiness deadline preserve the original durable
  receipt and raise top-level `IndexingTimeoutError`, including single writes,
  batches, inference jobs, and direct updates.
- Normalize memory/job/status/request/outbox/idempotency recovery metadata and
  preserve transport-only `Location`, request, retry, event, and replay headers.

## 2.4.0 — 2026-08-27

- Reconcile every exported advanced method with the canonical public OpenAPI,
  including temporal, working-memory, consolidation, memory-tool, and RL routes.
- Add a route-manifest release gate and clean-wheel installation verification.
- Treat durable-but-indexing batch results as `202`, poll them through the SDK,
  and raise `IndexingTimeoutError` with the durable receipt on client deadline.
- Preserve structured entitlement metadata in `EntitlementError`.
- Keep advanced resources async-only and document the sync-client boundary.
- Withdraw the experimental World Model from the public SDK until a trained,
  versioned production model artifact and serving contract exist.
- Publish compatibility through `GET /v1/release`; replace the broken public
  repository link with valid artifact and support links.

## 2.3.2 — 2026-08-27

- Align procedure create/list/get/update/execute/delete with the canonical
  `/v1/procedures` REST and OpenAPI contract, including idempotent `204`
  deletion.
- Add explicit synchronous/asynchronous batch readiness receipts to the async
  and synchronous clients.
- Add batch wait helpers that poll every accepted memory, propagate terminal
  failures, respect deadlines, and support asynchronous cancellation.

## 2.3.1 — 2026-08-26

- Make `wait_for_index=True` poll the authoritative memory or job readiness
  endpoint instead of returning a non-searchable receipt.
- Add `memories.wait_until_searchable(...)` to the async and synchronous
  clients, with explicit timeout and terminal-failure handling.
- Preserve valid evidence-bound search rows during a degraded or abstaining
  server response while retaining the safety metadata; malformed and explicit
  no-match envelopes still fail closed.
- Keep the synchronous and asynchronous memory create, scope, idempotency, and
  search-safety behavior aligned.
- Add `temporal.delete_fact(fact_id)` for tenant-scoped, idempotent cleanup of
  facts created through the temporal API.

The supported server/SDK release pair is published by the server OpenAPI
document in `info.x-hebbrix-sdk-compatibility`. Patch releases preserve the
public API within the same major version.

## 2.3.0

- Added the GA scoped memory, corrections, search proof, and ProofLoop surface.
