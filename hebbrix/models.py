"""Public response contracts for evidence-bearing Hebbrix operations."""

from typing import Any, Dict, List, TypedDict, Literal, Optional


class ActionAdviceReceipt(TypedDict, total=False):
    """Canonical advice envelope. ACT is never execution authorization."""

    gate: Literal["ASK", "REVIEW", "ACT", "BLOCK"]
    recommendation: str
    recommended_action: str
    action_confidence: Optional[float]
    blocked_by: Optional[str]
    blocked_hint: Optional[str]
    autonomy_evidence: Dict[str, Any]
    action_evidence: List[Dict[str, Any]]
    authorization_granted: bool
    execution_permission_required: bool


class GroundingReceipt(TypedDict, total=False):
    """Authoritative claim-grounding decision returned by the API."""

    status: str
    reason: str
    contract_version: str
    requested_predicate: str
    requested_attribute: str
    subject_anchors: List[str]


class EvidenceClaim(TypedDict, total=False):
    """Claims attributed to one exact memory evidence identifier."""

    memory_id: str
    claims: Dict[str, Any]


AnswerStatus = Literal[
    "answerable",
    "conflicting",
    "superseded",
    "unverified",
    "indexing",
    "no_relevant_memory",
]
# Whether an answerable response covers its whole scope: final (every
# memory accepted for the scope was indexed), provisional (answerable from what
# is indexed now; a pending memory may change it) or none (nothing to act on).
AnswerFinality = Literal["final", "provisional", "none"]
RevisionStatus = Literal["current", "superseded", "conflicting", "historical"]


class ValueConflict(TypedDict, total=False):
    """A value a memory requires where the query or task names a different
    value of the same kind (server 1.4.46): the rule requires customs form
    ``EXP-7`` and the task says ``EXP-9``."""

    # The value the memory requires.
    value: str
    # The value of the same kind the query or task names instead.
    query_value: str


class MemoryRow(TypedDict, total=False):
    """One search row or Reason source, with its standing among the versions of
    what it states. Decide what to do with a response in code:
    ``hebbrix.should_answer``."""

    memory_id: str
    id: str
    content: str
    score: float
    rank: int
    metadata: Dict[str, Any]
    created_at: str
    updated_at: str
    # True when the row is not evidence for the question: a retrieval candidate.
    low_confidence: bool
    # Why a low_confidence row is flagged, as what to do with it (server 1.4.62): unverified, related,
    # other_entity, not_current, other_occasion, hypothetical, ruled_out, conflicting or pending; None for
    # evidence. A rule flagged unverified with evidence_role applicable_rule is still the rule to follow.
    flag_reason: Optional[str]
    is_current: bool
    revision_status: RevisionStatus
    superseded_by: Optional[str]
    supersedes: Optional[List[str]]
    conflicts_with: Optional[List[str]]
    valid_until: Optional[str]
    stated_at: Optional[str]
    replaced_values: Optional[List[str]]
    currency_basis: Optional[Literal["revision", "later_memory"]]
    # What the memory is about: the names and record identifiers it names
    # (customers, people, orders, tickets, campaigns).
    applies_to: List[str]
    # match, partial, mismatch, unscoped, or not_applicable when the query
    # names no entity.
    entity_match: Optional[str]
    # Codes the memory gives as values (server 1.4.45): a field's value
    # (customs_form='EXP-7') or a code a rule requires ("need customs form
    # EXP-7"). A value never scopes a memory away from the task.
    values: List[str]
    # Each value the memory requires where the query or task names a different
    # value of the same kind (server 1.4.46).
    value_conflicts: List[ValueConflict]
    # Searches that send ``known_memories`` (server 1.4.61): the version this
    # row shows (its ETag; None for a document passage, which has none) and
    # whether you held it: ``new`` (not held), ``changed`` (held at another
    # version: replace your copy) or ``same`` (held at this version, returned
    # because it is history, never current evidence).
    etag: Optional[str]
    known_status: Literal["new", "changed", "same"]


class KnownMemory(TypedDict):
    """A memory you hold and the version you hold (its ETag), for
    ``known_memories``."""

    memory_id: str
    etag: str


class KnownUnchanged(TypedDict, total=False):
    """A row of the page you hold at the version shown, taken off ``results``:
    your copy is its content. Still evidence when the page says so."""

    memory_id: str
    rank: int
    score: float
    evidence_role: Optional[str]
    low_confidence: bool
    low_confidence_reason: Optional[str]


class KnownOutdated(TypedDict, total=False):
    """A memory you hold, not on this page, whose version you hold is no longer
    current."""

    memory_id: str
    # changed (edited, still current), ended, superseded, or deleted (no
    # memory of the scope searched has the id now).
    status: Literal["changed", "ended", "superseded", "deleted"]
    # The memory that replaced it, as stored.
    replaced_by: Optional[str]
    # The current memory its line of versions ends in; None when none.
    current_memory_id: Optional[str]


class ScopeIndexing(TypedDict, total=False):
    """Availability of accepted memories in the exact scope searched."""

    status: Literal["ready", "incomplete", "failed", "unknown"]
    pending_memories: int
    failed_memories: int
    capped: bool


class MemoryStatus(TypedDict, total=False):
    """Revision fields of ``GET /v1/memories/{id}`` (also on list and write
    responses, from the stored link alone)."""

    id: str
    searchable: bool
    searchability_reason: str
    conflict_status: str
    superseded_by_id: Optional[str]
    revision_status: RevisionStatus
    is_current: bool
    superseded_by: Optional[str]
    supersedes: Optional[List[str]]
    valid_until: Optional[str]
    stated_at: Optional[str]
    currency_basis: Optional[Literal["revision", "later_memory"]]
    replaced_values: Optional[List[str]]
    revision_link_status: Optional[Literal["pending", "completed", "failed"]]


class SearchSafetyEnvelope(TypedDict, total=False):
    """Fail-closed response shared by search and reasoning helpers."""

    query: str
    results: List[MemoryRow]
    sources: List[MemoryRow]
    total: int
    no_match: bool
    abstain_recommended: bool
    # What this response lets a caller do, in one value.
    answer_status: AnswerStatus
    # final, provisional or none: act on a final answer only when a decision
    # must cover the whole scope (agents, side effects).
    answer_finality: AnswerFinality
    indexing: Optional[ScopeIndexing]
    confidence_reason: Optional[str]
    # /v1/search/reason: decision_abstained is true exactly when answer is null.
    answer: Optional[str]
    decision_abstained: bool
    abstain_reason: Optional[str]
    cited_context: Optional[str]
    reasoning_status: Literal["completed", "partial", "timed_out"]
    timings: Dict[str, Any]
    query_confidence: float
    grounding: GroundingReceipt
    evidence_ids: List[str]
    evidence_claims: List[EvidenceClaim]
    safety_contract_version: str
    degraded: bool
    sdk_safety_reason: str
    proof_context: Dict[str, Any]
    # Entities the query names; each row carries applies_to/entity_match,
    # and values/value_conflicts on servers that send them.
    query_entities: List[str]
    # Standing profile facts and preferences (search include_profile=True).
    profile: Dict[str, Any]
    # "compact" (SDK default) or absent for the full projection.
    view: str
    # Searches that send ``known_memories``: the rows of the page you hold at
    # the version shown (results + known_unchanged is the page), and the held
    # memories not on the page that are no longer current.
    known_unchanged: List[KnownUnchanged]
    known_outdated: List[KnownOutdated]
