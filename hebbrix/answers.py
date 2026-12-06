"""Decide in code what a search or Reason response lets you do.

A model that is told "abstain_recommended: true" can still answer. Call
``should_answer`` before invoking the model and give it only
``decision.memories``: when the decision is not to answer, the model is never
called, so it cannot ignore the flag.

    response = await client.search_with_proof(
        question, user_id=user_id, include_profile=True
    )
    decision = should_answer(response)
    if not decision:
        return reply_for(decision.action)  # your own fixed reply per action
    return await my_llm(question, context=answer_context(response, decision))

``answer_context`` renders the end user's standing profile beside those rows,
so a preference that did not rank for this message still reaches the model.

A search that sent ``known_memories`` returns the rows you already hold in
``known_unchanged``, by id. They are evidence as they would be in ``results``:
``decision.held_memories`` lists the ones to answer from (your copies are their
content), and ``answer_context(..., known=held)`` renders them from your copies.

A question that asks for several things ("Rowan's, Rowen's and Rowland's
aliases") can be answered in part. ``decision.complete`` says whether the page
supports every part (None when the server did not measure it), and
``decision.missing_parts`` lists the others; ``answer_context`` tells your
model which parts to say it does not know. ``should_answer(...,
require_complete=True)`` declines a partial page instead.

``search()`` returns only the rows, without the fields this needs; use
``search_with_proof()`` or ``reason()``. The decision is derived from the
response alone: nothing here calls the API, and it fails closed on a response it
does not understand.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

ANSWER_STATUSES = (
    "answerable",
    "conflicting",
    "superseded",
    "unverified",
    "indexing",
    "no_relevant_memory",
    "unavailable",
)
REVISION_STATUSES = ("current", "superseded", "conflicting", "historical")

# What to do instead of answering, for each ``answer_status``.
ACTIONS = {
    "answerable": "answer",
    "conflicting": "ask_user",
    "superseded": "say_no_longer_current",
    "unverified": "abstain",
    "indexing": "retry",
    "no_relevant_memory": "say_unknown",
    # A service the evidence depends on failed for this request: retry, and
    # never tell the user the fact is absent.
    "unavailable": "retry",
}
# A permission question answered by a rule that restricts the act to a group no
# memory ties the asker to (``confidence_reason`` "authorization_not_verifiable"):
# the rule is in ``context``; check the asker's role in your own system.
AUTHORIZATION_NOT_VERIFIABLE = "authorization_not_verifiable"
VERIFY_AUTHORIZATION = "verify_authorization"
# A Reason request for a suggestion or plan ("Can you suggest accessories for my
# camera?") has no stored answer: its sources are the memories that should shape
# what your model composes (``grounding.answerability`` "context_only"). They are
# context, never a verified fact or a permission.
CONTEXT_ONLY = "context_only"
USE_AS_CONTEXT = "use_as_context"
# ``require_ready``: the scope's index is not complete, or the server says the
# answer may still change (``indexing.answer_risk``).
INDEX_NOT_READY = "index_not_ready"
# ``require_complete``: the page supports only some parts of the question.
PARTIAL_ANSWER = "partial_answer"
# ``require_complete``: a missing part's support was found but the search's
# ``limit`` cut it from the page; search again with a ``limit`` of at least the
# number of parts.
RAISE_LIMIT = "raise_limit"
# Set by the SDK on a response whose rows it kept although it is degraded: not a
# malformed envelope, so it is not a reason to fail closed on its own.
_PRESERVED = "degraded_evidence_preserved"
_PAST = frozenset({"superseded", "historical"})


@dataclass(frozen=True)
class AnswerDecision:
    """What a response lets you do; true only when you may answer from it."""

    answer: bool
    reason: str
    action: str
    # Safe to pass to a model as evidence; empty unless ``answer`` is true.
    memories: List[Dict[str, Any]] = field(default_factory=list)
    # The other rows returned, each with its revision_status and low_confidence:
    # to show or to ask about ("which of these holds?"), never to answer from.
    context: List[Dict[str, Any]] = field(default_factory=list)
    # Reason only: context for a decision it could not verify, with citations.
    cited_context: Optional[str] = None
    # Searches that sent ``known_memories``: the rows of ``known_unchanged`` safe
    # to answer from, in page order (id, rank, score, evidence_role): your copy
    # of each is its content. Empty unless ``answer`` is true.
    held_memories: List[Dict[str, Any]] = field(default_factory=list)
    # The other rows of ``known_unchanged``: context, never to answer from.
    held_context: List[Dict[str, Any]] = field(default_factory=list)
    # Whether the page supports every part of the question: True, False (a
    # partial answer: ``missing_parts`` says which), or None when the response
    # does not measure it (a fast search, a one-part question, an older server).
    complete: Optional[bool] = None
    # The parts the page does not support, in the question's order, each
    # ``{"asks", "status", "beyond_limit"}``: ``status`` ``missing`` (no memory
    # on the page gives it) or ``not_set`` (the memories say it was never set);
    # ``beyond_limit`` when its support was found but ``limit`` cut it.
    missing_parts: List[Dict[str, Any]] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.answer


def _rows(response: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], bool]:
    """The response's rows, and whether they are search rows (which always say
    ``low_confidence``) rather than Reason's cited sources."""

    results = response.get("results")
    if isinstance(results, list):
        return [row for row in results if isinstance(row, dict)], True
    sources = response.get("sources")
    if isinstance(sources, list):
        return [row for row in sources if isinstance(row, dict)], False
    return [], False


def _held(response: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The rows of a search page the caller holds (``known_unchanged``)."""

    held = response.get("known_unchanged")
    if not isinstance(held, list):
        return []
    return [entry for entry in held if isinstance(entry, dict)]


# A returned row's ``known_status`` that does not rule it out as current
# evidence; ``same`` is a history row the caller holds, never current.
_RETURNED = (None, "new", "changed")


def _is_evidence(row: Mapping[str, Any], *, search_row: bool) -> bool:
    """A current row established as evidence. A row that does not say so is not."""

    if row.get("revision_status") != "current" or row.get("is_current") is False:
        return False
    if row.get("known_status") not in _RETURNED:
        return False
    confidence = row.get("low_confidence")
    return confidence is False if search_row else confidence is not True


def _is_held_evidence(entry: Mapping[str, Any]) -> bool:
    """A held row established as evidence. The server takes a row off the page
    only when it is current, so an entry need not say so, but one that says
    otherwise, or does not say ``low_confidence: false``, is not evidence."""

    if entry.get("revision_status", "current") != "current":
        return False
    return entry.get("is_current") is not False and entry.get("low_confidence") is False


def _is_history(row: Mapping[str, Any], *, search_row: bool) -> bool:
    """A row a question about the past may read: an earlier version, labelled as
    one (the server flags those low_confidence for the present), or evidence."""

    return row.get("revision_status") in _PAST or _is_evidence(
        row, search_row=search_row
    )


def _ready(response: Mapping[str, Any]) -> bool:
    """Whether the response says its scope is fully indexed with nothing that
    could change the answer. A response that does not say is not ready."""

    indexing = response.get("indexing")
    if not isinstance(indexing, Mapping):
        return False
    return indexing.get("status") == "ready" and indexing.get("answer_risk") in (
        None,
        "none",
    )


def _coverage(response: Mapping[str, Any]) -> Tuple[Optional[bool], List[Dict[str, Any]]]:
    """Whether the page supports every part of the question, and the parts it
    does not. Read from ``answer_coverage`` (the server's reading of the
    question's parts) when it was checked, else from ``coverage_status`` and
    ``facet_evidence``; (None, []) when the response measures neither."""

    reading = response.get("answer_coverage")
    if isinstance(reading, Mapping) and reading.get("checked") is True:
        parts = reading.get("parts")
        parts = [p for p in parts if isinstance(p, Mapping)] if isinstance(parts, list) else []
        missing = [
            {
                "asks": p.get("asks") if isinstance(p.get("asks"), str) else "",
                "status": "not_set" if p.get("status") == "not_set" else "missing",
                "beyond_limit": p.get("beyond_limit") is True,
            }
            for p in parts
            if p.get("status") != "supported"
        ]
        complete = reading.get("complete")
        if missing:
            return False, missing
        if parts:
            return complete is not False, []
        return (complete if isinstance(complete, bool) else None), []
    status = response.get("coverage_status")
    if status not in ("complete", "incomplete"):
        return None, []
    facets = response.get("facet_evidence")
    facets = [f for f in facets if isinstance(f, Mapping)] if isinstance(facets, list) else []
    missing = [
        {
            "asks": f.get("query") if isinstance(f.get("query"), str) else "",
            "status": "missing",
            "beyond_limit": f.get("candidate_satisfied") is True,
        }
        for f in facets
        if f.get("required", True) not in (False, 0) and f.get("satisfied") is not True
    ]
    return status == "complete" and not missing, missing


_ABSTENTION_FLAGS = ("no_match", "abstain_recommended", "decision_abstained")
# A row's evidence_role for a current rule that speaks to the asked case but is
# not verified to decide it (see ``should_answer``).
APPLICABLE_RULE = "applicable_rule"


def should_answer(
    response: Optional[Mapping[str, Any]],
    *,
    history: bool = False,
    require_ready: bool = False,
    require_complete: bool = False,
) -> AnswerDecision:
    """Whether you may answer from ``response`` (a ``search_with_proof`` or
    ``reason`` result), the rows to answer from, and what to do when you may not.

    Every server signal is enforced: ``answer_status``, ``no_match``,
    ``abstain_recommended``, ``decision_abstained``, ``confidence_reason`` and
    each row's ``low_confidence`` and ``revision_status``.

    ``require_ready=True`` is for high-stakes flows (money, health, actions):
    the answer is also held, with action ``retry``, until ``indexing.status`` is
    ``ready`` and ``indexing.answer_risk`` is ``none``. Without it an answer
    from a scope still indexing is allowed when the server allows it
    (``answer_risk`` ``may_change``), and a count, total or list is always held
    while indexing (``answer_status`` ``indexing``).

    ``history=True`` is for a question about the past that your application
    recognises ("Where did I live before?"). It overrides one thing: a
    superseded or historical row then counts as evidence, so a response the
    server answered or marked ``superseded`` can be answered from its earlier
    versions (a superseded response's ``abstain_recommended`` or
    ``decision_abstained`` concerns the present, so it does not bar this). It
    never overrides ``unverified``, ``no_relevant_memory``, ``indexing``,
    ``conflicting``, ``authorization_not_verifiable`` or ``no_match``.

    A response marked ``answerable`` that also sets ``no_match``,
    ``abstain_recommended`` or ``decision_abstained`` contradicts itself; the
    server never sends one, and this helper declines it, with that flag as
    the reason, in every mode. Keep each
    row's ``revision_status`` and ``stated_at`` in what you pass to the model, so
    it can tell the versions apart.

    A Reason result for a suggestion or plan (``context_only``) returns action
    ``use_as_context``: give ``decision.context`` to your model to shape what it
    suggests, never as an established fact or a permission to act.

    A response that matched nothing (``no_match``) may carry the closest
    memories about the same subject, each ``low_confidence: true``
    (``confidence_reason`` ``closest_match_not_an_answer``). It returns reason
    ``no_relevant_memory`` and action ``say_unknown``, those rows in
    ``decision.context``: what is closest, never an answer.

    An ``unverified`` search response whose rows include an
    ``evidence_role: applicable_rule`` row returns reason ``applicable_rule``
    and action ``use_as_context``, with those rules first in
    ``decision.context``: policy that speaks to the asked case but that the
    API has not verified decides it. Let your model apply it (and say so), or
    ask ``reason``, which applies stored rules to the case and cites them.

    A question that asks for several things may be answered in part: the page
    is ``answerable`` from the parts it supports. ``decision.complete`` is
    False then, and ``decision.missing_parts`` names the others (read from the
    response's ``answer_coverage``, or ``coverage_status`` and
    ``facet_evidence``); ``answer_context`` tells your model to say it does not
    know them. By default such a page is answered (the supported parts are
    answers). ``require_complete=True`` declines it instead, with reason
    ``partial_answer`` and action ``raise_limit`` when a missing part's support
    was found but the search's ``limit`` cut it (search again with a ``limit``
    of at least the number of parts), else ``say_unknown``; the supported rows
    are then in ``decision.context``. A response that does not measure its
    parts (``complete`` None: a fast search, a one-part question, an older
    server) is not declined for it.
    """

    if not isinstance(response, Mapping) or "answer_status" not in response:
        return AnswerDecision(False, "unsupported_response", "abstain")
    status = response.get("answer_status")
    safety = response.get("sdk_safety_reason")
    if status not in ANSWER_STATUSES or (safety and safety != _PRESERVED):
        return AnswerDecision(False, "malformed_response", "abstain")
    rows, search_rows = _rows(response)
    held = _held(response) if search_rows else []
    held_usable = [entry for entry in held if _is_held_evidence(entry)]
    held_others = [entry for entry in held if entry not in held_usable]
    cited = response.get("cited_context")
    cited = cited if isinstance(cited, str) and cited else None
    complete, missing = _coverage(response)

    def declined(reason: str, action: str) -> AnswerDecision:
        return AnswerDecision(
            False, reason, action, [], rows, cited, [], held, complete, missing
        )

    def allowed(reason: str, usable: List[Dict[str, Any]]) -> AnswerDecision:
        if require_complete and complete is False:
            cut = any(part["beyond_limit"] for part in missing)
            return declined(PARTIAL_ANSWER, RAISE_LIMIT if cut else "say_unknown")
        others = [row for row in rows if row not in usable]
        return AnswerDecision(
            True,
            reason,
            "answer",
            usable,
            others,
            cited,
            held_usable,
            held_others,
            complete,
            missing,
        )

    if status == "conflicting":
        return declined(status, ACTIONS[status])
    if response.get("confidence_reason") == AUTHORIZATION_NOT_VERIFIABLE:
        return declined(AUTHORIZATION_NOT_VERIFIABLE, VERIFY_AUTHORIZATION)
    grounding = response.get("grounding")
    if (
        isinstance(grounding, Mapping)
        and grounding.get("answerability") == CONTEXT_ONLY
    ):
        return declined(CONTEXT_ONLY, USE_AS_CONTEXT)
    if require_ready and not _ready(response):
        return declined(INDEX_NOT_READY, "retry")
    flags = [flag for flag in _ABSTENTION_FLAGS if response.get(flag) is True]
    if status == "answerable" and flags:
        # The server never marks a response answerable while it recommends
        # abstaining. An envelope that does contradicts itself, and a
        # contradiction is not an answer, in history mode or not.
        return declined(flags[0], "abstain")
    if history and status in ("answerable", "superseded") and "no_match" not in flags:
        # A superseded response recommends abstaining for the present: every
        # relevant record states a value that no longer holds. That is what a
        # question about the past reads, so those flags do not bar it here.
        usable = [row for row in rows if _is_history(row, search_row=search_rows)]
        if usable or held_usable:
            return allowed("history", usable)
    if status == "unverified":
        rules = [row for row in rows if row.get("evidence_role") == APPLICABLE_RULE]
        held_rules = [e for e in held if e.get("evidence_role") == APPLICABLE_RULE]
        if rules or held_rules:
            # A rule that speaks to the asked case, not verified to decide
            # it: policy for your model to apply, never an established answer
            # or a permission (authorization questions were declined above).
            others = [row for row in rows if row not in rules]
            held_rest = [e for e in held if e not in held_rules]
            return AnswerDecision(
                False,
                APPLICABLE_RULE,
                USE_AS_CONTEXT,
                [],
                [*rules, *others],
                cited,
                [],
                [*held_rules, *held_rest],
                complete,
                missing,
            )
    if status != "answerable":
        return declined(status, ACTIONS[status])
    usable = [row for row in rows if _is_evidence(row, search_row=search_rows)]
    if not usable and not held_usable:
        return declined("no_usable_memories", "abstain")
    return allowed(status, usable)


def usable_memories(
    response: Optional[Mapping[str, Any]],
    *,
    history: bool = False,
    require_ready: bool = False,
    require_complete: bool = False,
) -> List[Dict[str, Any]]:
    """The rows of ``response`` safe to pass to a model as evidence; empty when
    ``should_answer`` says not to answer."""

    return should_answer(
        response,
        history=history,
        require_ready=require_ready,
        require_complete=require_complete,
    ).memories


def _day(value: Any) -> Optional[str]:
    """The calendar date of an ISO timestamp (the API's dates are ISO 8601)."""

    return str(value)[:10] if isinstance(value, str) and value else None


def _count(value: Any) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def _profile_lines(profile: Any) -> List[str]:
    if not isinstance(profile, Mapping):
        return []
    if profile.get("status") != "ok":
        # Unreadable is not empty: a preference may exist that was not returned.
        return ["Standing profile of this user: unavailable for this request."]
    facts = [
        fact
        for fact in profile.get("facts") or []
        if isinstance(fact, Mapping) and fact.get("value") not in (None, "")
    ]
    avoid = [t for t in profile.get("avoid_topics") or [] if isinstance(t, str) and t]
    projection = profile.get("projection")
    projection = projection if isinstance(projection, Mapping) else {}
    pending = projection.get("status") == "pending"
    failed = projection.get("status") == "failed"
    if not facts and not avoid and not pending and not failed:
        return []
    scope = profile.get("scope")
    scope = (
        scope
        if isinstance(scope, Mapping)
        else {"end_user_id": profile.get("end_user_id")}
    )
    details = [f"{key} {value}" for key, value in scope.items() if value]
    if _day(profile.get("as_of")):
        details.append(f"as of {_day(profile.get('as_of'))}")
    if projection.get("status"):
        details.append(f"projection {projection['status']}")
    header = "Standing profile of this user (applies to every reply"
    lines = [header + ("; " + "; ".join(details) if details else "") + "):"]
    for fact in facts:
        name = " / ".join(str(fact[k]) for k in ("category", "key") if fact.get(k))
        meta = []
        if isinstance(fact.get("confidence"), (int, float)):
            meta.append(f"confidence {float(fact['confidence']):.2f}")
        if _day(fact.get("updated_at")):
            meta.append(f"updated {_day(fact.get('updated_at'))}")
        text = f"{name}: {fact['value']}" if name else str(fact["value"])
        lines.append(f"- {text}" + (f" ({', '.join(meta)})" if meta else ""))
    if avoid:
        lines.append("- avoid topics: " + ", ".join(avoid))
    if pending:
        count = projection.get("pending_writes")
        writes = (
            f"{'at least ' if projection.get('capped') else ''}{count} recent writes"
            if isinstance(count, int) and count > 0
            else "recent writes"
        )
        lines.append(
            f"- still being updated: {writes} not yet reflected; a fact here may be "
            "missing or about to change."
        )
    elif failed:
        count = projection.get("failed_writes")
        writes = (
            f"{count} recent writes"
            if isinstance(count, int) and count > 0
            else "recent writes"
        )
        lines.append(
            f"- incomplete: {writes} could not be reflected; a fact from them may be "
            "missing."
        )
    return lines


def _strings(value: Any) -> List[str]:
    """The non-empty strings of a list field; [] when an older API omits it."""

    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _code(value: Any) -> Optional[str]:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return None


def _conflict_lines(row: Mapping[str, Any]) -> List[str]:
    """One plain line per ``value_conflicts`` entry: the task names a different
    value of the same kind than one the memory requires. A side the server did
    not send is not a reason to drop the warning."""

    conflicts = row.get("value_conflicts")
    lines: List[str] = []
    for conflict in conflicts if isinstance(conflicts, list) else []:
        if not isinstance(conflict, Mapping):
            continue
        required = _code(conflict.get("value"))
        asked = _code(conflict.get("query_value"))
        if not required and not asked:
            continue
        line = (
            f"Conflicts with the task: task says {asked or 'a different value'}, "
            f"memory requires {required or 'a different value'}."
        )
        if line not in lines:
            lines.append(line)
    return lines


def _memory_lines(index: int, row: Mapping[str, Any]) -> List[str]:
    """A numbered memory: its details, any conflict with the task, its text."""

    details = _memory_details(row)
    return [
        f"[{index}]" + (f" ({'; '.join(details)})" if details else ""),
        *_conflict_lines(row),
        str(row.get("content") or ""),
    ]


def _memory_details(row: Mapping[str, Any]) -> List[str]:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    details = []
    memory_type = metadata.get("memory_type") or row.get("memory_type")
    if memory_type:
        details.append(str(memory_type))
    if _day(row.get("stated_at")):
        details.append(f"stated {_day(row.get('stated_at'))}")
    elif _day(row.get("created_at")):
        details.append(f"saved {_day(row.get('created_at'))}")
    if _day(row.get("valid_until")):
        details.append(f"valid until {_day(row.get('valid_until'))}")
    if row.get("subject"):
        details.append(f"about {row['subject']}")
    values = _strings(row.get("values"))
    # A code the memory gives as a value says what it requires or gives, not
    # what it is about: shown once, as a value.
    given = {value.casefold() for value in values}
    about = [n for n in _strings(row.get("applies_to")) if n.casefold() not in given]
    if about:
        details.append("about: " + ", ".join(about))
    if values:
        details.append("requires or gives: " + ", ".join(values))
    if row.get("revision_status"):
        details.append(str(row["revision_status"]))
    grounding = row.get("grounding")
    if not isinstance(grounding, Mapping):
        grounding = metadata.get("grounding")
    if isinstance(grounding, Mapping):
        support = grounding.get("support_basis") or grounding.get("status")
        if support:
            details.append(f"support {support}")
    outcomes = metadata.get("outcome_evidence")
    if isinstance(outcomes, Mapping) and (
        outcomes.get("successes") or outcomes.get("failures")
    ):
        details.append(
            f"outcomes {_count(outcomes.get('successes'))} worked, "
            f"{_count(outcomes.get('failures'))} failed"
        )
    return details


# Row fields that describe how one search judged a row, not the memory: never
# carried from a copy kept from another search.
_PAGE_FIELDS = ("grounding", "low_confidence", "low_confidence_reason", "evidence_role")


def _held_copy(entry: Mapping[str, Any], known: Any) -> Optional[Dict[str, Any]]:
    """Your copy of a held row, with this page's judgement of it (rank, score,
    evidence role) instead of the one it was returned with."""

    getter = getattr(known, "get", None)
    copy = getter(entry.get("memory_id")) if callable(getter) else None
    if not isinstance(copy, Mapping):
        return None
    row = {key: value for key, value in copy.items() if key not in _PAGE_FIELDS}
    metadata = row.get("metadata")
    if isinstance(metadata, Mapping):
        row["metadata"] = {k: v for k, v in metadata.items() if k != "grounding"}
    row.update(entry)
    return row


def _page_order(
    memories: List[Dict[str, Any]], held: List[Dict[str, Any]]
) -> List[Tuple[Dict[str, Any], bool]]:
    """Returned and held rows in page order (by ``rank`` when every row has
    one; returned rows first otherwise). Without held rows, the returned rows
    in the order returned."""

    items = [(row, False) for row in memories] + [(row, True) for row in held]
    ranks = [row.get("rank") for row, _ in items]
    if held and all(isinstance(r, int) and not isinstance(r, bool) for r in ranks):
        return [item for _, item in sorted(zip(ranks, items), key=lambda pair: pair[0])]
    return items


def _missing_lines(parts: List[Dict[str, Any]]) -> List[str]:
    """The parts of the question the memories do not answer, for the model to
    say it does not know rather than answer from a memory about something else."""

    if not parts:
        return []
    lines = [
        "Parts of the question these memories do not answer (say you do not "
        "know them; do not fill them in from the memories above):"
    ]
    for part in parts:
        asks = part.get("asks") or "(a part of the question)"
        if part.get("status") == "not_set":
            lines.append(f"- {asks}: the memories say it was never set")
        else:
            lines.append(f"- {asks}")
    return lines


def answer_context(
    response: Optional[Mapping[str, Any]],
    decision: Optional[AnswerDecision] = None,
    *,
    history: bool = False,
    require_ready: bool = False,
    require_complete: bool = False,
    known: Any = None,
) -> str:
    """The text to give your own model with the user's message: the end user's
    standing profile and the memories ``should_answer`` lets you answer from.

    Pass a ``search_with_proof(..., include_profile=True)`` or ``reason()``
    response, and the decision you already made on it (computed here when
    omitted). The profile section lists each standing fact with its category,
    confidence and date, the topics to avoid, the profile's scope, and whether
    it is still being projected from recent writes; an unavailable profile is
    said to be unavailable, never left out as if empty. The memories section
    lists only ``decision.memories``, numbered for citation, each with its
    memory type, date, whose fact it is, what it is about (``applies_to``:
    "about: Acme, order 5531"), the values it requires or gives (``values``:
    "requires or gives: EXP-7"), its revision status and its support. Each
    ``value_conflicts`` entry is stated on its own line before the memory's
    text ("Conflicts with the task: task says EXP-9, memory requires EXP-7.").
    When the decision is not to answer, only the profile is returned:
    standing preferences still shape a reply such as
    "I don't know that yet". For a Reason suggestion or plan (``context_only``)
    the memories that should shape it are listed as context, marked as neither
    established facts nor permission to act. Returns "" when there is nothing to
    add.

    For a search that sent ``known_memories``, the rows you hold that the
    decision answers from (``decision.held_memories``) are listed in page order
    with the others: rendered from your copies when ``known`` is given (a
    ``hebbrix.KnownMemories``, or any mapping of memory id to row), otherwise
    by id as a memory you already hold, without its text. A held row's support
    is not shown: the page does not send it, and your copy's is from the
    search that returned it.

    A partial answer (``decision.complete`` False) ends the memories section
    with the parts of the question they do not answer, for your model to say
    it does not know (or that the memories say it was never set) rather than
    fill in from what is listed.
    """

    if decision is None:
        decision = should_answer(
            response,
            history=history,
            require_ready=require_ready,
            require_complete=require_complete,
        )
    sections = []
    profile = _profile_lines(
        response.get("profile") if isinstance(response, Mapping) else None
    )
    if profile:
        sections.append("\n".join(profile))
    if decision.answer and (decision.memories or decision.held_memories):
        heading = (
            "Memories to answer from (earlier versions are labelled):"
            if decision.reason == "history"
            else "Memories to answer from (current, supported for this message):"
        )
        lines = [heading]
        for index, (row, is_held) in enumerate(
            _page_order(decision.memories, decision.held_memories), start=1
        ):
            copy = _held_copy(row, known) if is_held else row
            if copy is None:
                lines.append(
                    f"[{index}] (memory {row.get('memory_id')}: you already hold "
                    "it; its text is in your copy)"
                )
            else:
                lines.extend(_memory_lines(index, copy))
        lines.extend(_missing_lines(decision.missing_parts))
        sections.append("\n".join(lines))
    elif decision.reason == CONTEXT_ONLY and decision.context:
        lines = [
            "Memories that should shape the suggestion (context: not established "
            "facts, and never permission to act):"
        ]
        for index, row in enumerate(decision.context, start=1):
            lines.extend(_memory_lines(index, row))
        sections.append("\n".join(lines))
    return "\n\n".join(sections)
