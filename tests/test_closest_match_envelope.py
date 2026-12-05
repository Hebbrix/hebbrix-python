"""A response that matched nothing may carry the closest memories as context.

``POST /v1/search`` (server 1.4.53 and later): when no stored memory states
what the question asks but memories about the same person or thing exist, up
to 3 of them are returned, each ``low_confidence: true`` with
``low_confidence_reason: "closest_match_not_an_answer"``, beside
``no_match: true``, ``abstain_recommended: true``, ``answer_status:
"no_relevant_memory"`` and an empty ``evidence_ids``. They are context, never
an answer. SDK 2.12.0 rejected that page as malformed (HX-11).

The rule: an evidence row (``low_confidence`` not ``true``) must be bound to
``evidence_ids``; a candidate row (``low_confidence: true``) need not be.
``no_match: true`` may carry rows only when every row is a candidate and
``evidence_ids`` is empty.
"""

import copy
import random

import pytest
from hebbrix import should_answer, usable_memories
from hebbrix.answers import ANSWER_STATUSES
from hebbrix.resources import SearchResource, _canonical_search_envelope
from hebbrix.sync_client import SyncSearchResource

CLOSEST = "closest_match_not_an_answer"


def closest_row(memory_id="726b5a68-dfa0-4e7b-a54b-7b49feee4ddc", **fields):
    # A row as the local server returns it (synthetic data).
    return {
        "memory_id": memory_id,
        "id": memory_id,
        "content": "My workshop labels are mint green.",
        "score": 0.9985,
        "rank": 1,
        "low_confidence": True,
        "low_confidence_reason": CLOSEST,
        "evidence_role": "related",
        "revision_status": "current",
        "is_current": True,
        "stated_at": "2026-12-05T04:53:53.170608Z",
        **fields,
    }


def closest_match_response(rows=None, **fields):
    # The page from the HX-11 report: nothing answers, the closest is returned.
    rows = [closest_row()] if rows is None else rows
    return {
        "query": "What font do my workshop labels use?",
        "results": rows,
        "total": len(rows),
        "search_type": "hybrid",
        "answer_status": "no_relevant_memory",
        "answer_finality": "none",
        "no_match": True,
        "abstain_recommended": True,
        "confidence_reason": CLOSEST,
        "query_confidence": 0.0,
        "grounding": {
            "status": "closest_match",
            "reason": CLOSEST,
            "answerability": "unanswerable",
            "mode": "soft",
        },
        "indexing": {"status": "ready", "answer_risk": "none"},
        "evidence_ids": [],
        "evidence_claims": [],
        "safety_contract_version": "search-safety-v1",
        **fields,
    }


def evidence_row(memory_id, **fields):
    return closest_row(
        memory_id,
        content=f"memory {memory_id}",
        low_confidence=False,
        low_confidence_reason=None,
        evidence_role="answer",
        **fields,
    )


def answerable_response(rows, evidence_ids, **fields):
    return closest_match_response(
        rows,
        answer_status="answerable",
        answer_finality="final",
        no_match=False,
        abstain_recommended=False,
        confidence_reason="calibrated_match",
        query_confidence=0.99,
        grounding={"status": "supported", "answerability": "answerable"},
        evidence_ids=evidence_ids,
        **fields,
    )


def ids(rows):
    return [row["memory_id"] for row in rows]


class RecordingAsyncClient:
    def __init__(self, response):
        self.response = response

    async def post(self, path, **kwargs):
        return copy.deepcopy(self.response)


class RecordingSyncClient:
    def __init__(self, response):
        self.response = response

    def post(self, path, **kwargs):
        return copy.deepcopy(self.response)


# ------------------------------------------------------------ the HX-11 page


def assert_closest_match_kept(envelope, response):
    assert "sdk_safety_reason" not in envelope
    assert envelope["results"] == response["results"]  # labels intact
    assert envelope["total"] == 1
    assert envelope["no_match"] is True
    assert envelope["abstain_recommended"] is True
    assert envelope["evidence_ids"] == []
    assert envelope["query_confidence"] == 0.0
    assert envelope["confidence_reason"] == CLOSEST

    decision = should_answer(envelope)
    assert not decision
    assert decision.reason == "no_relevant_memory"
    assert decision.action == "say_unknown"
    assert decision.memories == []
    assert decision.context == response["results"]
    assert decision.context[0]["low_confidence"] is True
    assert decision.context[0]["low_confidence_reason"] == CLOSEST
    assert usable_memories(envelope) == []


def test_the_closest_match_page_is_kept_and_means_say_unknown():
    response = closest_match_response()
    envelope = _canonical_search_envelope(response)
    assert_closest_match_kept(envelope, response)
    assert response == closest_match_response()  # caller's dict not mutated


@pytest.mark.asyncio
async def test_search_with_proof_keeps_the_closest_match_rows():
    response = closest_match_response()
    envelope = await SearchResource(RecordingAsyncClient(response)).search_with_proof(
        "What font do my workshop labels use?"
    )
    assert_closest_match_kept(envelope, response)
    rows = await SearchResource(RecordingAsyncClient(response)).search(
        "What font do my workshop labels use?"
    )
    assert rows == response["results"]


def test_sync_search_with_proof_keeps_the_closest_match_rows():
    response = closest_match_response()
    resource = SyncSearchResource(RecordingSyncClient(response))
    envelope = resource.search_with_proof("What font do my workshop labels use?")
    assert_closest_match_kept(envelope, response)
    assert resource.search("What font do my workshop labels use?") == response["results"]


def test_a_closest_match_row_that_does_not_state_its_revision_is_still_context():
    row = closest_row()
    del row["revision_status"]
    response = closest_match_response([row])
    decision = should_answer(_canonical_search_envelope(response))
    assert decision.action == "say_unknown"
    assert decision.context == [row]
    assert decision.memories == []


def test_up_to_three_closest_matches_are_all_context():
    rows = [closest_row(f"near-{index}") for index in range(3)]
    envelope = _canonical_search_envelope(closest_match_response(rows))
    assert ids(envelope["results"]) == ["near-0", "near-1", "near-2"]
    assert envelope["total"] == 3
    decision = should_answer(envelope)
    assert decision.action == "say_unknown"
    assert ids(decision.context) == ["near-0", "near-1", "near-2"]
    assert decision.memories == []


def test_history_never_answers_from_a_closest_match():
    rows = [
        closest_row("old", revision_status="superseded", is_current=False),
        closest_row("near"),
    ]
    envelope = _canonical_search_envelope(closest_match_response(rows))
    for options in ({"history": True}, {"history": True, "require_ready": True}):
        decision = should_answer(envelope, **options)
        assert not decision
        assert decision.memories == []
        assert ids(decision.context) == ["old", "near"]


def test_reason_sources_beside_no_match_follow_the_same_rule():
    source = closest_row()
    response = closest_match_response(answer="It might be mint green.", citations=["x"])
    del response["results"]
    response["sources"] = [source]
    envelope = _canonical_search_envelope(response, rows_key="sources")
    assert "sdk_safety_reason" not in envelope
    assert envelope["sources"] == [source]
    assert envelope["answer"] is None and envelope["citations"] == []
    decision = should_answer(envelope)
    assert decision.action == "say_unknown"
    assert decision.context == [source]
    assert decision.memories == []


# ------------------------------------------------------- still fails closed


def assert_failed_closed(envelope, reason):
    assert envelope["sdk_safety_reason"] == reason
    assert envelope["results"] == []
    assert envelope["total"] == 0
    assert envelope["no_match"] is True
    assert envelope["evidence_ids"] == []
    decision = should_answer(envelope)
    assert not decision
    assert decision.reason == "malformed_response"
    assert decision.action == "abstain"
    assert decision.memories == [] and decision.context == []


def test_no_match_beside_an_unbound_evidence_row_fails_closed():
    rows = [evidence_row("fact")]
    envelope = _canonical_search_envelope(closest_match_response(rows))
    assert_failed_closed(envelope, "rows_not_bound_to_evidence_ids")


def test_no_match_beside_a_bound_evidence_row_fails_closed():
    rows = [evidence_row("fact")]
    response = closest_match_response(rows, evidence_ids=["fact"])
    assert_failed_closed(
        _canonical_search_envelope(response), "no_match_contains_evidence"
    )


def test_no_match_beside_one_evidence_row_among_candidates_fails_closed():
    rows = [closest_row("near"), evidence_row("fact")]
    for evidence_ids, reason in (
        ([], "rows_not_bound_to_evidence_ids"),
        (["fact"], "no_match_contains_evidence"),
    ):
        response = closest_match_response(rows, evidence_ids=evidence_ids)
        assert_failed_closed(_canonical_search_envelope(response), reason)


def test_no_match_with_candidates_listed_as_evidence_fails_closed():
    response = closest_match_response(evidence_ids=[closest_row()["memory_id"]])
    assert_failed_closed(
        _canonical_search_envelope(response), "no_match_contains_evidence"
    )


@pytest.mark.parametrize("flag", ["missing", None, "true", 1, "yes"])
def test_a_row_that_does_not_say_it_is_a_candidate_is_evidence(flag):
    row = closest_row()
    if flag == "missing":
        del row["low_confidence"]
    else:
        row["low_confidence"] = flag
    envelope = _canonical_search_envelope(closest_match_response([row]))
    assert_failed_closed(envelope, "rows_not_bound_to_evidence_ids")


def test_an_answerable_page_with_an_unbound_evidence_row_fails_closed():
    rows = [evidence_row("bound"), evidence_row("unbound")]
    envelope = _canonical_search_envelope(answerable_response(rows, ["bound"]))
    assert_failed_closed(envelope, "rows_not_bound_to_evidence_ids")


# --------------------------------------- candidates beside answerable rows


def test_an_unlisted_candidate_on_an_answerable_page_is_context():
    rows = [
        evidence_row("fact"),
        closest_row("candidate", low_confidence_reason="claim_grounding_unverified"),
    ]
    response = answerable_response(rows, ["fact"])
    envelope = _canonical_search_envelope(response)
    assert "sdk_safety_reason" not in envelope
    assert envelope["results"] == rows
    assert envelope["no_match"] is False
    decision = should_answer(envelope)
    assert decision
    assert decision.action == "answer"
    assert ids(decision.memories) == ["fact"]
    assert ids(decision.context) == ["candidate"]


def test_a_listed_candidate_on_an_answerable_page_is_still_context():
    rows = [evidence_row("fact"), closest_row("candidate")]
    envelope = _canonical_search_envelope(
        answerable_response(rows, ["fact", "candidate"])
    )
    decision = should_answer(envelope)
    assert ids(decision.memories) == ["fact"]
    assert ids(decision.context) == ["candidate"]


def test_an_answerable_page_of_unlisted_candidates_only_never_answers():
    rows = [closest_row("candidate")]
    envelope = _canonical_search_envelope(answerable_response(rows, []))
    assert envelope["results"] == rows
    decision = should_answer(envelope)
    assert not decision
    assert decision.reason == "no_usable_memories"
    assert decision.memories == []


def test_an_empty_no_match_page_is_unchanged():
    envelope = _canonical_search_envelope(
        closest_match_response([], confidence_reason="no_relevant_memory")
    )
    assert "sdk_safety_reason" not in envelope
    assert envelope["results"] == [] and envelope["total"] == 0
    decision = should_answer(envelope)
    assert decision.action == "say_unknown"
    assert decision.context == []


# ------------------------------------------------------- property: seeded

SEED = 20261205
ENVELOPES = 500
_ABSENT = object()
_PAST = ("superseded", "historical")
_OPTIONS = (
    {},
    {"history": True},
    {"require_ready": True},
    {"history": True, "require_ready": True},
)


def _put(target, key, value):
    if value is not _ABSENT:
        target[key] = value


def _random_row(rng, index):
    memory_id = f"m{index}"
    row = {"memory_id": memory_id, "id": memory_id, "content": f"memory {index}"}
    flag = rng.choice([True, True, False, False, _ABSENT, None, "true"])
    _put(row, "low_confidence", flag)
    if flag is True:
        row["low_confidence_reason"] = rng.choice(
            [CLOSEST, "claim_grounding_unverified", "historical_record", "superseded_version"]
        )
    revision = rng.choice(["current", "current", "superseded", "historical", "conflicting", _ABSENT])
    _put(row, "revision_status", revision)
    _put(row, "is_current", rng.choice([revision == "current", True, False, _ABSENT]))
    _put(row, "evidence_role", rng.choice(["answer", "related", "applicable_rule", _ABSENT]))
    return row


def _random_envelope(rng):
    """A response of any shape, biased toward the pages this rule is about."""

    rows = [_random_row(rng, index) for index in range(rng.randint(0, 4))]
    row_ids = ids(rows)
    shape = rng.choice(["closest", "closest", "answerable", "answerable", "superseded", "free", "free"])
    if shape == "closest":
        for row in rows:
            row["low_confidence"] = True
            row["low_confidence_reason"] = CLOSEST
        if rows and rng.random() < 0.3:  # one perturbation away from the page
            victim = rng.choice(rows)
            victim["low_confidence"] = rng.choice([False, None, "true", _ABSENT])
            if victim["low_confidence"] is _ABSENT:
                del victim["low_confidence"]
        evidence_ids = [] if rng.random() < 0.8 else rng.sample(row_ids, k=min(1, len(row_ids)))
        fields = {
            "answer_status": "no_relevant_memory",
            "no_match": True,
            "abstain_recommended": True,
            "confidence_reason": CLOSEST,
            "grounding": {"status": "closest_match", "answerability": "unanswerable"},
        }
    elif shape in ("answerable", "superseded"):
        # Well formed: every evidence row bound, candidates listed or not.
        evidence_ids = [
            row["memory_id"]
            for row in rows
            if row.get("low_confidence") is not True or rng.random() < 0.5
        ]
        if rng.random() < 0.1:
            evidence_ids.append("elsewhere")
        fields = {
            "answer_status": shape,
            "no_match": False,
            "abstain_recommended": shape == "superseded",
            "confidence_reason": "calibrated_match" if shape == "answerable" else None,
            "grounding": {"status": "supported", "answerability": "answerable"},
        }
    else:
        binding = rng.choice(["all", "evidence", "none", "some", "extra"])
        if binding == "all":
            evidence_ids = list(row_ids)
        elif binding == "evidence":
            evidence_ids = [row["memory_id"] for row in rows if row.get("low_confidence") is not True]
        elif binding == "none":
            evidence_ids = []
        elif binding == "some":
            evidence_ids = [value for value in row_ids if rng.random() < 0.5]
        else:
            evidence_ids = list(row_ids) + ["elsewhere"]
        fields = {
            "answer_status": rng.choice([*ANSWER_STATUSES, "future_status"]),
            "no_match": rng.choice([False, False, True, "true"]),
            "abstain_recommended": rng.choice([False, True]),
            "confidence_reason": rng.choice(
                [None, CLOSEST, "authorization_not_verifiable", "soft_claim_candidate", "calibrated_match"]
            ),
            "grounding": rng.choice(
                [
                    {"status": "supported", "answerability": "answerable"},
                    {"status": "soft_candidate", "answerability": "retrieval_only"},
                    {"status": "supported", "answerability": "context_only"},
                ]
            ),
        }
    envelope = {
        "results": rows,
        "total": len(rows),
        "query_confidence": rng.choice([0.0, 0.49, 0.99]),
        "evidence_ids": evidence_ids,
        "safety_contract_version": rng.choice(["search-safety-v1"] * 19 + ["future"]),
        **fields,
    }
    _put(envelope, "decision_abstained", rng.choice([False, False, True, _ABSENT, _ABSENT]))
    _put(
        envelope,
        "indexing",
        rng.choice(
            [
                {"status": "ready", "answer_risk": "none"},
                {"status": "ready", "answer_risk": "none"},
                {"status": "incomplete", "answer_risk": "may_change"},
                _ABSENT,
            ]
        ),
    )
    if rng.random() < 0.15:  # Reason's shape: cited sources, not search rows
        envelope["sources"] = envelope.pop("results")
        envelope.pop("total")
        envelope["answer"] = rng.choice([None, "An answer."])
    return envelope


def _check_decision(decision, response, options):
    if response.get("no_match") is True:
        assert decision.memories == [], "a row answered beside no_match"
    for row in decision.memories:
        if row.get("low_confidence") is True:
            assert options.get("history") and row.get("revision_status") in _PAST, (
                "a candidate row answered outside a history question"
            )


def test_property_candidates_never_answer_and_no_match_never_answers():
    rng = random.Random(SEED)
    seen = {"closest_kept": 0, "failed_closed": 0, "answered": 0, "history_candidate": 0}
    for _ in range(ENVELOPES):
        raw = _random_envelope(rng)
        rows_key = "sources" if "sources" in raw else "results"
        pristine = copy.deepcopy(raw)
        envelope = _canonical_search_envelope(raw, rows_key=rows_key)
        assert raw == pristine  # the caller's response is never mutated
        kept = envelope[rows_key]
        safety = envelope.get("sdk_safety_reason")

        # The validator's own contract.
        if safety and safety != "degraded_evidence_preserved":
            assert kept == [] and envelope["no_match"] is True
            assert envelope["evidence_ids"] == []
            seen["failed_closed"] += 1
        else:
            bound = set(envelope["evidence_ids"])
            for row in kept:
                if row.get("low_confidence") is not True:
                    assert row["memory_id"] in bound
            if envelope["no_match"] is True:
                assert all(row.get("low_confidence") is True for row in kept)
                assert envelope["evidence_ids"] == []
                seen["closest_kept"] += bool(kept)
        if raw.get("no_match") is True:
            assert envelope["no_match"] is True

        # The decision, on what the SDK returns and on the raw response alike.
        for options in _OPTIONS:
            decision = should_answer(envelope, **options)
            _check_decision(decision, envelope, options)
            _check_decision(decision, raw, options)
            assert all(row in kept for row in decision.memories)
            if decision.memories:
                seen["answered"] += 1
                if any(row.get("low_confidence") is True for row in decision.memories):
                    seen["history_candidate"] += 1
            _check_decision(should_answer(raw, **options), raw, options)

    # The run exercised every path the invariant is about.
    assert seen["closest_kept"] >= 40, seen
    assert seen["failed_closed"] >= 40, seen
    assert seen["answered"] >= 40, seen
    assert seen["history_candidate"] >= 5, seen
