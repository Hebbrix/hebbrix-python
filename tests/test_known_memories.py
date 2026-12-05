"""Searches that say which memories the caller already holds (server 1.4.61, HX-18).

``POST /v1/search`` takes ``known_memories: [{"memory_id", "etag"}]``. The page
is decided exactly as without it; then the rows held at the version shown leave
``results`` for ``known_unchanged`` (id, rank, score, evidence_role,
low_confidence, low_confidence_reason), returned rows carry ``etag`` and
``known_status`` (new, changed, same), and held memories no longer current are
listed in ``known_outdated``. ``answer_status``, ``no_match``, ``evidence_ids``
and ``total`` still count the held rows.

SDK 2.12.1 read a page whose every row is held (``results`` empty, ``no_match``
false) as ``no_evidence_rows`` and turned it into a no-match. The rule now:
``results`` + ``known_unchanged`` is the page, and every envelope rule applies
to the whole page. A response without the field is handled exactly as 2.12.1
handled it (seeded differential against 2.12.1's recorded outputs below).
"""

import copy
import hashlib
import json
import random
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from hebbrix import (
    KnownMemories,
    MemoryClient,
    SyncMemoryClient,
    answer_context,
    should_answer,
    usable_memories,
)
from hebbrix.answers import ANSWER_STATUSES
from hebbrix.known import KNOWN_MEMORIES_MAX, known_memories_payload
from hebbrix.resources import (
    SearchResource,
    _canonical_search_envelope,
    _search_payload,
)
from hebbrix.sync_client import SyncSearchResource

FIXTURES = Path(__file__).parent / "fixtures"
STUB_FIELDS = (
    "memory_id",
    "rank",
    "score",
    "evidence_role",
    "low_confidence",
    "low_confidence_reason",
)


def row(memory_id, rank=1, **fields):
    # A memory row as a search sending known_memories returns it (synthetic).
    return {
        "memory_id": memory_id,
        "id": memory_id,
        "content": f"memory {memory_id}",
        "score": 0.9,
        "rank": rank,
        "low_confidence": False,
        "low_confidence_reason": None,
        "evidence_role": "answer",
        "revision_status": "current",
        "is_current": True,
        "etag": f'"v1-{memory_id}"',
        "known_status": "new",
        **fields,
    }


def stub(memory_id, rank=1, **fields):
    full = row(memory_id, rank, **fields)
    return {key: full[key] for key in STUB_FIELDS}


def page(results, held=(), outdated=(), evidence_ids=None, **fields):
    """An answerable page split into returned and held rows."""

    every = [*results, *held]
    if evidence_ids is None:
        evidence_ids = [
            r["memory_id"] for r in every if r.get("low_confidence") is not True
        ]
    return {
        "query": "Which carrier ships order 5531?",
        "results": list(results),
        "known_unchanged": list(held),
        "known_outdated": list(outdated),
        "total": len(every),
        "search_type": "hybrid",
        "answer_status": "answerable",
        "answer_finality": "final",
        "no_match": False,
        "abstain_recommended": False,
        "confidence_reason": "calibrated_match",
        "query_confidence": 0.97,
        "grounding": {"status": "soft_candidate", "answerability": "answerable"},
        "indexing": {"status": "ready", "answer_risk": "none"},
        "evidence_ids": evidence_ids,
        "evidence_claims": [{"memory_id": i, "claim_text": None} for i in evidence_ids],
        "safety_contract_version": "search-safety-v1",
        **fields,
    }


def no_match_page(results=(), held=(), **fields):
    return page(
        results,
        held,
        evidence_ids=[],
        answer_status="no_relevant_memory",
        answer_finality="none",
        no_match=True,
        abstain_recommended=True,
        confidence_reason="closest_match_not_an_answer",
        query_confidence=0.0,
        grounding={"status": "closest_match", "answerability": "unanswerable"},
        **fields,
    )


def ids(rows):
    return [r["memory_id"] for r in rows]


def candidate(memory_id, **fields):
    return {
        "low_confidence": True,
        "low_confidence_reason": "closest_match_not_an_answer",
        "evidence_role": "related",
        **fields,
    }


# ------------------------------------------------------------ the request


def recording(response):
    sync, asynchronous = Mock(), Mock()
    sync.post.return_value = copy.deepcopy(response)
    asynchronous.post = AsyncMock(return_value=copy.deepcopy(response))
    return sync, asynchronous


@pytest.mark.asyncio
async def test_known_memories_is_absent_from_the_request_unless_given():
    response = page([row("a")])
    sync, asynchronous = recording(response)
    SyncSearchResource(sync).search_with_proof("q", user_id="u")
    await SearchResource(asynchronous).search_with_proof("q", user_id="u")
    for client in (sync, asynchronous):
        body = client.post.call_args.kwargs["json"]
        assert "known_memories" not in body
    # Byte for byte the body 2.12.1 sent: the same keys in the same order.
    assert json.dumps(_search_payload("q", user_id="u")) == json.dumps(
        {
            "query": "q",
            "user_id": "u",
            "limit": 10,
            "search_type": "hybrid",
            "filters": {},
            "include_low_confidence": False,
            "group_by_source": True,
            "debug": False,
            "view": "compact",
        }
    )
    assert _search_payload("q", known_memories=None) == _search_payload("q")


@pytest.mark.asyncio
async def test_known_memories_is_sent_by_every_search_entry_point():
    held = KnownMemories([{"memory_id": "a", "etag": '"v1-a"'}])
    wire = [{"memory_id": "a", "etag": '"v1-a"'}]
    response = page([], [stub("a")])
    sync, asynchronous = recording(response)
    SyncSearchResource(sync).search_with_proof("q", known_memories=held)
    assert sync.post.call_args.kwargs["json"]["known_memories"] == wire
    SyncSearchResource(sync).search("q", known_memories=wire)
    assert sync.post.call_args.kwargs["json"]["known_memories"] == wire
    await SearchResource(asynchronous).search_with_proof(
        "q", known_memories={"a": '"v1-a"'}
    )
    assert asynchronous.post.call_args.kwargs["json"]["known_memories"] == wire
    await SearchResource(asynchronous).search("q", known_memories=held)
    assert asynchronous.post.call_args.kwargs["json"]["known_memories"] == wire

    # An empty set is sent: it asks for each row's etag.
    SyncSearchResource(sync).search_with_proof("q", known_memories=[])
    assert sync.post.call_args.kwargs["json"]["known_memories"] == []

    # The client wrappers pass it through.
    client = MemoryClient(api_key="test")
    client.post = AsyncMock(return_value=copy.deepcopy(response))
    envelope = await client.search_with_proof("q", known_memories=held)
    assert client.post.call_args.kwargs["json"]["known_memories"] == wire
    assert envelope["known_unchanged"] == [stub("a")]
    await client.search("q", known_memories=held)
    assert client.post.call_args.kwargs["json"]["known_memories"] == wire
    await client.close()
    sync_client = SyncMemoryClient(api_key="test")
    sync_client.post = Mock(return_value=copy.deepcopy(response))
    assert sync_client.search("q", known_memories=held) == []
    assert sync_client.post.call_args.kwargs["json"]["known_memories"] == wire
    sync_client.search_with_proof("q", known_memories=held)
    assert sync_client.post.call_args.kwargs["json"]["known_memories"] == wire
    sync_client.close()


@pytest.mark.parametrize(
    "bad",
    [
        [{"memory_id": "a"}],
        [{"memory_id": "", "etag": '"x"'}],
        [{"memory_id": "a", "etag": '"x"'}, {"memory_id": "a", "etag": '"y"'}],
        [{"memory_id": f"m{i}", "etag": '"x"'} for i in range(KNOWN_MEMORIES_MAX + 1)],
        ["a"],
        "a",
    ],
)
def test_a_known_memories_list_the_server_refuses_is_refused_before_sending(bad):
    sync, _ = recording(page([row("a")]))
    with pytest.raises(ValueError):
        SyncSearchResource(sync).search_with_proof("q", known_memories=bad)
    assert not sync.post.called
    assert len(known_memories_payload([{"memory_id": "a", "etag": '"x"'}] * 1)) == 1


# ------------------------------------------------------------ the response


def test_the_new_fields_reach_the_caller_unchanged():
    outdated = [
        {
            "memory_id": "z",
            "status": "superseded",
            "replaced_by": "y",
            "current_memory_id": "y",
        }
    ]
    response = page([row("a", known_status="changed")], [stub("b", 2)], outdated)
    envelope = _canonical_search_envelope(response)
    assert "sdk_safety_reason" not in envelope
    assert envelope["results"][0]["etag"] == '"v1-a"'
    assert envelope["results"][0]["known_status"] == "changed"
    assert envelope["known_unchanged"] == [stub("b", 2)]
    assert envelope["known_outdated"] == outdated
    assert envelope["total"] == 2


def test_a_page_whose_every_row_is_held_is_an_answer_not_a_no_match():
    # The HX-18 page: the caller holds the only memory that answers.
    response = page([], [stub("a")])
    envelope = _canonical_search_envelope(response)
    assert "sdk_safety_reason" not in envelope  # 2.12.1: no_evidence_rows
    assert envelope["no_match"] is False
    assert envelope["evidence_ids"] == ["a"]
    assert envelope["known_unchanged"] == [stub("a")]
    decision = should_answer(envelope)
    assert decision and decision.reason == "answerable" and decision.action == "answer"
    assert decision.memories == [] and decision.held_memories == [stub("a")]
    assert usable_memories(envelope) == []  # the rows returned; the held are yours

    for options in ({"history": True}, {"require_ready": True}):
        assert should_answer(envelope, **options).held_memories == [stub("a")]


def test_held_and_returned_rows_answer_together_in_page_order():
    response = page(
        [row("b", 2, known_status="changed"), {**row("c", 3), **candidate("c")}],
        [
            stub("a", 1),
            {**stub("d", 4), "low_confidence": True, "evidence_role": "related"},
        ],
    )
    envelope = _canonical_search_envelope(response)
    assert "sdk_safety_reason" not in envelope
    decision = should_answer(envelope)
    assert decision.answer
    assert ids(decision.memories) == ["b"]
    assert ids(decision.held_memories) == ["a"]
    assert ids(decision.context) == ["c"]
    assert ids(decision.held_context) == ["d"]

    held = KnownMemories()
    held.add("a", '"v1-a"', row("a", 1, content="Order 5531 ships with Carrier A."))
    text = answer_context(envelope, decision, known=held)
    assert text.index("Order 5531 ships with Carrier A.") < text.index("memory b")
    assert text.startswith(
        "Memories to answer from (current, supported for this message):\n[1]"
    )
    without = answer_context(envelope, decision)
    assert "[1] (memory a: you already hold it; its text is in your copy)" in without
    assert "[2]" in without and "memory b" in without


def test_a_held_copy_is_rendered_with_this_pages_judgement():
    old = row(
        "a",
        7,
        low_confidence=True,
        evidence_role="related",
        metadata={"grounding": {"status": "soft_candidate"}, "memory_type": "fact"},
    )
    held = KnownMemories()
    held.add("a", '"v1-a"', old)
    envelope = _canonical_search_envelope(page([], [stub("a", 1)]))
    text = answer_context(envelope, known=held)
    assert "fact" in text and "soft_candidate" not in text
    assert "memory a" in text


def test_outdated_memories_are_listed_and_the_held_set_drops_them():
    held = KnownMemories({"a": '"v1-a"', "b": '"v1-b"', "c": '"v1-c"'})
    outdated = [
        {
            "memory_id": "b",
            "status": "superseded",
            "replaced_by": "b2",
            "current_memory_id": "b3",
        },
        {
            "memory_id": "c",
            "status": "deleted",
            "replaced_by": None,
            "current_memory_id": None,
        },
    ]
    envelope = _canonical_search_envelope(page([row("e")], [stub("a", 2)], outdated))
    assert envelope["known_outdated"] == outdated
    assert should_answer(envelope).answer
    dropped = held.update(envelope)
    assert dropped == {"b": "b3", "c": None}
    assert list(held) == ["e", "a"]  # e returned new, then a confirmed; both held
    assert held.etag("e") == '"v1-e"' and held.get("e")["content"] == "memory e"


@pytest.mark.parametrize(
    "response, reason",
    [
        # evidence_ids name only a memory on neither list: nothing on the page.
        (page([], [], evidence_ids=["x"]), "no_evidence_rows"),
        # a held evidence row must be bound, as a returned one must.
        (
            page([row("a")], [stub("b", 2)], evidence_ids=["a"]),
            "rows_not_bound_to_evidence_ids",
        ),
        # held evidence beside no_match is a contradiction.
        (
            {**no_match_page([], [stub("a")]), "evidence_ids": ["a"]},
            "no_match_contains_evidence",
        ),
        (no_match_page([], [stub("a")]), "rows_not_bound_to_evidence_ids"),
        (page([], [{"rank": 1}], evidence_ids=[]), "invalid_known_unchanged"),
        (
            page([], [stub("a"), stub("a")], evidence_ids=["a"]),
            "duplicate_known_unchanged",
        ),
        (
            page([row("a")], [stub("a")], evidence_ids=["a"]),
            "duplicate_known_unchanged",
        ),
        (
            {**page([], [stub("a")]), "known_unchanged": stub("a")},
            "invalid_known_unchanged",
        ),
        (page([row("a")], [], [{"status": "deleted"}]), "invalid_known_outdated"),
        (
            {**page([row("a")]), "known_outdated": {"a": "deleted"}},
            "invalid_known_outdated",
        ),
    ],
)
def test_a_page_the_held_rows_do_not_explain_still_fails_closed(response, reason):
    envelope = _canonical_search_envelope(response)
    assert envelope["sdk_safety_reason"] == reason
    assert envelope["results"] == [] and envelope["known_unchanged"] == []
    assert envelope["known_outdated"] == [] and envelope["total"] == 0
    assert envelope["no_match"] is True and envelope["evidence_ids"] == []
    decision = should_answer(envelope)
    assert not decision and decision.reason == "malformed_response"
    assert decision.held_memories == [] and decision.held_context == []


def test_unknown_evidence_ids_beside_held_candidates_never_answer():
    # Before: a candidate row and an id on no row was accepted, never answered.
    held_candidate = {**stub("a"), **candidate("a")}
    envelope = _canonical_search_envelope(
        page([], [held_candidate], evidence_ids=["x"])
    )
    decision = should_answer(envelope)
    assert not decision and decision.reason == "no_usable_memories"
    assert decision.held_context == [held_candidate]


def test_held_closest_matches_beside_no_match_stay_context():
    held_candidate = {**stub("a"), **candidate("a")}
    returned = {**row("b", 2), **candidate("b")}
    envelope = _canonical_search_envelope(no_match_page([returned], [held_candidate]))
    assert "sdk_safety_reason" not in envelope
    assert envelope["results"] == [returned]
    assert envelope["known_unchanged"] == [held_candidate]
    assert envelope["total"] == 2
    decision = should_answer(envelope)
    assert decision.action == "say_unknown" and decision.reason == "no_relevant_memory"
    assert decision.held_memories == [] and decision.held_context == [held_candidate]


def test_a_history_row_held_at_its_version_is_never_current_evidence():
    past = row(
        "old",
        2,
        known_status="same",
        revision_status="superseded",
        is_current=False,
        low_confidence=True,
        low_confidence_reason="superseded_version",
        evidence_role="related",
    )
    envelope = _canonical_search_envelope(page([past], [stub("a")]))
    decision = should_answer(envelope)
    assert ids(decision.memories) == [] and ids(decision.held_memories) == ["a"]
    assert ids(should_answer(envelope, history=True).memories) == ["old"]
    # A same row that claims to be current contradicts itself: not evidence.
    liar = row("liar", 2, known_status="same")
    decision = should_answer(_canonical_search_envelope(page([liar], [])))
    assert not decision and decision.reason == "no_usable_memories"
    assert (
        should_answer(page([row("x", known_status="future")], [])).reason
        == "no_usable_memories"
    )


def test_held_rules_on_an_unverified_page_are_context():
    rule = {**stub("r"), "low_confidence": True, "evidence_role": "applicable_rule"}
    response = page(
        [],
        [rule],
        evidence_ids=["r"],
        answer_status="unverified",
        abstain_recommended=True,
        confidence_reason="soft_claim_candidate",
    )
    decision = should_answer(_canonical_search_envelope(response))
    assert decision.reason == "applicable_rule" and decision.action == "use_as_context"
    assert decision.held_context == [rule]


def test_a_null_or_absent_field_is_the_page_as_before():
    base = page([row("a")], [])
    for variant in ({}, {"known_unchanged": None, "known_outdated": None}):
        response = {
            k: v
            for k, v in base.items()
            if k not in ("known_unchanged", "known_outdated")
        }
        response.update(variant)
        envelope = _canonical_search_envelope(response)
        assert "sdk_safety_reason" not in envelope
        assert envelope.get("known_unchanged") is None
        decision = should_answer(envelope)
        assert (
            decision.answer
            and decision.held_memories == []
            and decision.held_context == []
        )
    # Reason never takes known_memories: its sources are checked as before.
    reason = {k: v for k, v in base.items() if k != "results"}
    reason["sources"] = [row("a")]
    reason["known_unchanged"] = "ignored"
    assert "sdk_safety_reason" not in _canonical_search_envelope(
        reason, rows_key="sources"
    )


def test_old_servers_rows_without_etag_are_not_held():
    held = KnownMemories()
    response = page(
        [{k: v for k, v in row("a").items() if k not in ("etag", "known_status")}]
    )
    del response["known_unchanged"], response["known_outdated"]
    assert held.update(_canonical_search_envelope(response)) == {}
    assert len(held) == 0 and held.request() == []


# ------------------------------------------------------------ KnownMemories


def test_known_memories_tracks_versions_and_recency():
    held = KnownMemories(
        [{"memory_id": "a", "etag": '"1"'}, {"memory_id": "b", "etag": '"1"'}]
    )
    assert held.request() == [
        {"memory_id": "a", "etag": '"1"'},
        {"memory_id": "b", "etag": '"1"'},
    ]
    assert "a" in held and len(held) == 2 and held.get("a") is None
    # a changed row replaces the version and the copy.
    held.update(page([row("a", etag='"2"', known_status="changed")], [stub("b", 2)]))
    assert held.etag("a") == '"2"' and held.get("a")["content"] == "memory a"
    assert list(held) == ["a", "b"]  # b confirmed after a was returned
    # a held memory returned as history is dropped; history is never held.
    past = row(
        "a",
        etag='"3"',
        known_status="changed",
        revision_status="superseded",
        is_current=False,
    )
    assert held.update(page([past, row("n")], [])) == {"a": None}
    assert "a" not in held and held.etag("n") == '"v1-n"'
    held.update(page([row("p", revision_status="historical")], []))
    assert "p" not in held
    # passages have no version.
    held.update(page([row("doc", etag=None)], []))
    assert "doc" not in held
    held.discard("n")
    assert list(held) == ["b"]
    # copies are copies.
    held.add("c", '"1"', {"content": "x"})
    held.get("c")["content"] = "changed"
    assert held.get("c")["content"] == "x"


def test_known_memories_sends_the_most_recent_within_its_limit():
    held = KnownMemories(limit=3)
    for index in range(5):
        held.add(f"m{index}", f'"{index}"')
    held.update(page([], [stub("m0")]))  # confirmed: now the most recent
    assert [e["memory_id"] for e in held.request()] == ["m3", "m4", "m0"]
    assert len(held) == 5
    for bad in (0, KNOWN_MEMORIES_MAX + 1, True):
        with pytest.raises(ValueError):
            KnownMemories(limit=bad)
    with pytest.raises(ValueError):
        held.add("x", "")
    assert held.update(None) == {} and held.update({"results": "x"}) == {}


# ------------------------------------------- properties: seeded, both shapes

SEED = 20261206
ENVELOPES = 400
_ABSENT = object()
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
    out = {
        "memory_id": memory_id,
        "content": f"memory {index}",
        "rank": index + 1,
        "score": 0.5,
    }
    _put(out, "id", rng.choice([memory_id] * 17 + [_ABSENT, _ABSENT, "other"]))
    flag = rng.choice([True, True, False, False, False, _ABSENT, None, "true"])
    _put(out, "low_confidence", flag)
    if flag is True:
        out["low_confidence_reason"] = rng.choice(
            [
                "closest_match_not_an_answer",
                "claim_grounding_unverified",
                "superseded_version",
            ]
        )
    revision = rng.choice(
        [
            "current",
            "current",
            "current",
            "superseded",
            "historical",
            "conflicting",
            _ABSENT,
        ]
    )
    _put(out, "revision_status", revision)
    _put(out, "is_current", rng.choice([revision == "current", True, False, _ABSENT]))
    _put(
        out,
        "evidence_role",
        rng.choice(["answer", "related", "applicable_rule", _ABSENT]),
    )
    return out


def _random_envelope(rng):
    """A response of any shape, without known_memories, biased toward
    answerable pages (the ones the held rows change)."""

    rows = [_random_row(rng, index) for index in range(rng.randint(0, 5))]
    if rows and rng.random() < 0.05:
        rows.append(rng.choice(["not a row", {"content": "no id"}]))
    row_ids = [r["memory_id"] for r in rows if isinstance(r, dict) and "memory_id" in r]
    shape = rng.choice(
        ["answerable", "answerable", "answerable", "closest", "superseded", "free"]
    )
    if shape == "closest":
        for r in rows:
            if isinstance(r, dict) and rng.random() < 0.9:
                r["low_confidence"] = True
        evidence_ids = [] if rng.random() < 0.85 else row_ids[:1]
        fields = {
            "answer_status": "no_relevant_memory",
            "no_match": True,
            "abstain_recommended": True,
            "confidence_reason": "closest_match_not_an_answer",
            "grounding": {"status": "closest_match", "answerability": "unanswerable"},
        }
    elif shape in ("answerable", "superseded"):
        evidence_ids = [
            r["memory_id"]
            for r in rows
            if isinstance(r, dict)
            and "memory_id" in r
            and (r.get("low_confidence") is not True or rng.random() < 0.5)
            and rng.random() < 0.95
        ]
        if rng.random() < 0.1:
            evidence_ids.append("elsewhere")
        fields = {
            "answer_status": shape,
            "no_match": False,
            "abstain_recommended": shape == "superseded",
            "confidence_reason": "calibrated_match" if shape == "answerable" else None,
            "grounding": {"status": "soft_candidate", "answerability": "answerable"},
        }
    else:
        evidence_ids = [i for i in row_ids if rng.random() < 0.6] + (
            ["elsewhere"] if rng.random() < 0.2 else []
        )
        fields = {
            "answer_status": rng.choice([*ANSWER_STATUSES, "future_status"]),
            "no_match": rng.choice([False, False, True, "true"]),
            "abstain_recommended": rng.choice([False, True]),
            "confidence_reason": rng.choice(
                [None, "authorization_not_verifiable", "soft_claim_candidate"]
            ),
            "grounding": rng.choice(
                [
                    {"status": "supported", "answerability": "answerable"},
                    {"status": "supported", "answerability": "context_only"},
                ]
            ),
        }
    envelope = {
        "results": rows,
        "total": len(rows),
        "query_confidence": rng.choice([0.0, 0.3, 0.49, 0.75, 0.9, 0.99, 0.99, 1.5]),
        "evidence_ids": evidence_ids,
        "safety_contract_version": rng.choice(["search-safety-v1"] * 19 + ["future"]),
        **fields,
    }
    _put(envelope, "decision_abstained", rng.choice([False, False, True, _ABSENT]))
    _put(envelope, "degraded", rng.choice([False, True, _ABSENT, _ABSENT]))
    _put(
        envelope,
        "indexing",
        rng.choice(
            [
                {"status": "ready", "answer_risk": "none"},
                {"status": "incomplete", "answer_risk": "may_change"},
                _ABSENT,
            ]
        ),
    )
    if rng.random() < 0.05:
        del envelope[rng.choice(["no_match", "grounding", "evidence_ids"])]
    if rng.random() < 0.12:  # Reason's shape: cited sources, not search rows
        envelope["sources"] = envelope.pop("results")
        envelope.pop("total")
        envelope["answer"] = rng.choice([None, "An answer."])
    return envelope


_LEGACY_DECISION = (
    "answer",
    "reason",
    "action",
    "memories",
    "context",
    "cited_context",
)


def _outputs(envelope):
    """What 2.12.1 returned for a response: the checked envelope, every
    decision (in the fields 2.12.1's AnswerDecision has) and its
    answer_context."""

    rows_key = "sources" if "sources" in envelope else "results"
    checked = _canonical_search_envelope(copy.deepcopy(envelope), rows_key=rows_key)
    decisions = []
    for options in _OPTIONS:
        for source in (checked, envelope):
            decision = should_answer(copy.deepcopy(source), **options)
            decisions.append(
                {field: getattr(decision, field) for field in _LEGACY_DECISION}
            )
            decisions.append(answer_context(copy.deepcopy(source), decision))
    return checked, decisions


def _digest(envelope):
    checked, decisions = _outputs(envelope)
    text = json.dumps([checked, decisions], sort_keys=True, default=repr)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def test_without_the_field_every_output_is_2_12_1s():
    # Digests of 2.12.1's outputs (validator, should_answer and answer_context,
    # 4 option sets, on the checked and the raw response) for the same seeded
    # responses, recorded by running 2.12.1 (git d46bde955) on this generator.
    recorded = json.loads((FIXTURES / "search_envelopes_2_12_1.json").read_text())
    assert recorded["seed"] == SEED and len(recorded["digests"]) == ENVELOPES
    rng = random.Random(SEED)
    changed = []
    for index in range(ENVELOPES):
        envelope = _random_envelope(rng)
        if _digest(envelope) != recorded["digests"][index]:
            changed.append(index)
        checked, _ = _outputs(envelope)
        assert "known_unchanged" not in checked and "known_outdated" not in checked
        for options in _OPTIONS:
            decision = should_answer(checked, **options)
            assert decision.held_memories == [] and decision.held_context == []
    assert changed == []


def _split(rng, envelope):
    """The same page from a server that applied known_memories: some current
    rows held at the version shown (taken off), the others returned with etag
    and known_status, and some outdated memories off the page."""

    rows = envelope["results"]
    holdable = [
        r
        for r in rows
        if isinstance(r, dict)
        and isinstance(r.get("memory_id"), str)
        and r.get("id", r["memory_id"]) == r["memory_id"]
        and r.get("revision_status") == "current"
        and r.get("is_current") is not False
    ]
    held = [r for r in holdable if rng.random() < 0.6]
    split = dict(envelope)
    returned = []
    for r in rows:
        if any(r is h for h in held):
            continue
        if isinstance(r, dict):
            r = dict(r)
            r["etag"] = f'"{rng.random()}"'
            current = (
                r.get("revision_status") == "current"
                and r.get("is_current") is not False
            )
            r["known_status"] = (
                rng.choice(["new", "changed"])
                if current
                else rng.choice(["new", "changed", "same"])
            )
        returned.append(r)
    split["results"] = returned
    split["known_unchanged"] = [{k: h.get(k) for k in STUB_FIELDS} for h in held]
    split["known_outdated"] = [
        {
            "memory_id": f"gone{i}",
            "status": rng.choice(["changed", "ended", "superseded", "deleted"]),
            "replaced_by": None,
            "current_memory_id": None,
        }
        for i in range(rng.randint(0, 2))
    ]
    return split, held


def _page_ids(rows, held=()):
    return sorted(str(r.get("memory_id")) for r in [*rows, *held])


def test_a_page_decides_the_same_whichever_of_its_rows_are_held():
    rng = random.Random(SEED + 1)
    seen = {
        "all_held_answers": 0,
        "mixed_answers": 0,
        "failed_closed": 0,
        "held_context": 0,
    }
    for _ in range(ENVELOPES):
        whole = _random_envelope(rng)
        if "results" not in whole:
            continue
        split, held = _split(rng, whole)
        a = _canonical_search_envelope(copy.deepcopy(whole))
        b = _canonical_search_envelope(copy.deepcopy(split))
        failed_a = a.get("sdk_safety_reason") not in (
            None,
            "degraded_evidence_preserved",
        )
        failed_b = b.get("sdk_safety_reason") not in (
            None,
            "degraded_evidence_preserved",
        )
        assert failed_a == failed_b, (whole, split)
        seen["failed_closed"] += failed_a
        for key in (
            "no_match",
            "abstain_recommended",
            "evidence_ids",
            "query_confidence",
            "total",
        ):
            assert a.get(key) == b.get(key), key
        assert _page_ids(a["results"]) == _page_ids(b["results"], b["known_unchanged"])
        for options in _OPTIONS:
            for x, y in ((a, b), (whole, split)):
                one, two = should_answer(copy.deepcopy(x), **options), should_answer(
                    copy.deepcopy(y), **options
                )
                assert (one.answer, one.reason, one.action) == (
                    two.answer,
                    two.reason,
                    two.action,
                )
                assert _page_ids(one.memories) == _page_ids(
                    two.memories, two.held_memories
                )
                assert _page_ids(one.context) == _page_ids(
                    two.context, two.held_context
                )
                if two.answer and two.held_memories and not two.memories:
                    seen["all_held_answers"] += 1
                elif two.answer and two.held_memories:
                    seen["mixed_answers"] += 1
                seen["held_context"] += bool(two.held_context)
    assert seen["all_held_answers"] >= 30, seen
    assert seen["mixed_answers"] >= 30, seen
    assert seen["failed_closed"] >= 30, seen
    assert seen["held_context"] >= 30, seen
