"""Partial answers are told apart from complete ones (HX-06/07), and targeted
known_memories selection (HX-18b).

The customer asked for Rowan's, Rowen's and Rowland's aliases with ``limit: 1``.
The page held one row (Rowan's alias), ``answer_coverage.complete`` was false,
and ``should_answer`` returned true with nothing saying the answer covered one
part of three. In a long replay a cap-plus-quote question came back answerable
with the cap supported and the quote missing.

``answer_status`` keeps its seven values (2.12.0 and 2.12.2 refuse any other
as malformed). The decision now says ``complete`` and ``missing_parts``, read
from ``answer_coverage`` or from 1.4.54's ``coverage_status`` /
``facet_evidence``; ``require_complete=True`` declines a partial page. The
default still answers it from the supported part, and ``answer_context`` names
the parts the model must say it does not know. Every value below is invented.
"""

import copy
import random

import pytest
from hebbrix import (
    KnownMemories,
    answer_context,
    should_answer,
    usable_memories,
)
from hebbrix.answers import PARTIAL_ANSWER, RAISE_LIMIT
from hebbrix.known import known_memories_payload

ALIASES = "What are the aliases of Rowan, Rowen and Rowland?"


def row(memory_id, rank=1, content=None, **fields):
    return {
        "memory_id": memory_id,
        "id": memory_id,
        "content": content or f"memory {memory_id}",
        "score": 0.9,
        "rank": rank,
        "low_confidence": False,
        "low_confidence_reason": None,
        "evidence_role": "answer",
        "revision_status": "current",
        "is_current": True,
        **fields,
    }


def part(asks, status, memory_ids=(), beyond_limit=False):
    return {
        "asks": asks,
        "status": status,
        "memory_ids": list(memory_ids),
        "verify_live": False,
        "beyond_limit": beyond_limit,
    }


def facets(parts):
    return [
        {
            "facet_index": n,
            "facet_id": f"part_{n + 1}",
            "query": p["asks"],
            "canonical_intent": None,
            "required": 1,
            "satisfied": p["status"] == "supported",
            "memory_ids": p["memory_ids"],
            "missing_count": 0 if p["status"] == "supported" else 1,
            "candidate_satisfied": p["status"] == "supported" or p["beyond_limit"],
            "relation_evidence": [],
        }
        for n, p in enumerate(parts)
    ]


def page(results, parts=None, coverage_status=None, query=ALIASES, **fields):
    """An answerable search page (the server's envelope), with the reading of
    the question's parts when given."""

    out = {
        "query": query,
        "results": list(results),
        "total": len(results),
        "answer_status": "answerable",
        "answer_finality": "final",
        "no_match": False,
        "abstain_recommended": False,
        "confidence_reason": "calibrated_match",
        "query_confidence": 0.95,
        "grounding": {"status": "supported", "answerability": "answerable"},
        "indexing": {"status": "ready", "answer_risk": "none"},
        "evidence_ids": [r["memory_id"] for r in results],
        "coverage_status": coverage_status or "not_applicable",
        **fields,
    }
    if parts is not None:
        out["answer_coverage"] = {
            "checked": True,
            "complete": all(p["status"] == "supported" for p in parts),
            "parts": parts,
            "verify_live": False,
            "recovery": {"ran": True, "added": 3},
        }
        if coverage_status in ("complete", "incomplete"):
            out["facet_evidence"] = facets(parts)
    return out


ROWAN = row("mem_rowan", content="Rowan's launch dinner goes by the alias GOLD LARK.")


def aliases_limit_1():
    return page(
        [ROWAN],
        [
            part("alias of Rowan", "supported", ["mem_rowan"]),
            part("alias of Rowen", "missing", beyond_limit=True),
            part("alias of Rowland", "missing", beyond_limit=True),
        ],
        coverage_status="incomplete",
    )


def test_a_page_supporting_one_part_of_three_is_a_partial_answer():
    response = aliases_limit_1()
    decision = should_answer(response)
    # The default answers from the part supported, and says it is partial.
    assert decision and decision.reason == "answerable" and decision.memories == [ROWAN]
    assert decision.complete is False
    assert [p["asks"] for p in decision.missing_parts] == ["alias of Rowen", "alias of Rowland"]
    assert all(p["beyond_limit"] and p["status"] == "missing" for p in decision.missing_parts)
    context = answer_context(response, decision)
    assert "GOLD LARK" in context
    assert "do not answer (say you do not know them" in context
    assert "- alias of Rowen" in context and "- alias of Rowland" in context

    # A caller that requires every part declines it; the found part is context.
    strict = should_answer(response, require_complete=True)
    assert not strict and strict.reason == PARTIAL_ANSWER and strict.action == RAISE_LIMIT
    assert strict.memories == [] and strict.context == [ROWAN]
    assert strict.complete is False and strict.missing_parts == decision.missing_parts
    assert usable_memories(response, require_complete=True) == []
    assert "GOLD LARK" not in answer_context(response, require_complete=True)


def test_a_part_nothing_supports_says_unknown_rather_than_raise_the_limit():
    cap = row("mem_cap", content="Amber's approved spending cap is $810.")
    response = page(
        [cap],
        [part("Amber's approved cap", "supported", ["mem_cap"]), part("the caterer's quote", "missing")],
        coverage_status="incomplete",
        query="What is Amber's approved cap, and what did the caterer quote?",
    )
    decision = should_answer(response)
    assert decision and decision.complete is False
    assert decision.missing_parts == [
        {"asks": "the caterer's quote", "status": "missing", "beyond_limit": False}
    ]
    strict = should_answer(response, require_complete=True)
    assert (strict.answer, strict.reason, strict.action) == (False, PARTIAL_ANSWER, "say_unknown")


def test_a_part_the_memories_say_was_never_set_is_named_as_such():
    survey = row("mem_alias", content="Project Alton's codename is COPPER FINCH.")
    response = page(
        [survey],
        [part("Alton's codename", "supported", ["mem_alias"]), part("the preview survey's audience", "not_set")],
        coverage_status="incomplete",
    )
    decision = should_answer(response)
    assert decision.missing_parts == [
        {"asks": "the preview survey's audience", "status": "not_set", "beyond_limit": False}
    ]
    assert "- the preview survey's audience: the memories say it was never set" in answer_context(
        response, decision
    )


def test_a_complete_page_and_an_unmeasured_one_answer_in_every_mode():
    rows = [ROWAN, row("mem_rowen", 2), row("mem_rowland", 3)]
    complete = page(
        rows,
        [
            part("alias of Rowan", "supported", ["mem_rowan"]),
            part("alias of Rowen", "supported", ["mem_rowen"]),
            part("alias of Rowland", "supported", ["mem_rowland"]),
        ],
        coverage_status="complete",
    )
    for require_complete in (False, True):
        decision = should_answer(complete, require_complete=require_complete)
        assert decision and decision.complete is True and decision.missing_parts == []
        assert "do not answer" not in answer_context(complete, decision)
    # A fast search, a narrow question or an older server does not measure its
    # parts: complete is None and require_complete does not decline it.
    unmeasured = page(rows)
    for require_complete in (False, True):
        decision = should_answer(unmeasured, require_complete=require_complete)
        assert decision and decision.complete is None and decision.missing_parts == []


def test_server_1461s_envelope_is_read_from_answer_coverage():
    """1.4.61 said ``coverage_status: not_applicable`` beside an
    ``answer_coverage`` whose ``complete`` was false: the reading is the
    authority."""

    response = page(
        [ROWAN],
        [part("alias of Rowan", "supported", ["mem_rowan"]), part("alias of Rowen", "missing")],
    )
    del response["answer_coverage"]["parts"][1]["beyond_limit"]  # 1.4.61 did not send it
    assert response["coverage_status"] == "not_applicable"
    decision = should_answer(response)
    assert decision and decision.complete is False
    assert decision.missing_parts == [{"asks": "alias of Rowen", "status": "missing", "beyond_limit": False}]
    assert not should_answer(response, require_complete=True)


def test_server_1454s_facet_coverage_is_read_without_answer_coverage():
    response = page([ROWAN], coverage_status="incomplete")
    response["facet_evidence"] = [
        {"facet_index": 0, "query": "alias of Rowan", "required": True, "satisfied": True,
         "candidate_satisfied": True},
        {"facet_index": 1, "query": "alias of Rowen", "required": True, "satisfied": False,
         "candidate_satisfied": True},
        {"facet_index": 2, "query": "an optional detail", "required": False, "satisfied": False},
    ]
    decision = should_answer(response)
    assert decision and decision.complete is False
    assert decision.missing_parts == [{"asks": "alias of Rowen", "status": "missing", "beyond_limit": True}]
    strict = should_answer(response, require_complete=True)
    assert strict.action == RAISE_LIMIT
    response["coverage_status"] = "complete"
    response["facet_evidence"] = response["facet_evidence"][:1]
    assert should_answer(response, require_complete=True).complete is True


def test_require_complete_applies_to_history_answers_and_never_to_declines():
    response = aliases_limit_1()
    assert not should_answer(response, history=True, require_complete=True)
    for status in ("conflicting", "superseded", "unverified", "indexing", "no_relevant_memory", "unavailable"):
        declined = dict(response, answer_status=status)
        default = should_answer(declined)
        strict = should_answer(declined, require_complete=True)
        assert not default and (strict.reason, strict.action) == (default.reason, default.action), status


# --------------------------------------------------------------------- property


def _random_response(rnd):
    pool = [row(f"m{i}", i + 1) for i in range(6)]
    rows = rnd.sample(pool, rnd.randint(0, 4))
    for r in rows:
        if rnd.random() < 0.2:
            r.update(low_confidence=True, low_confidence_reason="closest_match_not_an_answer",
                     evidence_role="candidate")
    statuses = ("supported", "missing", "not_set")
    parts = [
        part(f"part {n}", rnd.choice(statuses), rnd.sample([r["memory_id"] for r in rows], min(len(rows), 1)),
             beyond_limit=rnd.random() < 0.3)
        for n in range(rnd.randint(0, 4))
    ]
    response = page(rows, parts if rnd.random() < 0.8 else None,
                    coverage_status=rnd.choice(("complete", "incomplete", "not_applicable", None)),
                    answer_status=rnd.choice(("answerable", "answerable", "unverified", "superseded")))
    if rnd.random() < 0.2:
        response.pop("answer_coverage", None)
    return response


def _strip_coverage(response):
    out = copy.deepcopy(response)
    for key in ("answer_coverage", "facet_evidence"):
        out.pop(key, None)
    out["coverage_status"] = "not_applicable"
    return out


def test_property_require_complete_only_ever_takes_partial_answers_away():
    """Seeded: random pages and readings. Without ``require_complete`` the
    decision is the one 2.12.2 made (the same decision with every coverage field
    removed); with it, an answer is a default answer whose page is not partial,
    with the same rows; a page with a part missing is never ``complete`` (one
    ``incomplete`` without naming its parts is not complete either)."""

    rnd = random.Random(20261206)
    seen = {"partial": 0, "declined": 0}
    for case in range(500):
        response = _random_response(rnd)
        history = rnd.random() < 0.2
        base = should_answer(_strip_coverage(response), history=history)
        default = should_answer(response, history=history)
        strict = should_answer(response, history=history, require_complete=True)
        same = ("answer", "reason", "action", "memories", "context", "held_memories", "held_context")
        assert all(getattr(default, k) == getattr(base, k) for k in same), case
        assert not default.missing_parts or default.complete is False, case
        assert strict.complete == default.complete and strict.missing_parts == default.missing_parts, case
        if strict.answer:
            assert default.answer and strict.memories == default.memories and strict.complete is not False, case
        elif default.answer:
            assert default.complete is False and strict.reason == PARTIAL_ANSWER, case
            assert strict.action == (RAISE_LIMIT if any(p["beyond_limit"] for p in default.missing_parts)
                                     else "say_unknown"), case
            seen["declined"] += 1
        else:
            assert (strict.reason, strict.action) == (default.reason, default.action), case
        if default.answer and default.complete is False:
            seen["partial"] += 1
            context = answer_context(response, default)
            assert all((p["asks"] or "(a part of the question)") in context for p in default.missing_parts), case
    assert seen["partial"] >= 50 and seen["declined"] == seen["partial"]


# ------------------------------------------------------- targeted known_memories


def test_request_names_only_the_held_memories_asked_for():
    held = KnownMemories({"m1": '"v1"', "m2": '"v2"', "m3": '"v3"'}, limit=2)
    assert held.request() == [{"memory_id": "m2", "etag": '"v2"'}, {"memory_id": "m3", "etag": '"v3"'}]
    assert held.request(["m1", "m9"]) == [{"memory_id": "m1", "etag": '"v1"'}]
    assert held.request({"m1", "m2", "m3"}) == held.request()  # still at most limit, most recent kept
    assert held.request([]) == []
    assert known_memories_payload(held.request(["m3"])) == [{"memory_id": "m3", "etag": '"v3"'}]
    with pytest.raises(ValueError):
        held.request("m1")


def test_a_held_row_the_model_never_read_is_rendered_from_its_copy_when_it_becomes_evidence():
    """A memory first returned as context (the model never saw it) and then
    held: when a later page answers from it, it comes back in
    ``known_unchanged``, and the context gives the model its text."""

    held = KnownMemories()
    first = row("mem_cap", content="Amber's approved spending cap is $810.", etag='"v1"',
                known_status="new", low_confidence=True, low_confidence_reason="related_context",
                evidence_role="candidate")
    held.update({"results": [first]})  # held, never given to the model
    later = page([], query="What is Amber's cap?")
    later["known_unchanged"] = [{"memory_id": "mem_cap", "rank": 1, "score": 0.9, "evidence_role": "answer",
                                 "low_confidence": False, "low_confidence_reason": None}]
    later["evidence_ids"] = ["mem_cap"]
    decision = should_answer(later)
    assert decision and [e["memory_id"] for e in decision.held_memories] == ["mem_cap"]
    assert "$810" in answer_context(later, decision, known=held)
    assert "$810" not in answer_context(later, decision)  # without your copies: by id only


def test_property_targeted_requests_are_a_subset_in_recency_order():
    rnd = random.Random(1806)
    for case in range(300):
        ids = [f"m{i}" for i in range(rnd.randint(0, 12))]
        held = KnownMemories(limit=rnd.randint(1, 8))
        for memory_id in rnd.sample(ids, len(ids)):
            held.add(memory_id, f'"{memory_id}"')
        wanted = set(rnd.sample(ids + ["x1", "x2"], rnd.randint(0, len(ids) + 2)))
        got = [e["memory_id"] for e in held.request(wanted)]
        order = [m for m in held if m in wanted]
        assert got == order[-held.limit:], case
        assert len(got) <= held.limit and set(got) <= wanted, case
