"""Request fields only the memory engine reads: sent when given, and a request without them is what it was before.

``fixtures/wire_2_12_3.json`` holds what release 2.12.3 sends for every call in CALLS (recorded there, by
``python test_engine_fields_wire.py record``), so an omitted new argument is compared with what went before it, key
order included, not with a copy of today's code.
"""

import asyncio
import copy
import inspect
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest
from hebbrix.client import MemoryClient
from hebbrix.experience import ExperienceRequest
from hebbrix.resources import ProofLoopResource
from hebbrix.sync_client import SyncMemoryClient, SyncProofLoopResource

FIXTURE = Path(__file__).parent / "fixtures" / "wire_2_12_3.json"

POLICY = "ops:v1"
CANDIDATES = [{"action_key": "restart"}, {"action_key": "wait"}]
CONTEXT = {"service": "ledger"}
SCHEMA = {"version": "v1", "fields": {"service": {"values": ["ledger", "billing"]}}}
ACTIONS = {"restart": {"target": "ledger", "description": "restart it"}}
SCOPE = {"collection_id": "collection", "user_id": "customer"}
DIGEST = "a" * 64


async def advisor(card):
    return {
        "chosen_action_key": "wait",
        "action_probability": 0.75,
        "behavior_probabilities": {"restart": 0.25, "wait": 0.75},
    }


# name: (object on the client, method, args, kwargs). The method is the part of the name before ":".
CALLS = {
    "decide:least": ("proofloop", [], dict(policy_key=POLICY, candidates=CANDIDATES)),
    "decide:most": (
        "proofloop",
        [],
        dict(
            policy_key=POLICY,
            candidates=CANDIDATES,
            proof_context={"token": "proof"},
            idempotency_key="d-1",
            context=CONTEXT,
            mode="auto",
            metadata={"n": 1},
            **SCOPE,
        ),
    ),
    "decide_batch": (
        "proofloop",
        [
            [
                {
                    "policy_key": POLICY,
                    "candidates": CANDIDATES,
                    "idempotency_key": "d-1",
                    "proof_context": "proof",
                }
            ]
        ],
        {},
    ),
    "record_outcomes_batch": (
        "proofloop",
        [[{"decision_id": "d", "idempotency_key": "o", "outcome": {"reward": 1}}]],
        dict(view="full"),
    ),
    "register_verifier": (
        "proofloop",
        [],
        dict(
            policy_key=POLICY,
            api_key_id="key",
            source_system="ci",
            metric_keys=["ok"],
            **SCOPE,
        ),
    ),
    "create_episode:least": (
        "proofloop",
        [],
        dict(policy_key=POLICY, verifier_id="v", idempotency_key="e"),
    ),
    "create_episode:most": (
        "proofloop",
        [],
        dict(policy_key=POLICY, verifier_id="v", idempotency_key="e", **SCOPE),
    ),
    "record_execution:least": (
        "proofloop",
        ["d/1"],
        dict(
            attempt_id="a-1",
            status="completed",
            actual_action_key="wait",
            arguments_digest=DIGEST,
        ),
    ),
    "record_execution:most": (
        "proofloop",
        ["d/1"],
        dict(
            attempt_id="a-1",
            status="failed",
            actual_action_key="wait",
            arguments_digest=DIGEST,
            evidence_digest=DIGEST,
            occurred_at="2026-12-09T00:00:00Z",
            idempotency_key="x",
        ),
    ),
    "assess_experience": (
        "proofloop",
        [],
        dict(candidate={"lesson": "x"}, context=CONTEXT, **SCOPE),
    ),
    "experience_context:least": (
        "proofloop",
        [],
        dict(
            memory_collection_id="lessons",
            policy_key=POLICY,
            references=[],
            context=CONTEXT,
        ),
    ),
    "experience_context:most": (
        "proofloop",
        [],
        dict(
            memory_collection_id="lessons",
            policy_key=POLICY,
            references=[],
            context=CONTEXT,
            evidence_collection_id="facts",
            user_id="customer",
            agent_id="memory-agent",
            run_id="run",
        ),
    ),
    "register_context_schema": (
        "proofloop",
        [POLICY],
        dict(context_schema=SCHEMA, **SCOPE),
    ),
    "context_schema:least": ("proofloop", [POLICY], {}),
    "context_schema:most": ("proofloop", [POLICY], dict(SCOPE)),
    "define_metric": (
        "proofloop",
        [],
        dict(
            policy_key=POLICY,
            metric_key="ok",
            name="OK",
            min_value=0,
            max_value=1,
            weight=2,
            **SCOPE,
        ),
    ),
    "setup_policy:least": (
        "proofloop",
        [POLICY],
        dict(context_schema=SCHEMA, actions=ACTIONS),
    ),
    "setup_policy:most": (
        "proofloop",
        [POLICY],
        dict(
            context_schema=SCHEMA,
            actions=ACTIONS,
            configuration={"strategy": "posterior_sampling"},
            value_objective={"success_value": 1, "max_cost": 1, "cost_unit": "usd"},
            **SCOPE,
        ),
    ),
    "learning_report:least": ("proofloop", [POLICY], {}),
    "learning_report:most": ("proofloop", [POLICY], dict(days=30, **SCOPE)),
    "decide_with_advice:advisor": (
        "proofloop",
        [],
        dict(
            policy_key=POLICY,
            candidates=CANDIDATES,
            context=CONTEXT,
            advisor=advisor,
            idempotency_key="d-1",
            view="compact",
            remaining_decisions=3,
            **SCOPE,
        ),
    ),
    "configure_policy": (
        "proofloop",
        [POLICY],
        dict(configuration={"actions": ACTIONS}, expected_revision=2, **SCOPE),
    ),
    "policy_configuration:least": ("proofloop", [POLICY], {}),
    "policy_configuration:most": ("proofloop", [POLICY], dict(SCOPE)),
    "policy_advice:least": ("proofloop", [POLICY], {}),
    "policy_advice:most": (
        "proofloop",
        [POLICY],
        dict(context=CONTEXT, remaining_decisions=3, view="compact", **SCOPE),
    ),
    "action_advice": (
        "proofloop",
        ["restart the ledger"],
        dict(policy_key=POLICY, action_key="restart", context=CONTEXT, **SCOPE),
    ),
    "list_metrics:least": ("proofloop", [], {}),
    "list_metrics:most": ("proofloop", [], dict(policy_key=POLICY, **SCOPE)),
    "policy_insights:least": ("proofloop", [POLICY], {}),
    "policy_insights:most": (
        "proofloop",
        [POLICY],
        dict(
            action_keys=["restart", "wait"], context=CONTEXT, **SCOPE
        ),
    ),
    "evaluate_policy:least": ("proofloop", [POLICY], {}),
    "evaluate_policy:most": ("proofloop", [POLICY], dict(limit=50, **SCOPE)),
    "record_outcome:least": ("proofloop", ["d"], dict(reward=1.0)),
    "record_outcome:most": (
        "proofloop",
        ["d"],
        dict(
            observations=[{"metric_key": "ok", "value": 1}],
            success=True,
            idempotency_key="o",
            expected_outcome_revision=0,
        ),
    ),
    "confirm_capture:least": (
        "proofloop",
        ["d"],
        dict(observation_id="o", idempotency_key="k", success=True, confirmed=True),
    ),
    "confirm_capture:most": (
        "proofloop",
        ["d"],
        dict(
            observation_id="o",
            idempotency_key="k",
            success=False,
            confirmed=True,
            source_system="desk",
            source_event_id="e",
            evidence_digest=DIGEST,
            **SCOPE,
        ),
    ),
    "register": (
        "experiences",
        [],
        dict(
            memory_collection_id="lessons",
            user_id="customer",
            agent_id="memory-agent",
            policy_key=POLICY,
            worker_key_id="key",
            config={"model": "m"},
        ),
    ),
    "search:resource": ("search_resource", ["q"], {}),
    "search:client": ("", ["q"], {}),
    "search_with_proof:resource-least": ("search_resource", ["q"], {}),
    "search_with_proof:resource-most": (
        "search_resource",
        ["q"],
        dict(
            collection_id="collection",
            user_id="customer",
            agent_id="agent",
            run_id="run",
            limit=3,
            fast=True,
            threshold=0.2,
            filters={"a": 1},
            include_profile=True,
            include_superseded=True,
            include_low_confidence=True,
            known_memories=[],
        ),
    ),
    "search_with_proof:client": (
        "",
        ["q"],
        dict(collection_id="collection", user_id="customer", include_superseded=True),
    ),
}

AGENT = {"agent_id": "agent-a"}
RAN = {"executed_action_key": "wait", "override_reason": "the ledger was locked"}
RULES = {"respect_rules_and_corrections": True}
LESSONS = {"evidence_agent_id": "agent-a"}
TALK = {"include_conversations": True}
# method: the new arguments it takes, each sent under its own name
NEW = {
    "decide": {**AGENT, **RULES},
    "decide_with_advice:advisor": AGENT,
    "register_verifier": AGENT,
    "create_episode": AGENT,
    "record_execution": RAN,
    "assess_experience": AGENT,
    "experience_context": LESSONS,
    "register_context_schema": AGENT,
    "context_schema": AGENT,
    "define_metric": AGENT,
    "setup_policy": AGENT,
    "learning_report": AGENT,
    "configure_policy": AGENT,
    "policy_configuration": AGENT,
    "policy_advice": AGENT,
    "list_metrics": AGENT,
    "policy_insights": AGENT,
    "evaluate_policy": AGENT,
    "record_outcome": {**RAN, "note": "cleared the cache, no change; the token had expired"},
    "confirm_capture": AGENT,
    "register": LESSONS,
    "search": TALK,
    "search_with_proof": TALK,
}
PROOFLOOP_WITH_A_USER_AND_NO_AGENT = {
    # /v1/confidence weighs memories, and has no agent's Outcome Memory to read
    "action_advice",
    # agent_id there is the agent whose memories are used; evidence_agent_id is the new one
    "experience_context",
}


def sent(kind, name, extra=None, method=None):
    """Every request `name` sends, as the transport is given it: JSON text, so key order counts."""
    owner, args, kwargs = CALLS[name]
    method = method or name.split(":")[0]
    args, kwargs = copy.deepcopy(args), {**kwargs, **(extra or {})}
    out = []

    def keep(http, path, **payload):
        out.append([http, path, json.dumps(payload)])
        return {"results": []}

    if kind == "sync":
        client = SyncMemoryClient(api_key="k")
        client.request = keep
        target = getattr(client, owner) if owner else client
        if kwargs.get("advisor"):
            kwargs["advisor"] = lambda card: asyncio.run(advisor(card))
        getattr(target, method)(*args, **kwargs)
        client.close()
        return out

    async def run():
        async with MemoryClient(api_key="k") as client:

            async def request(http, path, **payload):
                return keep(http, path, **payload)

            client.request = request
            target = getattr(client, owner) if owner else client
            await getattr(target, method)(*args, **kwargs)

    asyncio.run(run())
    return out


def payload_of(request):
    """(method, path, where the fields are, the fields)"""
    http, path, text = request
    body = json.loads(text)
    ((where, fields),) = body.items()
    return http, path, where, fields


def experience(**scope):
    """(the request class, its arguments), for evidence read in `scope`"""
    from test_experience_request import fixture, refresh

    args = fixture()
    args["expected_scope"] = {**args["expected_scope"], **scope}
    args["response"]["context"]["scope"] = dict(args["expected_scope"])
    refresh(args)
    return ExperienceRequest, args


BOTH = pytest.mark.parametrize("kind", ["async", "sync"])


@BOTH
def test_a_request_without_the_new_arguments_is_byte_for_byte_the_previous_release_s(
    kind,
):
    released = json.loads(FIXTURE.read_text())[kind]
    assert released.keys() == CALLS.keys()
    for name in CALLS:
        before = released[name]
        if name == "evaluate_policy:least":  # 2.12.3 asked for 5,000, which the API refuses (2,000 at most)
            before = [[*before[0][:2], before[0][2].replace('"limit": 5000', '"limit": 500')]]
        assert sent(kind, name) == before, name


@BOTH
@pytest.mark.parametrize("name", list(CALLS))
def test_none_is_the_same_as_leaving_it_out(kind, name):
    new = NEW.get(name, NEW.get(name.split(":")[0], {}))
    nothing = {k: False if v is True else None for k, v in new.items()}
    if name == "register":  # the workflow helper sends what it is given
        return
    assert sent(kind, name, nothing) == sent(kind, name)


@BOTH
@pytest.mark.parametrize("name", list(CALLS))
def test_each_new_argument_is_sent_and_changes_nothing_else(kind, name):
    new = NEW.get(name, NEW.get(name.split(":")[0], {}))
    for given in [{k: v} for k, v in new.items()] + ([new] if len(new) > 1 else []):
        before, after = sent(kind, name), sent(kind, name, given)
        assert len(before) == len(after)
        for old, now in zip(before, after):
            http, path, where, fields = payload_of(now)
            assert (http, path) == tuple(old[:2])
            assert where == ("params" if http == "GET" else "json")
            assert {k: fields.pop(k) for k in given} == given
            assert json.dumps({where: fields}) == old[2]


@pytest.mark.parametrize("resource", [ProofLoopResource, SyncProofLoopResource])
def test_every_outcome_memory_method_with_a_user_has_an_agent(resource):
    for name, method in inspect.getmembers(resource, inspect.isfunction):
        fields = inspect.signature(method).parameters
        if "user_id" in fields and name not in PROOFLOOP_WITH_A_USER_AND_NO_AGENT:
            assert "agent_id" in fields, name


@pytest.mark.parametrize("pair", [(ProofLoopResource, SyncProofLoopResource)])
def test_both_clients_take_the_same_arguments(pair):
    ours, theirs = (
        {
            name: list(inspect.signature(method).parameters)
            for name, method in inspect.getmembers(resource, inspect.isfunction)
            if not name.startswith("_")
        }
        for resource in pair
    )
    assert ours == theirs


CHANGE = "/v1/learning/policies/a%2Fb%3Ac/environment-change"


@BOTH
def test_an_environment_change_is_reported_and_listed(kind):
    def call(method, **kwargs):
        CALLS["_"] = ("proofloop", ["a/b:c"], kwargs)
        try:
            ((http, path, text),) = sent(kind, "_", method=method)
        finally:
            del CALLS["_"]
        return http, path, json.loads(text)

    scope = {**SCOPE, **AGENT}
    for more in ({}, scope, {"context": CONTEXT, "idempotency_key": "e-1", **scope}):
        assert call("report_environment_change", reason="new release", **more) == (
            "POST",
            CHANGE,
            {"json": {"reason": "new release", **more}},
        )
    for more in ({}, {"limit": 5, **scope}):
        assert call("environment_changes", **more) == (
            "GET",
            CHANGE + "s",
            {"params": more},
        )


PAST = "/v1/learning/policies/a%2Fb%3Ac/"


@BOTH
def test_past_decisions_are_taught_counted_and_taken_out(kind):
    def call(method, *args, **kwargs):
        CALLS["_"] = ("proofloop", ["a/b:c", *args], kwargs)
        try:
            ((http, path, text),) = sent(kind, "_", method=method)
        finally:
            del CALLS["_"]
        return http, path, json.loads(text)

    said = {"id": "t-1", "action_key": "wait", "context": CONTEXT, "success": True}
    day = "2026-11-02T09:30:00+00:00"
    given = [
        {**said, "decided_at": datetime.fromisoformat(day)},
        {**said, "decided_at": day},
    ]
    for scope in ({}, {**SCOPE, **AGENT}):
        assert call("add_past_decisions", given, **scope) == (
            "POST",
            PAST + "past-decisions",
            {"json": {"decisions": [{**said, "decided_at": day}] * 2, **scope}},
        )
        for method, http, path in (
            ("past_decisions", "GET", "past-decisions"),
            ("delete_past_decisions", "DELETE", "past-decisions"),
            ("policy_lessons", "GET", "lessons"),
            ("policy_text_kinds", "GET", "text-kinds"),
        ):
            assert call(method, **scope) == (http, PAST + path, {"params": scope})
    assert isinstance(given[0]["decided_at"], datetime)  # the caller's own is not changed


@BOTH
def test_a_reply_is_sent_to_be_read_as_the_decision_s_outcome(kind):
    def call(*args, **kwargs):
        CALLS["_"] = ("proofloop", list(args), kwargs)
        try:
            ((http, path, text),) = sent(kind, "_", method="read_reply")
        finally:
            del CALLS["_"]
        return http, path, json.loads(text)

    for more in ({}, {"observed_at": "2026-12-12T09:00:00Z", "idempotency_key": "r-1"}):
        assert call("d/1", "That fixed it, thanks!", **more) == (
            "POST",
            "/v1/learning/decisions/d%2F1/replies",
            {"json": {"text": "That fixed it, thanks!", **more}},
        )


@BOTH
@pytest.mark.parametrize("agent", ["a" * 256, 7])
def test_an_agent_the_api_would_refuse_is_refused_before_anything_is_sent(
    kind, agent
):
    with pytest.raises(ValueError, match="agent_id"):
        sent(kind, "decide_with_advice:advisor", {"agent_id": agent})


@BOTH
def test_the_action_that_ran_can_stand_for_the_action_of_an_execution(kind):
    ((_, _, text),) = sent(
        kind,
        "record_execution:least",
        {"actual_action_key": None, "executed_action_key": "wait"},
    )
    body = json.loads(text)["json"]
    assert body["executed_action_key"] == "wait" and "actual_action_key" not in body
    with pytest.raises(TypeError, match="actual_action_key"):
        sent(kind, "record_execution:least", {"actual_action_key": None})


@BOTH
def test_a_batch_sends_each_item_s_new_fields(kind):
    decision = {
        "policy_key": POLICY,
        "candidates": CANDIDATES,
        "idempotency_key": "d-1",
        **AGENT,
        **RULES,
    }
    report = {"decision_id": "d", "idempotency_key": "o", "outcome": {**RAN}}
    for method, items in (
        ("decide_batch", [decision, {**decision, "agent_id": "agent-b"}]),
        ("record_outcomes_batch", [report]),
    ):
        owner, _, kwargs = CALLS[method]
        CALLS["_"] = (owner, [items], {})
        try:
            ((_, _, text),) = sent(kind, "_", method=method)
        finally:
            del CALLS["_"]
        assert json.loads(text)["json"]["items"] == items


# -- what is signed: the scope a lesson's evidence came from is inside every digest

CONTEXT_DIGEST = "cc59fc85fa10219f5a4d07b38d348a292143f533c80f193201c6ed2c0fa77b6e"


def test_the_evidence_s_agent_is_inside_what_a_lesson_request_binds():
    build = experience
    request, plain = build()
    digest = plain["response"]["context_digest"]
    assert request(**plain).evidence_manifest()["tools"][0]["digest"] == (
        "sha256:" + digest
    )
    _, scoped = build(evidence_agent_id="agent-a")
    assert scoped["response"]["context_digest"] != digest
    bound, unbound = request(**scoped), request(**plain)
    assert bound.evidence_manifest() != unbound.evidence_manifest()
    for expected, answered in (
        (plain, scoped),  # an agent's evidence, not asked for
        (scoped, plain),  # asked for, and not what came back
        (build(evidence_agent_id="agent-b")[1], scoped),
    ):
        with pytest.raises(ValueError, match="scope mismatch"):
            request(**{**answered, "expected_scope": expected["expected_scope"]})


def test_a_lesson_request_without_an_agent_binds_what_it_did():
    assert experience()[1]["response"]["context_digest"] == CONTEXT_DIGEST


if __name__ == "__main__" and sys.argv[1:] == ["record"]:
    FIXTURE.write_text(
        json.dumps(
            {
                kind: {name: sent(kind, name) for name in CALLS}
                for kind in ("async", "sync")
            },
            indent=1,
        )
        + "\n"
    )
