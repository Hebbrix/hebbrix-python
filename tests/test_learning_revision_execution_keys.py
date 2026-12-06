"""2026-12-05 customer report, items 13-15: the SDK sends an execution's idempotency key and an outcome's expected
revision, and leaves both out when not given; a decision that chose no action (chosen_action_key null) is returned
as the API sent it."""

from unittest.mock import AsyncMock, Mock

import pytest
from hebbrix.resources import ProofLoopResource
from hebbrix.sync_client import SyncProofLoopResource

EXECUTION = dict(attempt_id="a1", status="completed", actual_action_key="retry", arguments_digest="ab" * 32)


def _resource(kind):
    client = Mock()
    client.post = Mock(return_value={}) if kind == "sync" else AsyncMock(return_value={})
    return client, (SyncProofLoopResource if kind == "sync" else ProofLoopResource)(client)


async def _call(kind, method, *args, **kwargs):
    out = method(*args, **kwargs)
    return out if kind == "sync" else await out


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sync", "async"])
async def test_execution_idempotency_key_is_sent_only_when_given(kind):
    client, res = _resource(kind)
    await _call(kind, res.record_execution, "d1", **EXECUTION, idempotency_key="k1")
    assert client.post.call_args.kwargs["json"]["idempotency_key"] == "k1"
    await _call(kind, res.record_execution, "d1", **EXECUTION)
    assert "idempotency_key" not in client.post.call_args.kwargs["json"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sync", "async"])
async def test_expected_outcome_revision_is_sent_only_when_given(kind):
    client, res = _resource(kind)
    await _call(kind, res.record_outcome, "d1", success=False, expected_outcome_revision=1)
    assert client.post.call_args.kwargs["json"]["expected_outcome_revision"] == 1
    await _call(kind, res.record_outcome, "d1", success=True)
    assert "expected_outcome_revision" not in client.post.call_args.kwargs["json"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["sync", "async"])
async def test_a_decision_without_an_authorized_action_is_returned_as_sent(kind):
    client, res = _resource(kind)
    sent = {"decision_id": "d1", "chosen_action_key": None, "recommended_action_key": "collections",
            "decision_status": "no_authorized_action", "action_probability": None, "behavior_probabilities": {}}
    client.post.return_value = sent
    got = await _call(kind, res.decide, policy_key="p", candidates=[{"action_key": "collections"}])
    assert got == sent and got["chosen_action_key"] is None
