"""How request fields are put on the wire."""


def given(**fields):
    """The optional fields that were given: one left out is not sent at all, so a
    request without it is what it was before the field existed."""
    return {key: value for key, value in fields.items() if value is not None}


def with_times(decisions):
    """Decisions as JSON takes them: a ``decided_at`` that is a datetime, in ISO 8601."""
    out = []
    for decision in decisions:
        at = decision.get("decided_at")
        out.append(
            {**decision, "decided_at": at.isoformat()}
            if hasattr(at, "isoformat")
            else decision
        )
    return out
