"""How request fields are put on the wire."""


def given(**fields):
    """The optional fields that were given: one left out is not sent at all, so a
    request without it is what it was before the field existed."""
    return {key: value for key, value in fields.items() if value is not None}
