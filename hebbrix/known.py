"""Search without being sent again what you already hold.

``POST /v1/search`` takes ``known_memories``: the memories the caller already
holds, each with the version it holds (the memory's ETag; every memory row of a
search that sends the field carries it in ``etag``). The page is decided
exactly as without the field. Then the rows held at the version shown leave
``results`` for ``known_unchanged`` (id, rank, score, evidence role: your copy
is the content), the rows returned say ``known_status`` (``new``, ``changed``:
replace your copy, or ``same``: a history row you hold), and held memories that
are no longer current are listed in ``known_outdated``. ``answer_status``,
``evidence_ids`` and the rest still count the held rows as evidence.

``KnownMemories`` keeps that set for you:

    held = KnownMemories()
    for step in task:
        response = await client.search_with_proof(step.question, known_memories=held)
        held.update(response)          # new and changed rows in, outdated ones out
        decision = should_answer(response)
        if decision:
            context = answer_context(response, decision, known=held)

Name only what your model has already read: ``held.request(seen)`` sends the
held memories whose text is in the model's context, so every other row comes
back in full (targeted selection). A held row the model has never read can
still come back as evidence in ``known_unchanged`` (you hold it, say, from a
search that returned it as context): ``answer_context(..., known=held)``
renders it from your copy, so the model reads it the first time it is evidence.

Send an empty set (``known_memories=[]`` or a new ``KnownMemories()``) on the
first search to receive each row's ``etag``. Servers that do not apply the field
return every row as before, without ``etag``; ``update`` then keeps nothing.
"""

from copy import deepcopy
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Union

# The most memories one search may list as held (the server refuses more).
KNOWN_MEMORIES_MAX = 500


def _text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value.strip() else None


def _current(row: Mapping[str, Any]) -> bool:
    """A row the server shows as current (the rows it takes off a page when
    held): not ended, replaced or otherwise history."""

    return row.get("is_current") is not False and row.get("revision_status") in (
        None,
        "current",
    )


class KnownMemories:
    """The memories you hold, each at the version (ETag) you hold, with your
    copy of each: pass it as ``known_memories`` to ``search`` /
    ``search_with_proof`` and call ``update`` with every response.

    ``request()`` sends at most ``limit`` entries (500, the server's maximum),
    the most recently returned or confirmed first to be kept; the others stay
    here and a search returns them in full if they are on its page.
    """

    def __init__(
        self,
        entries: Optional[Union[Mapping[str, str], Iterable[Mapping[str, Any]]]] = None,
        *,
        limit: int = KNOWN_MEMORIES_MAX,
    ) -> None:
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not 0 < limit <= KNOWN_MEMORIES_MAX
        ):
            raise ValueError(f"limit must be between 1 and {KNOWN_MEMORIES_MAX}")
        self.limit = limit
        # memory_id -> (etag, your copy or None); insertion order is recency.
        self._held: Dict[str, Any] = {}
        if isinstance(entries, Mapping):
            for memory_id, etag in entries.items():
                self.add(memory_id, etag)
        else:
            for entry in entries or ():
                if not isinstance(entry, Mapping):
                    raise ValueError("each entry must have memory_id and etag")
                self.add(entry.get("memory_id"), entry.get("etag"))

    def add(
        self,
        memory_id: str,
        etag: str,
        row: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Hold ``memory_id`` at ``etag`` (e.g. a ``GET /v1/memories/{id}``
        response's ETag header), with your copy of it when you have one."""

        memory_id, etag = _text(memory_id), _text(etag)
        if memory_id is None or etag is None:
            raise ValueError("memory_id and etag must be non-empty strings")
        self._held.pop(memory_id, None)
        self._held[memory_id] = (etag, deepcopy(dict(row)) if row is not None else None)

    def discard(self, memory_id: str) -> None:
        """Stop holding ``memory_id``."""

        self._held.pop(memory_id, None)

    def etag(self, memory_id: str) -> Optional[str]:
        """The version held of ``memory_id``, or None."""

        held = self._held.get(memory_id)
        return held[0] if held else None

    def get(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """Your copy of ``memory_id`` (the search row it was returned in), or
        None when it is not held or was added without one."""

        held = self._held.get(memory_id)
        return deepcopy(held[1]) if held and held[1] is not None else None

    def __contains__(self, memory_id: object) -> bool:
        return memory_id in self._held

    def __len__(self) -> int:
        return len(self._held)

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._held))

    def _touch(self, memory_id: str) -> None:
        held = self._held.pop(memory_id, None)
        if held is not None:
            self._held[memory_id] = held

    def update(self, response: Optional[Mapping[str, Any]]) -> Dict[str, Optional[str]]:
        """Apply a search response: hold every current memory row returned at
        the ``etag`` it shows (``new`` and ``changed`` rows replace what you
        held), keep the rows in ``known_unchanged`` (still current at the
        version you hold), and stop holding each memory in ``known_outdated``
        and each held memory returned as history (a history row is always
        returned in full, so it is never held).

        Returns the memories dropped, each mapped to the current memory its
        line of versions ends in (``current_memory_id``: itself when it was
        edited and is still current), or None when there is none or the
        response does not say. Read those with ``GET /v1/memories/{id}`` if
        you need them before a search returns them. Rows without an ``etag``
        (document passages, or a server that did not apply
        ``known_memories``) are not held.
        """

        dropped: Dict[str, Optional[str]] = {}
        if not isinstance(response, Mapping):
            return dropped
        rows = response.get("results")
        for row in rows if isinstance(rows, list) else ():
            if not isinstance(row, Mapping):
                continue
            memory_id = _text(row.get("memory_id") or row.get("id"))
            etag = _text(row.get("etag"))
            if memory_id is None or etag is None:
                continue
            if _current(row):
                self.add(memory_id, etag, row)
            elif memory_id in self._held:
                # Returned as history: what you hold is no longer current. A
                # history row is always returned in full, so it is not held.
                self._held.pop(memory_id)
                dropped[memory_id] = None
        unchanged = response.get("known_unchanged")
        for entry in unchanged if isinstance(unchanged, list) else ():
            if isinstance(entry, Mapping) and _text(entry.get("memory_id")):
                self._touch(entry["memory_id"])
        outdated = response.get("known_outdated")
        for entry in outdated if isinstance(outdated, list) else ():
            if not isinstance(entry, Mapping):
                continue
            memory_id = _text(entry.get("memory_id"))
            if memory_id is None:
                continue
            self._held.pop(memory_id, None)
            dropped[memory_id] = _text(entry.get("current_memory_id"))
        return dropped

    def request(
        self, memory_ids: Optional[Iterable[str]] = None
    ) -> List[Dict[str, str]]:
        """The ``known_memories`` list to send: the ``limit`` most recently
        returned or confirmed memories, each with the version held.

        ``memory_ids`` selects which held memories to name (targeted
        selection): typically the ones whose text your model already has in
        this conversation, so the search returns every other row in full. Ids
        you do not hold are skipped; the most recent ``limit`` are kept."""

        held = list(self._held.items())
        if memory_ids is not None:
            if isinstance(memory_ids, (str, bytes)):
                raise ValueError("memory_ids must be a collection of ids, not one string")
            wanted = set(memory_ids)
            held = [(memory_id, h) for memory_id, h in held if memory_id in wanted]
        recent = held[-self.limit :]
        return [{"memory_id": memory_id, "etag": h[0]} for memory_id, h in recent]


KnownMemoriesInput = Union[
    KnownMemories, Mapping[str, str], Iterable[Mapping[str, Any]]
]


def known_memories_payload(known_memories: KnownMemoriesInput) -> List[Dict[str, str]]:
    """The wire form of ``known_memories``: a ``KnownMemories``, a mapping of
    memory id to ETag, or ``{"memory_id", "etag"}`` entries. Raises
    ``ValueError`` for an entry without both strings, an id listed twice or more
    than 500 entries (the server refuses each)."""

    if isinstance(known_memories, KnownMemories):
        return known_memories.request()
    if isinstance(known_memories, (str, bytes)):
        raise ValueError("known_memories must be a list of {memory_id, etag}")
    if isinstance(known_memories, Mapping):
        entries: Iterable[Any] = (
            {"memory_id": memory_id, "etag": etag}
            for memory_id, etag in known_memories.items()
        )
    else:
        entries = known_memories
    payload: List[Dict[str, str]] = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("each known_memories entry must have memory_id and etag")
        memory_id, etag = _text(entry.get("memory_id")), _text(entry.get("etag"))
        if memory_id is None or etag is None:
            raise ValueError(
                "each known_memories entry must have memory_id and etag strings"
            )
        if memory_id in seen:
            raise ValueError(f"known_memories lists {memory_id!r} more than once")
        seen.add(memory_id)
        payload.append({"memory_id": memory_id, "etag": etag})
    if len(payload) > KNOWN_MEMORIES_MAX:
        raise ValueError(
            f"known_memories may list at most {KNOWN_MEMORIES_MAX} memories"
        )
    return payload
