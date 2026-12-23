"""Decode Sidearm / WMT ``__NUXT_DATA__`` payloads into player dictionaries."""

from __future__ import annotations

import json
from typing import Any

from bs4 import BeautifulSoup

_WRAPPERS = {
    "ShallowReactive",
    "Reactive",
    "ShallowRef",
    "Ref",
    "EmptyRef",
    "EmptyShallowRef",
}


def load_nuxt_payload(html: str) -> list[Any] | None:
    """Return the Nuxt payload array, or None when the page has none."""
    soup = BeautifulSoup(html, "lxml")
    node = soup.find(id="__NUXT_DATA__")
    if node is None:
        return None
    raw = node.string or node.get_text()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, list) else None


def deref(data: list[Any], index: Any, memo: dict[int, Any] | None = None) -> Any:
    """Resolve one Nuxt/devalue index. Integers that are payload values stay integers."""
    if memo is None:
        memo = {}
    if index == -1 or index is None:
        return None
    if not isinstance(index, int) or index < 0 or index >= len(data):
        return index
    if index in memo:
        return memo[index]
    value = data[index]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        memo[index] = out
        for key, child in value.items():
            out[key] = deref(data, child, memo) if isinstance(child, int) else child
        return out
    if isinstance(value, list):
        if value and isinstance(value[0], str) and value[0] in _WRAPPERS and len(value) >= 2:
            return deref(data, value[1], memo)
        out_list: list[Any] = []
        memo[index] = out_list
        for child in value:
            out_list.append(deref(data, child, memo) if isinstance(child, int) else child)
        return out_list
    memo[index] = value
    return value


def _flatten_player(record: dict[str, Any]) -> dict[str, Any]:
    """Copy nested WMT ``player`` fields onto the roster record without overwriting roster values."""
    nested = record.get("player")
    if not isinstance(nested, dict):
        return record
    merged = dict(nested)
    for key, value in record.items():
        if value is not None:
            merged[key] = value
    return merged


def _players_from_lists(data: list[Any]) -> list[dict[str, Any]]:
    """Read the roster players list from resolved Nuxt data or pinia state."""
    root = deref(data, 0)
    if not isinstance(root, dict):
        return []
    found: list[dict[str, Any]] = []
    payload = root.get("data")
    if isinstance(payload, dict):
        for key, value in payload.items():
            if "players-list" in str(key) and isinstance(value, list):
                found.extend(item for item in value if isinstance(item, dict))
    # Sidearm next-gen stores the active roster under a block with players/coaches.
    if not found:
        for index, item in enumerate(data):
            if isinstance(item, dict) and "players" in item and "coaches" in item:
                block = deref(data, index)
                roster_players = block.get("players") if isinstance(block, dict) else None
                if isinstance(roster_players, list):
                    found.extend(item for item in roster_players if isinstance(item, dict))
                break
    return [_flatten_player(item) for item in found]


def extract_nuxt_players(html: str) -> list[dict[str, Any]]:
    """Return resolved player dicts from a Nuxt roster payload."""
    data = load_nuxt_payload(html)
    if not data:
        return []
    listed = _players_from_lists(data)
    source = listed
    if len(source) < 5:
        source = []
        for index, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            sidearm = "firstName" in item and "lastName" in item and "jerseyNumber" in item
            wmt = "first_name" in item and "last_name" in item and "jersey_number" in item
            if not (sidearm or wmt):
                continue
            resolved = deref(data, index)
            if isinstance(resolved, dict):
                source.append(_flatten_player(resolved))
    players: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for resolved in source:
        first = str(resolved.get("firstName") or resolved.get("first_name") or "").strip()
        last = str(resolved.get("lastName") or resolved.get("last_name") or "").strip()
        full = str(resolved.get("full_name") or resolved.get("fullName") or "").strip()
        if not first and not last and not full:
            continue
        key = ((first or full).casefold(), last.casefold())
        if key in seen:
            continue
        seen.add(key)
        players.append(resolved)
    return players

