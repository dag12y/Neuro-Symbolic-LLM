"""Restore only unique source spans under narrow, reversible spelling differences."""

import re
import unicodedata
from copy import deepcopy

PUNCT = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "‐": "-", "‑": "-"})


def aligned(text):
    # Keep source boundaries for composed characters and horizontal space runs.
    chars: list[str] = []
    offsets = {}
    for m in re.finditer(r"[ \t\u00a0]+|[^ \t\u00a0][\u0300-\u036f]*", text):
        offsets[len(chars)] = m.start()
        value = m.group()
        chars.extend(
            " "
            if value.isspace() and value[0] in " \t\u00a0"
            else unicodedata.normalize("NFC", value).translate(PUNCT)
        )
    offsets[len(chars)] = len(text)
    return "".join(chars), offsets


def restore(source, quote):
    text = quote.get("text")
    index = quote.get("occurrence", 0)
    if (
        not isinstance(text, str)
        or not text.strip()
        or not isinstance(index, int)
        or isinstance(index, bool)
        or index < 0
        or set(quote) - {"text", "occurrence"}
    ):
        return None
    normalized, offset = aligned(source)
    needle, _ = aligned(text)
    pos = normalized.find(needle)
    if pos < 0 or normalized.find(needle, pos + 1) >= 0:
        return None
    end = pos + len(needle)
    if pos not in offset or end not in offset:
        return None
    start, stop = offset[pos], offset[end]
    if (start and source[start - 1].isalnum() and source[start].isalnum()) or (
        stop < len(source) and source[stop - 1].isalnum() and source[stop].isalnum()
    ):
        return None
    exact = source[start:stop]
    if (
        (text == exact and not index)
        or source.find(exact) != start
        or source.find(exact, start + 1) >= 0
    ):
        return None
    return {
        "original": dict(quote),
        "replacement": {"text": exact, "occurrence": 0},
        "span": [start, stop],
        "transformation": (
            "unique occurrence"
            if text == exact
            else "NFC, horizontal whitespace or typographic equivalent"
        ),
        "reason": "unique contiguous equivalent in original source",
    }


def repair(payload, source, errors):
    result = deepcopy(payload)
    edits = []
    for error in errors:
        match = re.match(
            r"^([\w.\[\]]+)(?: \([^\n]*?\))?: Quote .* occurrence \d+ is not in the source",
            error,
        )
        if not match:
            continue
        path = match[1]
        if not re.search(r"\.(mention|evidence\[\d+\])$", path):
            continue
        node = result
        for part in re.findall(r"\w+", path):
            if isinstance(node, dict):
                node = node.get(part)
            elif isinstance(node, list) and part.isdecimal() and int(part) < len(node):
                node = node[int(part)]
            else:
                node = None
                break
        if isinstance(node, dict) and (change := restore(source, node)):
            node.update(change["replacement"])
            edits.append({"path": path, **change})
    return result, edits
