"""Detect exact returns to any failed candidate within one document."""

import json


def first_match(history, candidate, attempt):
    key = json.dumps(
        candidate, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return history.setdefault(key, attempt)
