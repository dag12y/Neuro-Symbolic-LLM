"""Describe the active catalog signature without selecting participants."""

from collections import Counter


def role_hints(catalog, failure):
    if not failure or "assertion" not in failure:
        return []
    assertion = failure["assertion"]
    spec = catalog.relations[assertion.predicate]
    roles = [x.name for x in spec.arguments]
    supplied = [x.role for x in assertion.arguments]
    if roles == supplied:
        return []
    frequency = Counter(supplied)
    return [
        {
            "path": failure["path"] + ".arguments",
            "predicate": assertion.predicate,
            "arity": spec.arity,
            "required_in_order": roles,
            "optional": [],
            "supplied": supplied,
            "missing": [r for r in roles if r not in supplied],
            "invalid": sorted(set(supplied) - set(roles)),
            "duplicated": [r for r in frequency if frequency[r] > 1],
            "allowed": {x.name: list(x.allowed_types) for x in spec.arguments},
            "check": "Check each named participant against the source and local scope. Preserve supported claims. Never infer a binding from position alone.",
        }
    ]
