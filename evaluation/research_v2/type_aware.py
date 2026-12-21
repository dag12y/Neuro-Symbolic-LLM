"""Suggest in-scope alternatives from the validator's actual normalized arguments."""


def type_hints(catalog, failure):
    if not failure:
        return []
    if "unknown" in failure:
        return [
            {
                "path": failure["path"],
                "unsupported": failure["unknown"],
                "declared_types": sorted(catalog.types),
                "check": "Use only a source-supported catalog type. Types are distinct from predicates.",
            }
        ]
    a, scope, path = failure["assertion"], failure["scope"], failure["path"]
    specs = catalog.relations[a.predicate].arguments
    if [x.name for x in specs] != [x.role for x in a.arguments]:
        return []
    result = []
    for index, (spec, arg) in enumerate(zip(specs, a.arguments, strict=True)):
        actual = scope[arg.entity_id]
        if actual in spec.allowed_types:
            continue
        result.append(
            {
                "path": f"{path}.arguments[{index}]",
                "predicate": a.predicate,
                "role": spec.name,
                "expected": list(spec.allowed_types),
                "actual": actual,
                "reference": arg.entity_id,
                "compatible": {
                    k: t for k, t in sorted(scope.items()) if t in spec.allowed_types
                },
                "evidence": [q.text for q in a.evidence[:1]],
                "check": "Consider in-scope IDs only if supported by the source. Type compatibility alone never justifies changing a participant or its type.",
            }
        )
    return result
