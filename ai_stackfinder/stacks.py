"""Whole-stack comparisons and a common acceptance check for alternative solvers."""

from itertools import combinations


def version_rule(spec):
    if spec is None:
        return None
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Expected Python version specifier")
    from packaging.specifiers import SpecifierSet

    return SpecifierSet(spec)


def version_status(card, rule):
    if rule is None:
        return None
    if card.get("ecosystem") != "pypi" or not card.get("version"):
        return "version_unknown"
    from packaging.version import InvalidVersion, Version

    try:
        version = Version(card["version"])
    except InvalidVersion:
        return "version_unknown"
    return "version" if version not in rule else None


def costs_for(unique, scenario):
    """Integer minor units. Never infer zero infrastructure cost from a free license."""
    if scenario is None:
        return None
    if not isinstance(scenario, dict) or set(scenario) != {"currency", "months", "variants"}:
        raise ValueError("Provide currency, months and variants")
    currency, months, rates = scenario["currency"], scenario["months"], scenario["variants"]
    if (
        not isinstance(currency, str)
        or not currency.strip()
        or type(months) is not int
        or months <= 0
        or not isinstance(rates, dict)
    ):
        raise ValueError("Invalid cost assumptions")
    for rate in rates.values():
        if (
            not isinstance(rate, dict)
            or set(rate) != {"setup", "monthly"}
            or any(type(n) is not int or n < 0 for n in rate.values())
        ):
            raise ValueError("Expected nonnegative setup and monthly costs in minor units")
    missing = sorted(unique.keys() - rates.keys())
    total = sum(rates[k]["setup"] + months * rates[k]["monthly"] for k in unique if k in rates)
    return {
        "currency": currency,
        "months": months,
        "minor_units": None if missing or not unique else total,
        "missing": missing,
        "inputs": {k: rates[k] for k in unique if k in rates},
    }


def summary(chosen, existing, scenario):
    unique = {c["id"]: c for c in chosen.values()}
    introduced = sorted(unique.keys() - set(existing))
    unknown_ram = any(not c.get("ram_mb") for c in unique.values())
    pairs = []
    for a, b in combinations(unique.values(), 2):
        links = [
            link
            for x, y in ((a, b), (b, a))
            for link in x.get("relations", [])
            if link["target"] == y["id"] and link["kind"] in {"tested", "declared", "co_use"}
        ]
        verified = any(
            link["kind"] == "tested"
            and link.get("test")
            and x.get("version")
            and y.get("version")
            and link.get("version") == x["version"]
            and link.get("target_version") == y["version"]
            for x, y in ((a, b), (b, a))
            for link in x.get("relations", [])
            if link["target"] == y["id"]
        )
        pairs.append({"variants": [a["id"], b["id"]], "evidence": links, "verified": verified})
    return {
        "selection": {r: c["id"] for r, c in chosen.items()},
        "introduced": introduced,
        "ram_mb": None if unknown_ram else sum(c["ram_mb"] for c in unique.values()),
        "software_fees": 0,
        "total_cost": costs_for(unique, scenario),
        "assumptions": [c["evidence"]["conditions"] for c in unique.values()],
        "checks": [c.get("smoke_test") or c["evidence"]["limitations"] for c in unique.values()],
        "pairs": pairs,
    }


def compare(options, selected, req, existing, limit, scenario):
    from .planner import assemble

    if not isinstance(existing, list) or any(not isinstance(i, str) or not i for i in existing):
        raise ValueError("existing must be an array of IDs")
    current = summary(selected, existing, scenario)
    installed = {role: [c for c in cards if c["id"] in existing] for role, cards in options.items()}
    reused, limited = assemble(installed, req.ram_mb)
    validate_selection(installed, reused, req)
    alternatives = []
    for role, card in selected.items():
        others = options | {role: [c for c in options[role] if c["id"] != card["id"]]}
        result, partial = assemble(others, req.ram_mb)
        limited |= partial
        if result.keys() != selected.keys():
            continue
        validate_selection(others, result, req)
        alternative = summary(result, existing, scenario)
        if alternative not in alternatives:
            alternatives.append(alternative)
        if len(alternatives) >= limit:
            break
    return {
        "current": current,
        "alternatives": alternatives,
        "reuse_only": summary(reused, existing, scenario),
        "limited": limited,
    }


def validate_selection(options, selected, req):
    from .planner import assess, compatible

    accepted = {}
    for role, card in selected.items():
        if (
            card not in options.get(role, [])
            or any(assess(card, req))
            or not compatible(card, accepted, req.ram_mb)
        ):
            raise ValueError("Invalid solution")
        accepted[role] = card
    return accepted


def cp_sat(options, req):
    """Experimental comparison only. Maximize coverage before retrieval preference."""
    from ortools.sat.python import cp_model

    model = cp_model.CpModel()
    cards = {c["id"]: c for pool in options.values() for c in pool}
    used = {k: model.new_bool_var(k) for k in cards}
    by_id = {k: [] for k in cards}
    variables = {}
    penalties = []
    for role, pool in options.items():
        row = []
        for i, c in enumerate(pool):
            key = c["id"]
            x = model.new_bool_var(f"{role}/{i}")
            variables[role, key] = x
            by_id[key].append(x)
            row.append(x)
            penalties.append(i * x)
        model.add_at_most_one(row)
    for key, c in cards.items():
        model.add_max_equality(used[key], by_id[key])
        for conflict in c.get("conflicts", []):
            if conflict in used:
                model.add(used[key] + used[conflict] <= 1)
    if req.ram_mb is not None:
        model.add(sum(c["ram_mb"] * used[k] for k, c in cards.items()) <= req.ram_mb)
    model.maximize((len(variables) + 1) * sum(variables.values()) - sum(penalties))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 5
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError("Solver failed to produce a feasible plan")
    selected = {r: cards[k] for (r, k), x in variables.items() if solver.value(x)}
    return validate_selection(options, selected, req)
