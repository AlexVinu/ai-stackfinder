"""Read-only assessment of supplied shortlists. Never execute evidence or test descriptions."""

import math
from collections import Counter
from itertools import product

from .catalog import check_query
from .guidance import assess_roles, names
from .planner import Requirements, compatible, plan
from .stacks import summary, validate_selection

LIMIT = 20_000
UNKNOWN = "insufficient_data"
NO = "contradicted"
YES = "confirmed"


def measurements(criteria, roles, pools):
    if not isinstance(criteria, list) or len(criteria) > 8:
        raise ValueError("Provide up to eight ordered measurements")
    for item in criteria:
        if not isinstance(item, dict) or set(item) != {"role", "label", "direction", "values"}:
            raise ValueError("Expected role, label, direction, values")
        role = item["role"]
        check_query(role, 1)
        check_query(item["label"], 1)
        if role not in roles or item["direction"] not in ("min", "max"):
            raise ValueError("Invalid measurement target")
        values = item["values"]
        if not isinstance(values, dict) or values.keys() - set(roles[role]["ids"]):
            raise ValueError("Unexpected measured ID")
        if any(c["id"] not in values for c in pools[role]):
            raise ValueError("Missing comparable measurement")
        if any(type(x) not in (int, float) or not -1e100 <= x <= 1e100 for x in values.values()):
            raise ValueError("Use finite measurements")


def optimize(
    catalog,
    roles,
    requirements=None,
    existing=None,
    only_existing=False,
    criteria=None,
    limit=3,
    *,
    verdicts=None,
):
    if type(limit) is not int or not 1 <= limit <= 10 or type(only_existing) is not bool:
        raise ValueError("Expected limit 1..10 and boolean only_existing")
    if verdicts is None:
        verdicts = assess_roles(catalog, roles, requirements)["roles"]
        if any(not spec["ids"] for spec in roles.values()):
            raise ValueError("Provide nonempty shortlists")
    req = Requirements.parse({} if requirements is None else requirements)
    known = names([] if existing is None else existing, 500)
    criteria = [] if criteria is None else criteria
    pools = {}
    excluded = {}
    wants = {}
    for role, details in verdicts.items():
        pools[role] = []
        excluded[role] = {}
        wants[role] = names(roles[role].get("wants", []))
        for key, row in sorted(details["checks"].items()):
            if key not in catalog.cards:
                excluded[role][key] = {"blocked": ["unknown_id"]}
                continue
            flags = {k: list(row[k]) for k in ("blocked", "owner_review", "unconfirmed_features")}
            if only_existing and key not in known:
                flags["blocked"].append("not_in_existing")
            if any(flags.values()):
                excluded[role][key] = flags
            else:
                pools[role].append(catalog.cards[key])
    measurements(criteria, roles, pools)
    count = math.prod(map(len, pools.values()))
    if count > LIMIT:
        raise ValueError("More than 20000 combinations. Narrow the shortlists")
    failures = Counter()
    ranked = []
    for group in product(*pools.values()):
        selected = {}
        for role, card in zip(pools, group, strict=True):
            if not compatible(card, selected, req.ram_mb):
                failures["conflict_or_total_ram"] += 1
                break
            selected[role] = card
        else:
            ids = {c["id"] for c in group}
            missing = {
                role: sorted(wants[role] - set(c.get("features", [])))
                for role, c in selected.items()
            }
            values = [item["values"][selected[item["role"]]["id"]] for item in criteria]
            cost = [
                value if item["direction"] == "min" else -value
                for value, item in zip(values, criteria, strict=True)
            ]
            score = (*cost, sum(map(len, missing.values())), len(ids - known), len(ids))
            ranked.append((score, selected, values, missing))
    ranked.sort(key=lambda item: item[0])
    results = []
    for score, selection, values, missing in ranked[:limit]:
        validate_selection(pools, selection, req)
        results.append(
            {
                **summary(selection, known, None),
                "components": {
                    c["id"]: {k: c.get(k) for k in ("name", "license", "version")}
                    for c in selection.values()
                },
                "measured": values,
                "unmet_wants": missing,
                "tied_for_best": score == ranked[0][0],
                "evidence": {c["id"]: c["evidence"] for c in selection.values()},
            }
        )
    return {
        "scope": "provided_shortlists_only",
        "ranking": [{k: item[k] for k in ("role", "label", "direction")} for item in criteria],
        "tie_breakers": ["unmet_wants", "new_ids", "distinct_ids"],
        "measurement_source": "caller" if criteria else None,
        "excluded": excluded,
        "missing": [k for k, pool in pools.items() if not pool],
        "combinations": count,
        "feasible": len(ranked),
        "rejected_sets": dict(failures),
        "best_count": sum(item[0] == ranked[0][0] for item in ranked),
        "results": results,
    }


def evidence(card):
    proof = card.get("evidence") or {}
    return {
        "source": card.get("url") or proof.get("source"),
        "version": card.get("version"),
        "checked": proof.get("checked"),
    }


def describe(card, spec, req, flags):
    blocked = flags["blocked"]
    review = flags["owner_review"]
    facts = {}

    def fact(key, value, status, reference=None):
        facts[key] = {"requested": value, "status": status, **(reference or evidence(card))}

    def status(failure, unknown):
        if not card:
            return UNKNOWN
        return NO if failure in blocked else UNKNOWN if unknown in review else YES

    for field, fail, unknown in [
        ("offline", "network", "offline_unknown"),
        ("license", "license", "license_unknown"),
        ("platform", "platform", "platform_unknown"),
        ("ram_mb", "ram", "ram_unknown"),
    ]:
        value = getattr(req, field)
        if value is not None and value is not False:
            fact(field, value, status(fail, unknown))
    if req.exclude:
        fact(
            "exclude",
            list(req.exclude),
            NO if card.get("id") in req.exclude else YES if card else UNKNOWN,
            {"source": "request", "version": None, "checked": None},
        )
    if "python_version" in spec:
        fact("python_version", spec["python_version"], status("version", "version_unknown"))
    if "kind" in spec:
        profile = card.get("classification", {})
        kind = card.get("kind")
        state = (
            YES
            if kind == spec["kind"]
            else UNKNOWN
            if kind in (None, "product", "tool", "project")
            else NO
        )
        fact(
            "kind",
            spec["kind"],
            state,
            {
                "source": profile.get("url", card.get("url")),
                "checked": profile.get("checked", evidence(card)["checked"]),
                "version": card.get("version"),
            },
        )
    if "area" in spec:
        fact("area", spec["area"], YES if spec["area"] in card.get("areas", []) else UNKNOWN)
    for feature in spec.get("needs", []):
        fact("feature:" + feature, feature, YES if feature in card.get("features", []) else UNKNOWN)
    values = {f["status"] for f in facts.values()}
    tech = (
        NO
        if NO in values or "inactive" in blocked
        else UNKNOWN
        if UNKNOWN in values or not card
        else YES
    )
    price = card.get("cost", "unknown")
    cost_reasons = [x for x in review if x.startswith(("cost_", "contradictory_")) or x == "stale"]
    return {
        "name": card.get("name"),
        "requirements": facts,
        "technical": tech,
        "cost": {
            "status": price,
            "owner_required": bool(cost_reasons) or not card,
            "reasons": cost_reasons,
            "evidence": card.get("evidence"),
        },
        "automatic": not any(flags.values()),
        "check": card.get("smoke_test")
        or "Verify the version, exercise the required operation on a disposable fixture and compare the output to the expected result.",
    }


def migration_costs(scenario, keys):
    if scenario is None:
        return None
    if not isinstance(scenario, dict) or set(scenario) != {"currency", "months", "variants"}:
        raise ValueError("Provide currency, months and migration costs by ID")
    check_query(scenario["currency"], 1)
    rates = scenario["variants"]
    months = scenario["months"]
    fields = ("data", "code", "testing", "monthly")
    if not isinstance(rates, dict) or type(months) is not int or months < 1:
        raise ValueError("Invalid migration assumptions")
    for key, entry in rates.items():
        check_query(key, 1)
        if (
            not isinstance(entry, dict)
            or entry.keys() - set(fields)
            or any(type(n) is not int or n < 0 for n in entry.values())
        ):
            raise ValueError("Use nonnegative amounts in minor currency units")
    missing = {k: [f for f in fields if f not in rates.get(k, {})] for k in sorted(keys)}
    missing = {k: v for k, v in missing.items() if v}
    total = sum(
        amount * (months if f == "monthly" else 1)
        for key in keys
        for f, amount in rates.get(key, {}).items()
    )
    return {
        "currency": scenario["currency"],
        "months": months,
        "minor_units": None if missing or not keys else total,
        "missing": missing,
        "inputs": {k: rates[k] for k in sorted(keys) if k in rates},
    }


def assessment(
    catalog,
    roles,
    requirements=None,
    existing=None,
    only_existing=False,
    criteria=None,
    limit=3,
    migration=None,
):
    if (
        isinstance(roles, dict)
        and roles
        and all(isinstance(s, str) or isinstance(s, dict) and "query" in s for s in roles.values())
    ):
        if criteria is not None or migration is not None or only_existing is not False:
            raise ValueError("Supply explicit ID shortlists for measured comparisons")
        return plan(catalog, roles, requirements, limit, existing)
    req = Requirements.parse({} if requirements is None else requirements)
    report = assess_roles(catalog, roles, requirements)["roles"]
    ranked = optimize(
        catalog, roles, requirements, existing, only_existing, criteria, limit, verdicts=report
    )
    reuse = (
        ranked
        if only_existing
        else optimize(catalog, roles, requirements, existing, True, criteria, 1, verdicts=report)
    )
    for role, details in report.items():
        for key, flags in details["checks"].items():
            flags.update(describe(catalog.cards.get(key, {}), roles[role], req, flags))
            flags["migration"] = migration_costs(migration, {key})
            flags["in_current_stack"] = key in (existing or [])
            if only_existing:
                flags["requirements"]["only_existing"] = {
                    "requested": True,
                    "status": YES if flags["in_current_stack"] else NO,
                    "source": "request",
                    "checked": None,
                    "version": None,
                }
                if not flags["in_current_stack"]:
                    flags["automatic"] = False
                    flags["blocked"].append("not_in_existing")

    def annotated(item):
        pairs = []
        for pair in item["pairs"]:
            declared = any(link["kind"] == "declared" for link in pair["evidence"])
            pairs.append(
                {
                    **pair,
                    "status": "tested"
                    if pair["verified"]
                    else "declared"
                    if declared
                    else "unverified",
                }
            )
        return {
            **item,
            "pairs": pairs,
            "whole_stack": "unverified" if len(item["components"]) > 1 else "not_applicable",
            "migration": migration_costs(migration, set(item["components"])),
            "integration_check": "Pin versions, run each role on a small fixture, pass its output to the next role, verify offline and resource limits and test rollback.",
        }

    migration_costs(migration, set())
    alternatives = [annotated(row) for row in ranked["results"]]
    reuse_best = annotated(reuse["results"][0]) if reuse["results"] else None
    for option in alternatives:
        option["difference_vs_reuse_minor_units"] = None
        if migration and reuse_best:
            proposed = option["migration"]["minor_units"]
            current = reuse_best["migration"]["minor_units"]
            if proposed is not None and current is not None:
                option["difference_vs_reuse_minor_units"] = proposed - current
    return {
        "roles": report,
        "comparison": ranked,
        "alternatives": alternatives,
        "reuse_only": {
            "missing": reuse["missing"],
            "feasible": reuse["feasible"],
            "best": reuse_best,
        },
        "switch_when": [
            "requirements_verified",
            "owner_approved_terms",
            "integration_test_passed",
            "benefit_exceeds_migration_and_maintenance",
        ],
    }
