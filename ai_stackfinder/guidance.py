"""Role-level diagnostics only. A hint never makes a network request or grants permission."""

import hashlib
import re
from collections import Counter

from .catalog import check_query
from .planner import Requirements, assess
from .retrieval import STOP, grouped
from .stacks import version_rule, version_status
from .updates import encode

MIN_COVERAGE = 0.5
OUTCOMES = ("unavailable", "unverified", "declined", "existing")
TECHNICAL = {
    "offline_unknown",
    "license_unknown",
    "platform_unknown",
    "ram_unknown",
    "version_unknown",
}


def names(values, maximum=40):
    if not isinstance(values, list) or len(values) > maximum:
        raise ValueError(f"Expected at most {maximum} strings")
    for value in values:
        check_query(value, 1)
    if len(set(values)) != len(values):
        raise ValueError("Repeated entry")
    return set(values)


def tokens(text):
    return set(re.findall(r"\w+", text.casefold())) - STOP


def coverage(query, card, dictionary):
    """Fraction of content words supported by text or synonyms. Not a probability."""
    if card.get("match") in ("exact", "bm25", "id"):
        return 1.0
    words = tokens(query)
    content = tokens(
        " ".join([card["name"], card["summary"], *card["tags"], *card.get("aliases", [])])
    )
    if not words:
        return 0.0
    supported = words & content
    for term in words - supported:
        if any(tokens(other) and tokens(other) <= content for other in dictionary.get(term, ())):
            supported.add(term)
    if any(any(c.isdigit() for c in w) and any(c.isalpha() for c in w) for w in words - supported):
        return 0.0
    return len(supported) / len(words)


def checks(card, req, rule, needs):
    blocked, review = assess(card, req)
    version = version_status(card, rule)
    if version == "version":
        blocked.append(version)
    elif version:
        review.append(version)
    missing = sorted(needs - set(card.get("features", [])))
    return {"blocked": blocked, "owner_review": review, "unconfirmed_features": missing}


def hint(scope, reason, missing, ids, previous=None):
    if previous is not None and (
        not isinstance(previous, dict)
        or set(previous) != {"token", "outcome"}
        or previous["outcome"] not in OUTCOMES
        or not isinstance(previous["token"], str)
        or not re.fullmatch("[0-9a-f]{64}", previous["token"])
    ):
        raise ValueError("Expected the previous hint token and outcome")
    if not reason:
        return None
    token = hashlib.sha256(encode([scope, reason, missing, ids]).encode()).hexdigest()
    handled = previous and previous["token"] == token
    return {
        "reason": reason,
        "action": "stop"
        if handled
        else "verify_candidate"
        if reason == "missing_evidence"
        else "find_alternatives",
        "missing": missing,
        "candidate_ids": ids,
        "check": ["primary_source", "version", "date", "package", "repository"],
        "permission_granted": False,
        "token": token,
        "outcome": previous["outcome"] if handled else None,
    }


def diagnose(scope, statuses, empty, weak, previous):
    possible = {k: v for k, v in statuses.items() if not v["blocked"]}
    gaps = {
        key: sorted(set(row["owner_review"]) & TECHNICAL) + row["unconfirmed_features"]
        for key, row in possible.items()
    }
    if not statuses:
        return hint(scope, empty, [empty], [], previous)
    if not possible:
        return hint(
            scope,
            "constraints",
            sorted({b for v in statuses.values() for b in v["blocked"]}),
            [],
            previous,
        )
    if weak:
        return hint(scope, "weak_match", ["task_fit"], list(possible)[:5], previous)
    if all(gaps.values()):
        return hint(
            scope,
            "missing_evidence",
            sorted({g for row in gaps.values() for g in row}),
            list(gaps)[:5],
            previous,
        )
    return hint(scope, None, [], [], previous)


def screened_candidates(
    catalog, query, limit, terms, kind, area, requirements, needs, python_version, resolution
):
    """Share one retrieval and eligibility pass between lookup and planning."""
    req = Requirements.parse({} if requirements is None else requirements)
    rule = version_rule(python_version)
    needs = names([] if needs is None else needs)
    rows, filtered, info = catalog.candidates(query, kind=kind, area=area, terms=terms)
    rejected = Counter()

    def apply(candidates):
        eligible = []
        verdicts = {}
        for card, match in candidates:
            result = checks(card, req, rule, needs)
            if result["blocked"]:
                rejected.update(result["blocked"])
            else:
                eligible.append((card, match))
                verdicts[card["id"]] = result
        return eligible, verdicts

    eligible, verdicts = apply(rows)
    if not eligible and rows and rows[0][1] == "bm25" and not terms and len(query.split()) > 1:
        rows, filtered, info = catalog.candidates(query, kind=kind, area=area, terms=True)
        rejected.clear()
        eligible, verdicts = apply(rows)
    hits = []
    for card, match in grouped(eligible):
        hits.append(dict(card, match=match))
        if len(hits) == limit:
            break
    statuses = {c["id"]: verdicts[c["id"]] for c in hits}
    weak = (
        bool(hits) and max(coverage(query, c, catalog.dictionary) for c in hits[:5]) < MIN_COVERAGE
    )
    scope = [query, kind, area, requirements, sorted(needs), python_version, info, dict(rejected)]
    empty = "constraints" if rejected else "wrong_type_or_area" if filtered else "empty"
    guidance = diagnose(scope, statuses, empty, weak, resolution)
    if filtered:
        rejected["role_filter"] = filtered
    return (
        eligible,
        verdicts,
        {
            "results": hits,
            "retrieval": info,
            "checks": statuses,
            "rejections": dict(rejected),
            "external_search": guidance,
        },
    )


def search_one(
    catalog, query, limit, fuzzy, terms, kind, area, requirements, needs, python_version, resolution
):
    _, _, result = screened_candidates(
        catalog, query, limit, terms, kind, area, requirements, needs, python_version, resolution
    )
    hits = result["results"]
    suggestions = []
    if fuzzy and not hits:
        from rapidfuzz import fuzz, process

        choices = sorted({n for (n,) in catalog.db.execute("SELECT DISTINCT folded FROM names")})
        suggestions = [
            name
            for name, _, _ in process.extract(
                query.strip().casefold(), choices, scorer=fuzz.ratio, score_cutoff=75, limit=3
            )
        ]
    return dict(result, suggestions=suggestions)


def search_roles(catalog, roles, requirements=None, limit=10, terms=False, fuzzy=False):
    if not isinstance(roles, dict) or not 1 <= len(roles) <= 12:
        raise ValueError("Provide 1 to 12 roles")
    report = {}
    for role, spec in roles.items():
        check_query(role, limit)
        if isinstance(spec, str):
            spec = {"query": spec}
        if (
            not isinstance(spec, dict)
            or "query" not in spec
            or spec.keys() - {"query", "area", "kind", "needs", "python_version", "resolution"}
        ):
            raise ValueError("Expected a query and optional role filters")
        report[role] = catalog.search(
            **spec, requirements=requirements, limit=limit, terms=terms, fuzzy=fuzzy
        )
    return {"roles": report}


def assess_roles(catalog, roles, requirements=None):
    """Check proposed IDs without interpreting their content as commands."""
    if not isinstance(roles, dict) or not 1 <= len(roles) <= 12:
        raise ValueError("Provide 1 to 12 roles")
    req = Requirements.parse({} if requirements is None else requirements)
    report = {}
    for role, spec in roles.items():
        check_query(role, 1)
        if (
            not isinstance(spec, dict)
            or "ids" not in spec
            or spec.keys()
            - {"ids", "needs", "wants", "kind", "area", "python_version", "resolution"}
        ):
            raise ValueError("Provide a shortlist for each role")
        names(spec["ids"], 15)
        needs = names(spec.get("needs", []))
        rule = version_rule(spec.get("python_version"))
        for key in {"area", "kind"} & spec.keys():
            check_query(spec[key], 1)
        results = {}
        for key in spec["ids"]:
            card = catalog.cards.get(key)
            if card is None:
                results[key] = {
                    "blocked": ["unknown_id"],
                    "owner_review": [],
                    "unconfirmed_features": [],
                }
                continue
            result = checks(card, req, rule, needs)
            if ("kind" in spec and card["kind"] != spec["kind"]) or (
                "area" in spec and spec["area"] not in card["areas"]
            ):
                result["blocked"].append("role_filter")
            results[key] = result
        scope = [role, {k: v for k, v in spec.items() if k != "resolution"}, requirements, results]
        guidance = diagnose(scope, results, "empty", False, spec.get("resolution"))
        report[role] = {"checks": results, "external_search": guidance}
    return {"roles": report}
