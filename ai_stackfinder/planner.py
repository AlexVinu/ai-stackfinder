"""Explicit requirements only. Retrieval order can break ties among eligible cards."""

from dataclasses import dataclass
from datetime import date

from .catalog import check_query
from .retrieval import grouped
from .stacks import compare, validate_selection
from .updates import quality


@dataclass(frozen=True)
class Requirements:
    offline: bool = False
    platform: str | None = None
    license: str | None = None
    ram_mb: int | None = None
    exclude: tuple[str, ...] = ()

    @classmethod
    def parse(cls, raw):
        if not isinstance(raw, dict) or raw.keys() - cls.__annotations__.keys():
            raise ValueError("Unknown or invalid requirements")
        if type(raw.get("offline", False)) is not bool:
            raise ValueError("offline must be boolean")
        if "ram_mb" in raw and (type(raw["ram_mb"]) is not int or raw["ram_mb"] <= 0):
            raise ValueError("ram_mb must be a positive integer")
        for key in ("platform", "license"):
            if key in raw:
                check_query(raw[key], 1)
        exclude = raw.get("exclude", [])
        if not isinstance(exclude, list) or any(not isinstance(i, str) or not i for i in exclude):
            raise ValueError("exclude must be an array of IDs")
        return cls(**dict(raw, exclude=tuple(exclude)))


def documented(evidence):
    """Fail closed even if the packaged or local JSON bypassed import validation."""
    if not isinstance(evidence, dict):
        return False
    for key in ("source", "checked", "conditions", "limitations"):
        value = evidence.get(key)
        if not isinstance(value, str) or not value.strip():
            return False
    try:
        checked = date.fromisoformat(evidence["checked"])
    except ValueError:
        return False
    return (
        checked <= date.today()
        and checked.isoformat() == evidence["checked"]
        and evidence["source"].startswith("https://")
        and len(evidence["source"]) > 8
    )


def assess(card, req):
    """Return all hard failures and all checks requiring human review."""
    blocked, review = [], []
    if card["id"] in req.exclude:
        blocked.append("excluded")
    if card.get("archived") or card.get("listing_only"):
        blocked.append("inactive")
    if req.offline:
        if card["mode"] == "cloud" or card.get("offline") is False:
            blocked.append("network")
        elif card.get("offline") is not True:
            review.append("offline_unknown")
    if req.license:
        if not card.get("license"):
            review.append("license_unknown")
        elif card["license"] != req.license:
            blocked.append("license")
    if req.platform:
        if not card.get("platforms"):
            review.append("platform_unknown")
        elif req.platform.casefold() not in {p.casefold() for p in card["platforms"]}:
            blocked.append("platform")
    if req.ram_mb is not None:
        if not card.get("ram_mb"):
            review.append("ram_unknown")
        elif card["ram_mb"] > req.ram_mb:
            blocked.append("ram")
    if card.get("cost") != "free":
        review.append("cost_" + card.get("cost", "unknown"))
    elif not documented(card.get("evidence")):
        review.append("cost_unverified")
    else:
        review.extend(quality(card))
    return blocked, review


def compatible(card, chosen, budget):
    unique = {c["id"]: c for c in chosen.values()}
    if any(
        c["id"] in card.get("conflicts", []) or card["id"] in c.get("conflicts", [])
        for c in unique.values()
    ):
        return False
    unique[card["id"]] = card
    return budget is None or sum(c["ram_mb"] for c in unique.values()) <= budget


def assemble(options, budget):
    """Prefer full coverage, then retrieval order. Bound work on conflicting inputs."""
    best = {}
    chosen = {}
    roles = sorted(options, key=lambda k: len(options[k]))
    remaining = 50000

    def visit(i):
        nonlocal best, remaining
        if len(chosen) > len(best):
            best = chosen.copy()
        if len(chosen) + len(roles) - i <= len(best):
            return
        role = roles[i]
        for card in options[role]:
            if remaining <= 0 or len(best) == len(roles):
                return
            remaining -= 1
            if compatible(card, chosen, budget):
                chosen[role] = card
                visit(i + 1)
                del chosen[role]
        visit(i + 1)

    visit(0)
    return best, remaining <= 0


def plan(catalog, roles, requirements=None, limit=5, existing=None, costs=None):
    from .guidance import screened_candidates

    if not isinstance(roles, dict) or not 1 <= len(roles) <= 12:
        raise ValueError("Provide 1 to 12 named roles")
    req = Requirements.parse({} if requirements is None else requirements)
    report = {}
    options = {}
    for role, spec in roles.items():
        check_query(role, limit)
        if isinstance(spec, str):
            spec = {"query": spec}
        if not isinstance(spec, dict) or spec.keys() - {
            "query",
            "area",
            "kind",
            "python_version",
            "needs",
            "resolution",
        }:
            raise ValueError("Expected query and optional role filters")
        for key in {"area", "kind"} & spec.keys():
            check_query(spec[key], 1)
        check_query(spec.get("query"), limit)
        rows, verdicts, diagnostic = screened_candidates(
            catalog,
            spec["query"],
            limit,
            False,
            spec.get("kind"),
            spec.get("area"),
            requirements,
            spec.get("needs"),
            spec.get("python_version"),
            spec.get("resolution"),
        )
        owner = []
        eligible = []
        pending = []
        for card, match in rows:
            flags = verdicts[card["id"]]
            review = list(flags["owner_review"])
            review.extend("feature_unknown:" + name for name in flags["unconfirmed_features"])
            if match in {"terms", "rrf"} and not review:
                review.append("task_match_unverified")
            if review:
                pending.append((card, match, review))
            else:
                eligible.append(dict(card, match=match))
        by_reason = {}
        for card, match, review in pending:
            by_reason.setdefault(tuple(review), []).append((card, match))
        order = {c["id"]: i for i, (c, _, _) in enumerate(pending)}
        for reasons, group in by_reason.items():
            for card, match in grouped(group):
                owner.append({"card": card, "reasons": list(reasons), "match": match})
        owner.sort(key=lambda hit: order[hit["card"]["id"]])
        review_count = len(owner)
        owner = owner[:limit]
        if eligible:
            options[role] = eligible
        report[role] = {
            "retrieval": diagnostic["retrieval"],
            "external_search": diagnostic["external_search"],
            "owner_review": owner,
            "review_count": review_count,
            "rejections": diagnostic["rejections"],
        }
    chosen, truncated = assemble(options, req.ram_mb)
    validate_selection(options, chosen, req)
    comparison = compare(options, chosen, req, [] if existing is None else existing, limit, costs)
    comparison["reuse_only"]["missing"] = sorted(
        roles.keys() - comparison["reuse_only"]["selection"].keys()
    )
    for role, details in report.items():
        details["selected"] = chosen.get(role)
        if role in chosen:
            others = {k: v for k, v in chosen.items() if k != role}
            details["alternatives"] = [
                c for c in options[role] if c != chosen[role] and compatible(c, others, req.ram_mb)
            ][:limit]
        elif role in options:
            details["missing"] = "search_limit" if truncated else "conflict_or_total_ram"
        elif details["review_count"]:
            details["missing"] = "owner_review_required"
        else:
            details["missing"] = "constraints" if details["rejections"] else "no_match"
    return {
        "roles": report,
        "comparison": comparison,
        "complete": len(chosen) == len(roles),
        "search_limited": truncated,
        "compatibility": (
            "tested"
            if all(pair["verified"] for pair in comparison["current"]["pairs"])
            else "unverified"
        )
        if len({c["id"] for c in chosen.values()}) > 1
        else "not_applicable",
    }
