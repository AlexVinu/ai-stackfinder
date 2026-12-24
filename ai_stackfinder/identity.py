"""Look for existing variants locally. URLs are identifiers, never request targets."""

import re
from collections import defaultdict
from urllib.parse import urlsplit


def normalized_name(text):
    return re.sub("[-_.]+", "-", text.strip().casefold())


def identifiers(card):
    key = card["id"]
    result = {("name", normalized_name(name)) for name in [card["name"], *card.get("aliases", [])]}
    if key.startswith("pypi:"):
        result.add(("name", normalized_name(key.split(":", 1)[1])))
    for field in ("url", "repo"):
        if not card.get(field):
            continue
        url = urlsplit(card[field])
        host = url.netloc.casefold()
        parts = url.path.strip("/").split("/")
        if host == "pypi.org" and len(parts) >= 2 and parts[0] == "project":
            result.add(("name", normalized_name(parts[1])))
        if host == "github.com" and len(parts) >= 2:
            repo = "/".join(parts[:2]).casefold().removesuffix(".git")
            if repo == "ggerganov/llama.cpp":
                repo = "ggml-org/llama.cpp"
            result.add(("repository", repo))
        else:
            result.add(("source", host + "/" + url.path.strip("/")))
    return result


def inspect_cards(existing, cards):
    """Report each conflict. An ambiguous identity must be resolved by a person."""
    index = defaultdict(set)
    for key, card in existing.items():
        for identifier in identifiers(card):
            index[identifier].add(key)
    by_id = defaultdict(list)
    batch = defaultdict(set)
    for i, card in enumerate(cards):
        by_id[card["id"]].append(i)
        for identifier in identifiers(card):
            batch[identifier].add(i)
    rows = []
    for i, card in enumerate(cards):
        key = card["id"]
        match = defaultdict(set)
        others = set()
        for identifier in identifiers(card):
            for existing_id in index[identifier]:
                match[existing_id].add(identifier[0])
            others.update(batch[identifier] - {i})
        state = "new"
        if key in existing:
            state = "unchanged" if existing[key] == card else "id_conflict"
        elif match:
            state = "review_existing"
        if len(by_id[key]) > 1 or others:
            state = "batch_conflict"
        rows.append(
            {
                "id": key,
                "status": state,
                "matches": {k: sorted(v) for k, v in sorted(match.items())},
                "other_rows": sorted(others | set(by_id[key]) - {i}),
            }
        )
    return rows
