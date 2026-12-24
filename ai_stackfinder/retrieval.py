"""Language-neutral product identities and a small set of task intent rules."""

import re
from collections import defaultdict


# Preserve distinct packages, forks, deployment variants, priced plans and releases.
def product_key(card):
    key = card["id"]
    repo = card.get("repo", "").lower().rstrip("/").removesuffix(".git")
    if (
        key.startswith("private:")
        or not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", repo)
        or card.get("cost") != "unknown"
        or card.get("model_id")
        or card.get("conflicts")
    ):
        return key
    if repo == "https://github.com/ggerganov/llama.cpp":
        repo = "https://github.com/ggml-org/llama.cpp"
    kind = card["kind"]
    if kind in {"tool", "product", "project"}:
        kind = "unclassified"
    return (
        repo,
        card["name"].casefold(),
        kind,
        *(card.get(k) for k in ("version", "ecosystem", "mode", "deployment", "provider")),
    )


def grouped(rows):
    groups = defaultdict(list)
    for card, match in rows:
        groups[product_key(card)].append((card, match))
    for group in groups.values():
        card, match = group[0]
        if len(group) > 1:
            sources = [
                {field: c[field] for field in ("id", "source_key", "url", "repo") if field in c}
                for c, _ in group
            ]
            card = dict(card, sources=sources)
        yield card, match


STOP = {
    "как",
    "на",
    "и",
    "по",
    "в",
    "без",
    "для",
    "из",
    "к",
    "с",
    "the",
    "a",
    "an",
    "for",
    "to",
    "on",
    "of",
    "with",
    "and",
    "in",
    "how",
}


def phrases_for(query, dictionary):
    """Expand multiword expressions as well as tokens without treating input as FTS syntax."""
    words = re.findall(r"\w+", query)[:24]
    phrases = dict.fromkeys(dictionary.get(query, [query]))
    for n in (4, 3, 2, 1):
        for i in range(len(words) - n + 1):
            segment = " ".join(words[i : i + n])
            if segment not in STOP:
                phrases.update(dict.fromkeys(dictionary.get(segment, [segment] if n == 1 else [])))
    return list(phrases)[:64]


def inferred_kinds(query):
    if re.search(r"\b(sdk|сдк)\b", query):
        return {"sdk"}
    if re.search(
        r"\b(библиотек\w*|library|libraries|привязк\w*|bindings?|об[её]ртк\w*|wrapper)\b", query
    ):
        return {"library", "sdk"}
    if re.search(
        r"\b(фреймворк\w*|framework|разработ\w*|созда\w*|сделать|build\w*|develop\w*|реализова\w*|написа\w*)\b",
        query,
    ) and re.search(r"\b(mcp|сервер\w*|servers?|apps?|приложени\w*)\b", query):
        return {"library", "sdk", "framework"}
    if re.search(r"\b(сервис\w*|hosted service|service)\b", query):
        return {"service"}
    if re.search(r"\b(приложение|app|application)\b", query):
        return {"app"}
    if re.search(r"\b(сервер\w*|servers?)\b", query) and re.search(
        r"\b(mcp|готов\w*|ready|агент\w*|agent)\b", query
    ):
        return {"server"}
    return set()
