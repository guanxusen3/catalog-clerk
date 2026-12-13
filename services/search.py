"""Hybrid product search.

CatalogService.search only overlaps keywords, and its category argument does
not filter. This module reads rows with all_products(), filters the category
itself, and ranks with TF-IDF plus a name/code keyword score.

The first formula is BEFORE. AFTER changes one number: the semantic weight
goes from 0.45 to 0.65 and the keyword weight from 0.55 to 0.35.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from catalog import CatalogService

# Words that show up in almost every query and do not identify a product.
_STOP = {"a", "an", "the", "for", "with", "of", "and", "to", "on", "in"}
_DECIMAL_ZERO = re.compile(r"(\d+)\.0+(?!\d)")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_SPLIT_UNIT = re.compile(r"^(\d+)([a-z]+)$")
_SPLIT_PREFIX = re.compile(r"^([a-z]+)(\d+)$")

# A cosine this small is shared vocabulary, not a real semantic hit.
_SEMANTIC_FOUND = 0.2
# Keyword score at or above this means the name or code actually matched.
_KEYWORD_FOUND = 0.5

_SLIM_FIELDS = ("id", "code", "name", "category", "price", "currency", "uom")
_RESULT_LIMIT = 2000


@dataclass(frozen=True)
class ScoringWeights:
    semantic: float = 0.45
    keyword: float = 0.55
    exact_bonus: float = 0.25
    both_bonus: float = 0.15
    auto_threshold: float = 0.72
    auto_margin: float = 0.12
    # Below this, a shared word still surfaces the wrong product
    # (surge protector at 0.27 for "disposable hand protection").
    # The lowest correct top-1 on the live formula is wd40 at 0.47.
    # The second formula scores that same hit at 0.30, under this floor.
    min_score: float = 0.35


BEFORE = ScoringWeights()
AFTER = ScoringWeights(semantic=0.65, keyword=0.35)


def normalize(text: str) -> str:
    """Lowercase, drop punctuation, and fold 6.0mm into 6mm."""
    folded = text.lower().replace("×", "x")
    folded = _DECIMAL_ZERO.sub(r"\1", folded)
    folded = _NON_ALNUM.sub(" ", folded)
    return " ".join(folded.split())


def tokens(text: str) -> set[str]:
    """Tokens from a normalized string, plus a split of 63a into 63 and a."""
    found: set[str] = set()
    for raw in normalize(text).split():
        if raw in _STOP:
            continue
        found.add(raw)
        unit = _SPLIT_UNIT.match(raw)
        prefixed = _SPLIT_PREFIX.match(raw)
        match = unit or prefixed
        if match is None:
            continue
        number, word = match.group(1), match.group(2)
        if unit is None:
            word, number = match.group(1), match.group(2)
        found.add(number)
        if len(word) > 1:
            found.add(word)
    return {token for token in found if len(token) > 1 or token.isdigit()}


class HybridSearch:
    def __init__(
        self,
        catalog: CatalogService | None = None,
        weights: ScoringWeights = BEFORE,
    ) -> None:
        self.catalog = catalog or CatalogService()
        self.weights = weights
        self._rows = list(self.catalog.all_products())
        documents = [
            normalize(f'{row["name"]} {row["code"]} {row["description"]}')
            for row in self._rows
        ]
        self._vectorizer = TfidfVectorizer(token_pattern=r"[a-z0-9]+")
        self._matrix = self._vectorizer.fit_transform(documents)

    def search(self, query: str, category: str | None = None) -> dict:
        query = query.strip()
        if not query:
            return self._pack(
                "no_results",
                query,
                [],
                "Say which product you need. A name or a code both work.",
            )

        ranked = [
            row for row in self._rank(query, category) if row["score"] >= self.weights.min_score
        ]
        if not ranked:
            suggestion = self._suggestion(category)
            return self._pack("no_results", query, [], suggestion)

        top = ranked[0]
        second = ranked[1]["score"] if len(ranked) > 1 else 0.0
        confident = (
            top["score"] >= self.weights.auto_threshold
            and top["score"] - second >= self.weights.auto_margin
        )
        if confident:
            return self._pack(
                "selected",
                query,
                ranked[:1],
                f'Selected {top["name"]} ({top["code"]}).',
            )

        shortlist = ranked[:5]
        if len(shortlist) == 1:
            only = shortlist[0]
            question = f'Did you mean {only["name"]} ({only["code"]})?'
        else:
            lines = [
                f'{index}. {row["name"]} ({row["code"]})'
                for index, row in enumerate(shortlist, start=1)
            ]
            question = "Which product do you mean?\n" + "\n".join(lines)
        return self._pack("needs_clarification", query, shortlist, question)

    async def search_async(self, query: str, category: str | None = None) -> dict:
        await asyncio.sleep(0)
        return self.search(query, category)

    def _rank(self, query: str, category: str | None) -> list[dict]:
        rows = self._rows
        if category:
            rows = [row for row in rows if row["category"] == category]
        if not rows:
            return []

        semantic_by_id = self._semantic_scores(query)
        query_norm = normalize(query)
        query_tokens = tokens(query)
        scored: list[dict] = []
        for row in rows:
            semantic = semantic_by_id.get(row["id"], 0.0)
            keyword, exact = self._keyword_score(query_norm, query_tokens, row)
            score = (
                self.weights.semantic * semantic
                + self.weights.keyword * keyword
            )
            if exact:
                score += self.weights.exact_bonus
            if semantic >= _SEMANTIC_FOUND and keyword >= _KEYWORD_FOUND:
                score += self.weights.both_bonus
            slim = {field: row[field] for field in _SLIM_FIELDS}
            slim["score"] = round(score, 4)
            scored.append(slim)

        scored.sort(key=lambda row: (-row["score"], row["id"]))
        return [row for row in scored if row["score"] > 0]

    def _semantic_scores(self, query: str) -> dict[str, float]:
        vector = self._vectorizer.transform([normalize(query)])
        if vector.nnz == 0:
            return {}
        cosines = cosine_similarity(vector, self._matrix).ravel()
        return {
            row["id"]: float(score)
            for row, score in zip(self._rows, cosines)
            if score > 0
        }

    def _keyword_score(
        self, query_norm: str, query_tokens: set[str], row: dict
    ) -> tuple[float, bool]:
        name_norm = normalize(row["name"])
        code_norm = normalize(row["code"])
        exact_code = bool(query_norm) and query_norm == code_norm
        exact_name = bool(query_norm) and query_norm == name_norm
        haystack = f"{name_norm} {code_norm}"
        # "wd40" should match the name "WD-40/400ML" after punctuation is removed.
        compact_query = query_norm.replace(" ", "")
        compact_doc = haystack.replace(" ", "")
        substring = bool(query_norm) and (
            query_norm in haystack or compact_query in compact_doc
        )

        overlap = 0.0
        if query_tokens:
            doc_tokens = tokens(row["name"]) | tokens(row["code"])
            overlap = len(query_tokens & doc_tokens) / len(query_tokens)

        score = overlap
        if substring:
            score = max(score, 0.85)
        if exact_name or exact_code:
            score = 1.0
        # A code match is the exact match. A name that only equals the query
        # still scores 1.0 on the keyword side, but does not get the bonus
        # when another row's code is that same text (the TORQMAX stub).
        return score, exact_code

    def _suggestion(self, category: str | None) -> str:
        if category:
            return (
                f'Nothing in "{category}" matched. Try the product code, '
                "or a shorter name, or leave the category off."
            )
        names = ", ".join(self.catalog.list_categories()[:5])
        return (
            "No product matched. Try the code printed on the item, or a "
            f"shorter name. Categories include {names}."
        )

    def _pack(self, status: str, query: str, results: list[dict], message: str) -> dict:
        payload = {
            "status": status,
            "query": query,
            "message": message,
            "results": results,
            "selected": results[0] if status == "selected" else None,
        }
        encoded = json.dumps(payload, ensure_ascii=False)
        if len(encoded) <= _RESULT_LIMIT:
            return payload
        payload["message"] = payload["message"][:400]
        payload["results"] = results[:3]
        if status != "selected":
            payload["selected"] = None
        return payload
