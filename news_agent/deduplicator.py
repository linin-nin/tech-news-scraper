"""Duplicate detection: canonical URLs + fuzzy title similarity, within a run and across days."""

from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .models import Article

logger = logging.getLogger(__name__)

_TRACKING_PARAMS = re.compile(r"^(utm_\w+|ref|ref_src|fbclid|gclid|mc_cid|mc_eid|cmpid|source|via|s|smid|ncid)$", re.I)
_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by", "at", "from", "as", "is",
    "are", "be", "its", "it", "this", "that", "now", "new", "how", "why", "what", "you", "your", "can",
    "will", "into", "about", "after", "over", "up", "just", "more", "than", "has", "have", "says", "say",
}
# Map synonyms so "OpenAI launches X" and "OpenAI unveils X" compare equal.
_SYNONYMS = {
    "launch": "announce", "launches": "announce", "launched": "announce", "unveil": "announce",
    "unveils": "announce", "unveiled": "announce", "introduces": "announce", "introducing": "announce",
    "introduce": "announce", "announces": "announce", "announced": "announce", "releases": "announce",
    "release": "announce", "released": "announce", "debuts": "announce", "rolls": "announce",
    "ships": "announce", "open-sources": "opensource", "open-source": "opensource", "opensources": "opensource",
    "acquires": "acquire", "acquired": "acquire", "acquisition": "acquire", "buys": "acquire",
    "raises": "funding", "raised": "funding",
}
_SOURCE_SUFFIX = re.compile(r"\s+[-|–—]\s+[^-|–—]{2,40}$")


def canonical_url(url: str) -> str:
    """Normalise a URL to a stable key used for exact duplicate detection."""
    url = url.strip()
    parts = urlsplit(url)
    host = parts.netloc.lower().removeprefix("www.").removeprefix("m.")
    path = re.sub(r"/+", "/", parts.path).rstrip("/") or "/"

    # arXiv and Hugging Face papers describe the same paper -> same key.
    if host in {"arxiv.org", "export.arxiv.org"} or (host == "huggingface.co" and path.startswith("/papers/")):
        m = _ARXIV_ID.search(path)
        if m:
            return f"arxiv:{m.group(1)}"
    if host == "github.com":
        segs = [s for s in path.split("/") if s]
        if len(segs) >= 2:
            return f"github.com/{segs[0].lower()}/{segs[1].lower()}"
    if host == "news.ycombinator.com":
        item = dict(parse_qsl(parts.query)).get("id")
        if item:
            return f"hn:{item}"

    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False) if not _TRACKING_PARAMS.match(k)]
    query.sort()
    return urlunsplit(("", host, path, urlencode(query), "")).lstrip("/")


def title_tokens(title: str) -> list[str]:
    title = _SOURCE_SUFFIX.sub("", title)
    title = title.lower().replace("’", "'")
    raw = re.findall(r"[a-z0-9][a-z0-9.+\-]*[a-z0-9+]|[a-z0-9]", title)
    tokens = []
    for tok in raw:
        tok = _SYNONYMS.get(tok, tok)
        if tok in _STOPWORDS:
            continue
        if tok.endswith("'s"):
            tok = tok[:-2]
        tokens.append(tok)
    return tokens


def title_similarity(a: str, b: str) -> float:
    """Similarity in [0, 1] combining token overlap and character sequence ratio."""
    ta, tb = title_tokens(a), title_tokens(b)
    if not ta or not tb:
        return 0.0
    sa, sb = set(ta), set(tb)
    inter = len(sa & sb)
    jaccard = inter / len(sa | sb)
    containment = inter / min(len(sa), len(sb))
    seq = SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio()
    # Containment only counts when the shorter title is informative enough.
    contain_score = containment * 0.9 if min(len(sa), len(sb)) >= 4 else containment * 0.6
    # Distinct version/model numbers are strong "different story" signals (GPT-5 vs GPT-6).
    nums_a = {t for t in sa if re.search(r"\d", t)}
    nums_b = {t for t in sb if re.search(r"\d", t)}
    penalty = 0.25 if nums_a and nums_b and not (nums_a & nums_b) else 0.0
    return max(jaccard, seq, contain_score) - penalty


def is_duplicate(a: Article, b: Article, threshold: float = 0.72) -> bool:
    if a.url_key and a.url_key == b.url_key:
        return True
    return title_similarity(a.title, b.title) >= threshold


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[rj] = ri


def _representative_rank(a: Article) -> tuple:
    has_date = a.published_at is not None
    return (a.source_weight, len(a.description), has_date)


def deduplicate(articles: list[Article], threshold: float = 0.72) -> list[Article]:
    """Cluster duplicates and keep one representative per cluster.

    The representative is the item from the most authoritative source; the others are
    recorded in `also_reported_by` (coverage by several outlets raises the ranking).
    """
    for art in articles:
        if not art.url_key:
            art.url_key = canonical_url(art.url)
    n = len(articles)
    uf = _UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            if uf.find(i) != uf.find(j) and is_duplicate(articles[i], articles[j], threshold):
                uf.union(i, j)

    clusters: dict[int, list[Article]] = {}
    for i, art in enumerate(articles):
        clusters.setdefault(uf.find(i), []).append(art)

    result = []
    for members in clusters.values():
        members.sort(key=_representative_rank, reverse=True)
        rep = members[0]
        seen_sources = {rep.source}
        for other in members[1:]:
            # merge engagement metrics (e.g. HN points for an official blog post)
            for k, v in other.metrics.items():
                rep.metrics.setdefault(k, v)
            if other.source not in seen_sources:
                rep.also_reported_by.append({"source": other.source, "url": other.url})
                seen_sources.add(other.source)
            if not rep.description and other.description:
                rep.description = other.description
            if rep.published_at is None and other.published_at is not None:
                rep.published_at = other.published_at
        result.append(rep)
    if n != len(result):
        logger.info("Deduplicated %d -> %d articles", n, len(result))
    return result


def drop_previously_delivered(
    articles: list[Article], delivered_titles: list[str], threshold: float = 0.8
) -> tuple[list[Article], list[Article]]:
    """Remove stories that are near-identical to stories delivered on previous days.

    Returns (kept, dropped). A stricter threshold is used than for in-run clustering, so that
    genuine follow-ups (new developments) are left for the LLM ranker to judge.
    """
    kept, dropped = [], []
    for art in articles:
        if any(title_similarity(art.title, t) >= threshold for t in delivered_titles):
            dropped.append(art)
        else:
            kept.append(art)
    return kept, dropped
