"""Document tree for DecisionRAG navigation.

The statute's own structure is the hierarchy (the paper uses existing metadata when there is
any, and clustering only when there isn't):

    level 1  group      deepest 章/節/款 container, or the whole law when it has no chapters
    level 2  article    条, described by its caption and opening words
    level 3  paragraph  項, the retrievable passage (the provisions in corpus.jsonl)

Each node carries a short description that Jev reads when deciding whether to expand it.
A group's description lists its article captions, which gives it an informative summary
without an LLM summarisation pass.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel

from decision_rag.ingest.egov import LAWS, LawSource, raw_path
from decision_rag.ingest.parse import Node, children, first_text
from decision_rag.models import Provision

_CONTAINERS = ("Part", "Chapter", "Section", "Subsection", "Division")
_ARTICLE_LEAD_CHARS = 80


class GroupNode(BaseModel):
    id: str  # e.g. "appi_g07"
    law_key: str
    title: str  # 個人情報保護法 第四章 … > 第二節 …
    description: str
    article_ids: list[str]


class ArticleNode(BaseModel):
    id: str  # e.g. "appi_27"
    group_id: str
    label: str  # 個人情報保護法 第二十七条（第三者提供の制限）
    description: str
    paragraph_ids: list[str]  # provision ids, e.g. "appi:27:1"


class DocumentTree(BaseModel):
    groups: list[GroupNode]
    articles: dict[str, ArticleNode]

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> DocumentTree:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `decision-rag ingest` first")
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def _iter_articles_with_path(node: Node, path: list[str]) -> Iterator[tuple[list[str], Node]]:
    for child in node.get("children", []):
        if not isinstance(child, dict) or child["tag"] in {"SupplProvision", "TOC"}:
            continue
        tag = child["tag"]
        if tag == "Article":
            yield path, child
        elif tag in _CONTAINERS:
            yield from _iter_articles_with_path(child, [*path, first_text(child, f"{tag}Title")])
        else:
            yield from _iter_articles_with_path(child, path)


def _article_key(source: LawSource, article: Node) -> str:
    return f"{source.key}_{article['attr']['Num']}"


def build_tree(corpus: list[Provision], raw_dir: Path) -> DocumentTree:
    by_article: dict[str, list[Provision]] = {}
    for p in corpus:
        by_article.setdefault(f"{p.law_key}_{p.article_num}", []).append(p)

    groups: list[GroupNode] = []
    articles: dict[str, ArticleNode] = {}
    for source in LAWS:
        data = json.loads(raw_path(raw_dir, source).read_text(encoding="utf-8"))
        grouped: dict[tuple[str, ...], list[Node]] = {}
        for path, article in _iter_articles_with_path(data["law_full_text"], []):
            if _article_key(source, article) in by_article:  # skip deleted articles
                grouped.setdefault(tuple(path), []).append(article)

        for index, (path, members) in enumerate(grouped.items(), start=1):
            group_id = f"{source.key}_g{index:02d}"
            title = " > ".join([source.abbrev, *path]) if path else f"{source.abbrev}（全体）"
            captions: list[str] = []
            article_ids: list[str] = []
            for article in members:
                key = _article_key(source, article)
                paragraphs = by_article[key]
                first = paragraphs[0]
                caption = first.caption or _inherited_caption(article)
                label = f"{source.abbrev} {first.article_title}{caption}"
                lead = first.text.replace("\n", " ")[:_ARTICLE_LEAD_CHARS]
                articles[key] = ArticleNode(
                    id=key,
                    group_id=group_id,
                    label=label,
                    description=f"{label}: {lead}…",
                    paragraph_ids=[p.id for p in paragraphs],
                )
                article_ids.append(key)
                if caption and caption not in captions:
                    captions.append(caption)
            description = f"{title}。収録条文: {'、'.join(captions) or '（見出しなし）'}"
            groups.append(
                GroupNode(
                    id=group_id,
                    law_key=source.key,
                    title=title,
                    description=description,
                    article_ids=article_ids,
                )
            )
    return DocumentTree(groups=groups, articles=articles)


def _inherited_caption(article: Node) -> str:
    """Penal provisions often have no caption of their own; leave them uncaptioned."""
    return first_text(article, "ArticleCaption") if children(article, "ArticleCaption") else ""
