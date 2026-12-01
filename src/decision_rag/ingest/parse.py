"""Turn e-Gov law JSON (the XML tree as nested dicts) into paragraph-level provisions."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from decision_rag.ingest.egov import LawSource
from decision_rag.models import Provision, ProvisionItem

Node = dict[str, Any]

_KANJI_DIGITS = "〇一二三四五六七八九"


def to_kanji(n: int) -> str:
    """1..999 as used in Japanese statute numbering (第二十七条, 第百条)."""
    if n <= 0:
        raise ValueError(n)
    out = ""
    hundreds, rest = divmod(n, 100)
    tens, ones = divmod(rest, 10)
    if hundreds:
        out += ("" if hundreds == 1 else _KANJI_DIGITS[hundreds]) + "百"
    if tens:
        out += ("" if tens == 1 else _KANJI_DIGITS[tens]) + "十"
    if ones:
        out += _KANJI_DIGITS[ones]
    return out


def text_of(node: Node | str) -> str:
    """All text under a node, concatenated."""
    if isinstance(node, str):
        return node
    return "".join(text_of(child) for child in node.get("children", []))


def children(node: Node, tag: str) -> list[Node]:
    return [c for c in node.get("children", []) if isinstance(c, dict) and c["tag"] == tag]


def first_text(node: Node, tag: str) -> str:
    found = children(node, tag)
    return text_of(found[0]).strip() if found else ""


def iter_articles(node: Node) -> Iterator[Node]:
    """Articles of the main provision only; supplementary provisions (附則) are skipped."""
    for child in node.get("children", []):
        if not isinstance(child, dict) or child["tag"] in {"SupplProvision", "TOC"}:
            continue
        if child["tag"] == "Article":
            yield child
        else:
            yield from iter_articles(child)


def _item_lines(item: Node, depth: int = 0) -> Iterator[str]:
    title_tag = "ItemTitle" if item["tag"] == "Item" else f"{item['tag']}Title"
    sentence_tag = "ItemSentence" if item["tag"] == "Item" else f"{item['tag']}Sentence"
    title = first_text(item, title_tag)
    sentence = first_text(item, sentence_tag)
    yield f"{'  ' * depth}{title}　{sentence}".rstrip()
    for child in item.get("children", []):
        if isinstance(child, dict) and child["tag"].startswith("Subitem"):
            yield from _item_lines(child, depth + 1)


def _paragraph_provision(
    source: LawSource, meta: dict[str, Any], article: Node, paragraph: Node
) -> Provision:
    article_num = article["attr"]["Num"]
    article_title = first_text(article, "ArticleTitle")
    caption = first_text(article, "ArticleCaption")
    para_num = int(paragraph["attr"].get("Num", "1"))
    sentence = first_text(paragraph, "ParagraphSentence")

    items: list[ProvisionItem] = []
    lines = [sentence]
    for item in children(paragraph, "Item"):
        item_lines = list(_item_lines(item))
        lines.extend(item_lines)
        # Item text without its own number: the first line minus "一　", plus any sub-items.
        body = [item_lines[0].split("　", 1)[-1], *(line.strip() for line in item_lines[1:])]
        items.append(
            ProvisionItem(
                num=item["attr"]["Num"],
                title=first_text(item, "ItemTitle"),
                text="\n".join(body).strip(),
            )
        )

    revision = meta["revision_info"]
    label = f"{source.abbrev} {article_title}第{to_kanji(para_num)}項"
    return Provision(
        id=f"{source.key}:{article_num}:{para_num}",
        law_key=source.key,
        law_id=source.law_id,
        law_title=revision["law_title"],
        law_abbrev=source.abbrev,
        revision_id=revision["law_revision_id"],
        enforcement_date=revision.get("amendment_enforcement_date"),
        article_num=article_num,
        article_title=article_title,
        caption=caption,
        paragraph_num=para_num,
        label=label,
        text="\n".join(line for line in lines if line),
        items=items,
    )


def parse_law(source: LawSource, data: dict[str, Any]) -> list[Provision]:
    provisions: list[Provision] = []
    for article in iter_articles(data["law_full_text"]):
        # Articles deleted by amendment (削除) carry no paragraphs worth retrieving.
        for paragraph in children(article, "Paragraph"):
            provision = _paragraph_provision(source, data, article, paragraph)
            if provision.text.strip() in {"", "削除"}:
                continue
            provisions.append(provision)
    return provisions


def write_corpus(provisions: Iterable[Provision], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for provision in provisions:
            f.write(provision.model_dump_json() + "\n")
            count += 1
    return count


def load_corpus(path: Path) -> list[Provision]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `decision-rag ingest` first")
    with path.open(encoding="utf-8") as f:
        return [Provision.model_validate(json.loads(line)) for line in f if line.strip()]
