"""Personal Information Protection Commission (PPC) guidelines and Q&A, from their PDFs.

Two document types, mapped onto the same three-level tree as the statutes:

    guideline   group = 2nd-level heading (3-6 個人データの第三者への提供)
                article = deepest numbered heading (3-6-2-1 オプトアウトに関する原則)
                passage = ~600-character chunk of that section, cut at sentence ends
    qa          group = Q&A chapter (Q1-x, Q2-x, ...)
                article = run of consecutive questions sharing a topic tag, e.g. (個人情報)
                passage = one question with its answer

The PDFs are downloaded from https://www.ppc.go.jp/personalinfo/legal/ by `ingest`.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import httpx

from decision_rag.models import Provision
from decision_rag.navigation.tree import ArticleNode, GroupNode

log = logging.getLogger(__name__)

PPC_BASE = "https://www.ppc.go.jp/files/pdf/"
CHUNK_CHARS = 600


@dataclass(frozen=True)
class PpcSource:
    key: str  # id prefix, e.g. "gl01"
    file: str  # PDF file name on ppc.go.jp
    title: str  # display title used in labels
    kind: str  # "guideline" or "qa"


PPC_DOCS: tuple[PpcSource, ...] = (
    PpcSource("gl01", "260614_guidelines01.pdf", "ガイドライン（通則編）", "guideline"),
    PpcSource(
        "gl02", "251212_guidelines02.pdf", "ガイドライン（外国にある第三者への提供編）", "guideline"
    ),
    PpcSource(
        "gl03",
        "240401_guidelines03.pdf",
        "ガイドライン（第三者提供時の確認・記録義務編）",
        "guideline",
    ),
    PpcSource(
        "gl04",
        "260401_guidelines04.pdf",
        "ガイドライン（仮名加工情報・匿名加工情報編）",
        "guideline",
    ),
    PpcSource("qa", "261030_appi_qa.pdf", "ガイドラインQ&A", "qa"),
)


def fetch_pdf(source: PpcSource, raw_dir: Path, *, force: bool = False) -> Path:
    path = raw_dir / "ppc" / source.file
    if path.exists() and not force:
        return path
    response = httpx.get(PPC_BASE + source.file, timeout=120.0, follow_redirects=True)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        raise ValueError(f"{source.file} is not a PDF")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


# ------------------------------------------------------------------------------ text


_DASHES = re.compile(r"(?<=\d)\s*[―‐−–—ー-]\s*(?=\d)")
_PAGE_NOISE = re.compile(r"^\s*(?:-\s*\d+\s*-|\d{1,3}|目次\s*-\s*\d+\s*-)\s*$")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return _DASHES.sub("-", text)


def pdf_lines(path: Path) -> list[str]:
    """Body lines of a PDF: NFKC-normalised, page numbers and table-of-contents pages removed."""
    from pypdf import PdfReader

    lines: list[str] = []
    for page in PdfReader(str(path)).pages:
        text = normalize(page.extract_text() or "")
        if text.count("....") >= 3 or text.count("…") >= 5:  # table of contents
            continue
        lines.extend(line.rstrip() for line in text.splitlines() if not _PAGE_NOISE.match(line))
    return lines


def chunk(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Pack sentences into chunks of about `size` characters, never splitting a sentence."""
    sentences = [s for s in re.split(r"(?<=。)", text) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) > size:
            chunks.append(current.strip())
            current = ""
        current += sentence
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _join(lines: list[str]) -> str:
    """PDF lines are hard-wrapped; join them, keeping breaks before list markers and 【】."""
    out = ""
    for line in lines:
        s = line.strip()
        if not s:
            out += "\n"
            continue
        if re.match(r"^(【|事例\d|\(\d+\)|[①-⑳]|※)", s) and out and not out.endswith("\n"):
            out += "\n"
        out += s
    return re.sub(r"\n{2,}", "\n", out).strip()


# ------------------------------------------------------------------------------ guidelines

# Body headings that keep their number in the extracted text (only the deepest levels do;
# the PDFs render most section numbers as list glyphs that text extraction drops).
_NUMBERED = re.compile(r"^\s*(\d+(?:-\d+){3,5})\s+([^\s(][^。]{0,58})$")
_TOC_ENTRY = re.compile(r"^\s*(?:(\d+(?:-\d+)*)\s+)?(.+?)\s*$")


def _nospace(text: str) -> str:
    return re.sub(r"\s+", "", text)


def toc_entries(path: Path) -> list[tuple[str | None, str]]:
    """(number or None, title) for every table-of-contents line, in order."""
    from pypdf import PdfReader

    entries: list[tuple[str | None, str]] = []
    pending = ""
    for page in PdfReader(str(path)).pages:
        text = normalize(page.extract_text() or "")
        if text.count("....") < 3:
            continue
        for line in text.splitlines():
            if re.search(r"\.{3,}", line):
                title = re.sub(r"\s*\.{3,}.*$", "", pending + line).strip()
                pending = ""
                if title and title != "目次":
                    m = _TOC_ENTRY.match(title)
                    entries.append((m.group(1), m.group(2)))
            elif line.strip() and not line.strip().startswith(("目次", "個人情報")):
                pending += line.strip() if pending else line
    return entries


def _is_heading_line(line: str, title: str) -> bool:
    body = _nospace(re.sub(r"^\s*\d+(?:-\d+)*\s+", "", line))
    want = _nospace(title)
    return (
        bool(body)
        and body[: min(len(want), 12)] == want[: min(len(want), 12)]
        and not body.endswith("。")
        and len(body) <= len(want) + 8
    )


def parse_guideline(
    source: PpcSource, path: Path
) -> tuple[list[Provision], list[GroupNode], list[ArticleNode]]:
    lines = pdf_lines(path)
    toc = toc_entries(path)

    # 1. Locate each TOC heading in the body, in order (a heading not found is skipped).
    boundaries: list[tuple[int, str | None, str, bool]] = []  # (line, number, title, chapter?)
    cursor = 0
    for number, title in toc:
        for i in range(cursor, len(lines)):
            if _is_heading_line(lines[i], title):
                is_chapter = number is not None and "-" not in number or title.startswith("【")
                boundaries.append((i, number, title, is_chapter))
                cursor = i + 1
                break
        else:
            log.debug("%s: TOC heading not found in body: %s", source.key, title)
    # 2. Deep numbered headings (3-5-1-1 …) that the TOC does not list.
    known = {b[0] for b in boundaries}
    for i, line in enumerate(lines):
        if i not in known and (m := _NUMBERED.match(line)) and not m.group(2).endswith("参照"):
            boundaries.append((i, m.group(1), m.group(2).strip(), False))
    boundaries.sort()

    provisions: list[Provision] = []
    groups: list[GroupNode] = []
    articles: list[ArticleNode] = []
    chapter: GroupNode | None = None
    for n, (start, number, title, is_chapter) in enumerate(boundaries):
        end = boundaries[n + 1][0] if n + 1 < len(boundaries) else len(lines)
        if is_chapter or chapter is None:
            chapter_title = f"{source.title} {number or ''} {title}".replace("  ", " ")
            chapter = GroupNode(
                id=f"{source.key}_g{len(groups) + 1:02d}",
                law_key=source.key,
                title=chapter_title,
                description="",
                article_ids=[],
            )
            groups.append(chapter)
        passages = chunk(_join(lines[start + 1 : end]))
        if not passages:
            continue  # a heading whose text sits entirely in its sub-sections
        section = f"s{n + 1:03d}"
        heading = f"{source.title} {number + ' ' if number else ''}{title}"
        ids = []
        for i, text in enumerate(passages, start=1):
            pid = f"{source.key}:{section}:{i}"
            ids.append(pid)
            provisions.append(
                _provision(source, pid, number or section, title, i, f"{heading} [{i}]", text)
            )
        article = ArticleNode(
            id=f"{source.key}_{section}",
            group_id=chapter.id,
            label=heading,
            description=f"{heading}: {passages[0][:80]}…",
            paragraph_ids=ids,
        )
        articles.append(article)
        chapter.article_ids.append(article.id)

    by_id = {a.id: a for a in articles}
    groups = [g for g in groups if g.article_ids]
    for group in groups:
        subs = "、".join(
            by_id[a].label.removeprefix(source.title).strip() for a in group.article_ids
        )
        group.description = f"{group.title}。収録項目: {subs}"
    return provisions, groups, articles


# ------------------------------------------------------------------------------ Q&A

_Q = re.compile(r"^\s*Q(\d+)-(\d+)\s*(.*)$")
_A = re.compile(r"^\s*A(\d+)-(\d+)\s*(.*)$")
_TAG = re.compile(r"^\s*\(([^()]{1,30})\)\s*$")
_NOT_A_TAG = re.compile(
    r"^(令和|平成)\s*\d+\s*年\s*\d+\s*月"
)  # "(令和3年9月追加)" is an update note
QA_GROUP_QUESTION_CHARS = 45  # per question, in a chapter (level 1) description
QA_ARTICLE_QUESTION_CHARS = 80  # per question, in a topic (level 2) description
_UPDATED = re.compile(r"\((?:令和|平成)\d+年\d+月(?:更新|追加)\)")


def parse_qa(
    source: PpcSource, path: Path
) -> tuple[list[Provision], list[GroupNode], list[ArticleNode]]:
    return parse_qa_lines(source, pdf_lines(path))


def parse_qa_lines(
    source: PpcSource, lines: list[str]
) -> tuple[list[Provision], list[GroupNode], list[ArticleNode]]:
    items: list[dict] = []
    tag = ""
    current: dict | None = None
    seen: set[str] = set()
    for line in lines:
        if (m := _TAG.match(line)) and not _NOT_A_TAG.match(m.group(1)):
            tag = m.group(1)
            continue
        if m:
            continue  # an update note; not part of the question or answer text
        if (m := _Q.match(line)) and f"{m.group(1)}-{m.group(2)}" in seen:
            m = None  # a line that starts with a reference to an earlier question
        if m:
            seen.add(f"{m.group(1)}-{m.group(2)}")
            current = {
                "num": f"{m.group(1)}-{m.group(2)}",
                "major": int(m.group(1)),
                "tag": tag,
                "q": [m.group(3)],
                "a": [],
                "in_answer": False,
            }
            items.append(current)
            continue
        if current is None:
            continue
        if (m := _A.match(line)) and m.group(1) + "-" + m.group(2) == current["num"]:
            current["in_answer"] = True
            current["a"].append(m.group(3))
        elif current["in_answer"]:
            current["a"].append(line)
        else:
            current["q"].append(line)

    provisions: list[Provision] = []
    groups: dict[str, GroupNode] = {}
    articles: dict[str, ArticleNode] = {}
    for item in items:
        question = _join(item["q"])
        answer = _UPDATED.sub("", _join(item["a"])).strip()
        if not answer:
            log.warning("Q%s has no answer text; skipped", item["num"])
            continue
        group_id = f"{source.key}_g{item['major']:02d}"
        groups.setdefault(
            group_id,
            GroupNode(
                id=group_id,
                law_key=source.key,
                title=f"{source.title} Q{item['major']}",
                description="",
                article_ids=[],
            ),
        )
        # Consecutive questions sharing a topic tag form one mid-level node.
        group = groups[group_id]
        last = articles.get(group.article_ids[-1]) if group.article_ids else None
        if last is None or not last.label.endswith(f"（{item['tag']}）"):
            article_id = f"{source.key}_{item['num']}"
            label = f"{source.title} Q{item['num']}〜（{item['tag']}）"
            last = articles[article_id] = ArticleNode(
                id=article_id, group_id=group_id, label=label, description="", paragraph_ids=[]
            )
            group.article_ids.append(article_id)
        pid = f"{source.key}:Q{item['num']}:1"
        label = f"{source.title} Q{item['num']}"
        text = f"Q{item['num']} {question}\nA{item['num']} {answer}"
        provisions.append(
            _provision(
                source,
                pid,
                f"Q{item['num']}",
                question[:60],
                1,
                label,
                text,
                caption=f"（{item['tag']}）" if item["tag"] else "",
            )
        )
        last.paragraph_ids.append(pid)

    # Descriptions list every question, not just topic names: a Q&A chapter covers many
    # specific situations, and Jev can only expand the right chapter if it can see them.
    # (Topic names alone made Jev prune the right chapter for most Q&A-only answers.)
    by_pid = {p.id: p for p in provisions}

    def question_line(pid: str, width: int) -> str:
        first = by_pid[pid].text.split("\n", 1)[0]
        return first if len(first) <= width else first[:width] + "…"

    for article in articles.values():
        lines = [question_line(p, QA_ARTICLE_QUESTION_CHARS) for p in article.paragraph_ids]
        article.description = f"{article.label}: " + " / ".join(lines)
    for group in groups.values():
        tags: list[str] = []
        for a in group.article_ids:
            t = articles[a].label.rsplit("（", 1)[-1].rstrip("）")
            if t not in tags:
                tags.append(t)
        lines = [
            question_line(p, QA_GROUP_QUESTION_CHARS)
            for a in group.article_ids
            for p in articles[a].paragraph_ids
        ]
        group.description = (
            f"{group.title}。トピック: {'、'.join(tags)}。収録質問: {' / '.join(lines)}"
        )
    return provisions, list(groups.values()), list(articles.values())


def _provision(
    source: PpcSource,
    pid: str,
    num: str,
    title: str,
    index: int,
    label: str,
    text: str,
    caption: str = "",
) -> Provision:
    return Provision(
        id=pid,
        law_key=source.key,
        law_id=source.file,
        law_title=source.title,
        law_abbrev=source.title,
        revision_id=source.file.rsplit(".", 1)[0],
        enforcement_date=None,
        article_num=num,
        article_title=title,
        caption=caption,
        paragraph_num=index,
        label=label,
        text=text,
        doc_type=source.kind,
    )


def parse_ppc(source: PpcSource, path: Path):
    return parse_qa(source, path) if source.kind == "qa" else parse_guideline(source, path)
