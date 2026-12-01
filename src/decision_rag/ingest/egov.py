"""Fetch Japanese statutes from the e-Gov 法令API v2 (https://laws.e-gov.go.jp/api/2/)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

EGOV_API = "https://laws.e-gov.go.jp/api/2"


@dataclass(frozen=True)
class LawSource:
    key: str
    law_id: str
    abbrev: str


# The Act on the Protection of Personal Information (APPI) and its implementing order and rules.
# The rules (施行規則) hold the breach-report thresholds; the Act holds the obligations.
LAWS: tuple[LawSource, ...] = (
    LawSource("appi", "415AC0000000057", "個人情報保護法"),
    LawSource("appi_order", "415CO0000000507", "個人情報保護法施行令"),
    LawSource("appi_rules", "428M60020000003", "個人情報保護法施行規則"),
    # Related statutes, added to widen the corpus beyond APPI itself.
    LawSource("mynumber", "425AC0000000027", "番号法"),
    LawSource("mynumber_order", "426CO0000000155", "番号法施行令"),
    LawSource("medinfo", "429AC0000000028", "次世代医療基盤法"),
    LawSource("medinfo_order", "430CO0000000163", "次世代医療基盤法施行令"),
    LawSource("medinfo_rules", "430M60000582001", "次世代医療基盤法施行規則"),
    LawSource("spam", "414AC0100000026", "特定電子メール法"),
    LawSource("spam_rules", "414M60000008066", "特定電子メール法施行規則"),
    LawSource("unauth_access", "411AC0000000128", "不正アクセス禁止法"),
)


def raw_path(raw_dir: Path, source: LawSource) -> Path:
    return raw_dir / f"{source.law_id}.json"


def fetch_law(source: LawSource, raw_dir: Path, *, force: bool = False) -> Path:
    """Download the currently enforced text of one law as JSON; skip if already on disk."""
    path = raw_path(raw_dir, source)
    if path.exists() and not force:
        log.info("cached %s (%s)", source.abbrev, path)
        return path
    url = f"{EGOV_API}/law_data/{source.law_id}"
    log.info("fetching %s from %s", source.abbrev, url)
    response = httpx.get(url, params={"response_format": "json"}, timeout=60.0)
    response.raise_for_status()
    data = response.json()
    if "law_full_text" not in data:
        raise ValueError(f"unexpected e-Gov response for {source.law_id}: {list(data)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path
