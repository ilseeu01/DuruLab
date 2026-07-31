"""내려받은 공공데이터 4개 파일 파서.

여기서 나오는 주소·전화·좌표는 **공공데이터 출처라 영구 저장이 가능하다.**
Google Places에서 온 같은 필드는 30일 캐시 제약을 받는다 — 그래서 출처를 구분해 기록한다.

입력 (repo 루트의 data/):
  주요관광지점 입장객(2004.07 이후)_*.xls   제주 관광지 36곳, 2023~2025 월별, 내/외국인 분리
  제주특별자치도_내국인관광지입장객수추이.csv   관광지 50곳, 2009~2024 월별 (내국인만)
  전국관광지정보표준데이터.csv                제주 13곳, 좌표 포함
  제주특별자치도_향토음식점지정현황_*.csv       62곳, 주소·전화 포함, 좌표 없음
"""

from __future__ import annotations

import csv
import glob
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import xlrd

DATA_DIR = Path(__file__).resolve().parents[3] / "data"

# 공공 CSV는 대부분 CP949다. UTF-8 BOM도 대비한다.
_ENCODINGS = ("cp949", "utf-8-sig", "utf-8")


@dataclass(slots=True)
class SourceRecord:
    """한 장소에 대해 공공데이터가 알려주는 것 전부."""

    name: str
    kind: str  # "attraction" | "food"
    sources: list[str] = field(default_factory=list)

    # 공공 출처 필드 — 영구 저장 가능
    address: str | None = None
    phone: str | None = None
    lat: float | None = None
    lng: float | None = None
    is_local_partner: bool = False
    signature_menu: str | None = None

    # 방문객 통계
    foreign_visitors: int | None = None  # 최근 완전연도 외국인
    domestic_visitors: int | None = None  # 최근 완전연도 내국인
    visitors_year: str | None = None
    monthly_total: list[float] = field(default_factory=list)  # 최근 완전연도 12개월 합계

    # VisitJeju 태그에서 유도한 라벨 (visitjeju.py 참조)
    names_i18n: dict[str, str] = field(default_factory=dict)  # lang → 이름
    descriptions_i18n: dict[str, str] = field(default_factory=dict)
    companion_tags: list[str] = field(default_factory=list)
    theme_tags: list[str] = field(default_factory=list)
    season_tags: list[str] = field(default_factory=list)
    indoor: bool | None = None
    indoor_reason: str | None = None
    estimated_stay_min: int | None = None
    stay_reason: str | None = None
    raw_tags: list[str] = field(default_factory=list)  # ko 원본 태그 (임베딩 텍스트용)
    pet_friendly: bool = False
    bookable: bool = False
    image: str | None = None
    detail_url: str | None = None
    api_category: str | None = None  # VisitJeju가 정해준 카테고리


def normalize_name(raw: str) -> str:
    """소스 간 이름 매칭용 정규화 키. 최종 표시명으로는 쓰지 않는다."""
    s = re.sub(r"\(주\)|주식회사|제주특별자치도|제주도(?!립)", "", raw)
    return re.sub(r"[\s()（）·\-,.’'\"]", "", s)


def _read_csv(path: Path) -> list[dict[str, str]]:
    for enc in _ENCODINGS:
        try:
            with path.open(encoding=enc, newline="") as handle:
                return list(csv.DictReader(handle))
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"인코딩을 못 찾았다: {path}")


def _find(pattern: str) -> Path | None:
    hits = sorted(DATA_DIR.glob(pattern))
    return hits[-1] if hits else None


def _to_int(value: Any) -> int | None:
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None
    return int(number) if number > 0 else None


# ---------------------------------------------------------------------------
# 1. 주요관광지점 입장객 (xls) — 유일하게 외국인 수를 분리해 주는 소스
# ---------------------------------------------------------------------------


def parse_visitor_xls(path: Path) -> dict[str, dict[str, Any]]:
    """{정규화이름: {display, 시군구, by_kind: {내국인|외국인|합계: {year: {total, months}}}}}"""
    sheet = xlrd.open_workbook(str(path)).sheet_by_index(0)

    # 0행에 연도 라벨(병합 셀이라 앞으로 채워야 함), 1행에 '인원계'/'YYYY년 MM월'
    year_at: list[str] = []
    current = ""
    for c in range(sheet.ncols):
        label = str(sheet.cell_value(0, c)).strip()
        if re.fullmatch(r"\d{4}년", label):
            current = label[:4]
        year_at.append(current)

    year_blocks: dict[str, dict[str, Any]] = {}
    for c in range(sheet.ncols):
        sub = str(sheet.cell_value(1, c)).strip()
        year = year_at[c]
        if not year:
            continue
        block = year_blocks.setdefault(year, {"total_col": None, "month_cols": []})
        if sub == "인원계":
            block["total_col"] = c
        elif re.fullmatch(r"\d{4}년\s*\d{2}월", sub):
            block["month_cols"].append(c)

    places: dict[str, dict[str, Any]] = {}
    for r in range(2, sheet.nrows):
        name = str(sheet.cell_value(r, 2)).strip()
        kind = str(sheet.cell_value(r, 3)).strip()
        if not name or not kind:
            continue
        entry = places.setdefault(
            normalize_name(name),
            {"display": name, "sigungu": str(sheet.cell_value(r, 1)).strip(), "by_kind": {}},
        )
        per_year: dict[str, Any] = {}
        for year, block in year_blocks.items():
            total = _to_int(sheet.cell_value(r, block["total_col"])) if block["total_col"] else None
            months = [sheet.cell_value(r, c) or 0.0 for c in block["month_cols"]]
            per_year[year] = {"total": total, "months": months}
        entry["by_kind"][kind] = per_year
    return places


def latest_complete_year(per_year: dict[str, Any]) -> str | None:
    """월 12개가 모두 채워진 가장 최근 연도. 진행 중인 연도를 인기도로 쓰면 과소평가된다."""
    for year in sorted(per_year, reverse=True):
        data = per_year[year]
        months = data.get("months") or []
        if data.get("total") and len(months) == 12 and sum(1 for m in months if m) >= 10:
            return year
    return None


# ---------------------------------------------------------------------------
# 2~4. CSV 소스
# ---------------------------------------------------------------------------


def parse_trend_csv(path: Path) -> dict[str, dict[str, Any]]:
    """제주허브 내국인 추이 → {정규화이름: {display, by_month: {YYYY.MM: 인원}}}"""
    out: dict[str, dict[str, Any]] = {}
    for row in _read_csv(path):
        name = (row.get("관광지명") or "").strip()
        if not name:
            continue
        entry = out.setdefault(normalize_name(name), {"display": name, "by_month": {}})
        count = _to_int(row.get("관광객수"))
        if count:
            entry["by_month"][(row.get("날짜") or "").strip()] = count
    return out


def parse_standard_csv(path: Path) -> dict[str, dict[str, Any]]:
    """전국관광지정보표준데이터 → 제주만. 좌표가 공공 출처로 들어오는 유일한 소스."""
    out: dict[str, dict[str, Any]] = {}
    for row in _read_csv(path):
        addr = (row.get("소재지도로명주소") or "").strip() or (row.get("소재지지번주소") or "").strip()
        if "제주" not in addr:
            continue
        name = (row.get("관광지명") or "").strip()
        if not name:
            continue
        try:
            lat, lng = float(row["위도"]), float(row["경도"])
        except (KeyError, TypeError, ValueError):
            lat = lng = None
        out[normalize_name(name)] = {
            "display": name,
            # 도로명이 없으면 지번주소를 쓴다. 기사에게 보여주는 용도로는 지번도 통한다.
            "address": ((row.get("소재지도로명주소") or "").strip()
                        or (row.get("소재지지번주소") or "").strip() or None),
            "lat": lat,
            "lng": lng,
        }
    return out


def parse_local_food_csv(path: Path) -> dict[str, dict[str, Any]]:
    """향토음식점 지정현황 → is_local_partner 후보. 주소·전화가 공공 출처."""
    out: dict[str, dict[str, Any]] = {}
    for row in _read_csv(path):
        name = (row.get("업소명") or "").strip()
        if not name:
            continue
        out[normalize_name(name)] = {
            "display": name,
            "address": (row.get("소재지") or "").strip() or None,
            "phone": (row.get("연락처") or "").strip() or None,
            "signature_menu": (row.get("향토음식 주메뉴") or "").strip() or None,
        }
    return out


# ---------------------------------------------------------------------------
# 통합
# ---------------------------------------------------------------------------


def load_all() -> tuple[list[SourceRecord], dict[str, Any]]:
    """4개 파일을 읽어 장소별 레코드로 합친다. (레코드, 통계요약) 반환."""
    paths = {
        "visitor_xls": _find("주요관광지점 입장객*.xls"),
        "trend_csv": _find("*내국인관광지입장객수추이*.csv"),
        "standard_csv": _find("전국관광지정보표준데이터*.csv"),
        "local_food_csv": _find("*향토음식점지정현황*.csv"),
    }
    missing = [k for k, v in paths.items() if v is None]

    visitors = parse_visitor_xls(paths["visitor_xls"]) if paths["visitor_xls"] else {}
    trend = parse_trend_csv(paths["trend_csv"]) if paths["trend_csv"] else {}
    standard = parse_standard_csv(paths["standard_csv"]) if paths["standard_csv"] else {}
    local_food = parse_local_food_csv(paths["local_food_csv"]) if paths["local_food_csv"] else {}

    records: dict[str, SourceRecord] = {}

    def get(key: str, display: str, kind: str, source: str) -> SourceRecord:
        rec = records.get(key)
        if rec is None:
            rec = SourceRecord(name=display, kind=kind)
            records[key] = rec
        if source not in rec.sources:
            rec.sources.append(source)
        return rec

    # 관광지: 입장객 xls (외국인 수 있음)
    for key, data in visitors.items():
        rec = get(key, data["display"], "attraction", "visitor_xls")
        foreign = data["by_kind"].get("외국인", {})
        domestic = data["by_kind"].get("내국인", {})
        total = data["by_kind"].get("합계", {})
        year = latest_complete_year(total) or latest_complete_year(foreign)
        if year:
            rec.visitors_year = year
            rec.foreign_visitors = (foreign.get(year) or {}).get("total")
            rec.domestic_visitors = (domestic.get(year) or {}).get("total")
            rec.monthly_total = list((total.get(year) or {}).get("months") or [])

    # 관광지: 제주허브 추이 (내국인만) — xls에 없는 곳을 채운다
    for key, data in trend.items():
        rec = get(key, data["display"], "attraction", "trend_csv")
        if rec.domestic_visitors is not None:
            continue  # xls 값이 더 최신이므로 덮지 않는다
        by_month = data["by_month"]
        years = sorted({m.split(".")[0] for m in by_month if "." in m}, reverse=True)
        for year in years:
            months = {m: v for m, v in by_month.items() if m.startswith(year)}
            if len(months) >= 10:
                rec.domestic_visitors = sum(months.values())
                rec.visitors_year = year
                rec.monthly_total = [months.get(f"{year}.{i:02d}", 0) for i in range(1, 13)]
                break

    # 관광지: 표준데이터 (좌표·도로명주소 — 공공)
    for key, data in standard.items():
        rec = get(key, data["display"], "attraction", "standard_csv")
        rec.address = rec.address or data["address"]
        if rec.lat is None and data["lat"] is not None:
            rec.lat, rec.lng = data["lat"], data["lng"]

    # 음식점: 향토음식점 (주소·전화 — 공공)
    for key, data in local_food.items():
        rec = get(key, data["display"], "food", "local_food_csv")
        rec.kind = "food"
        rec.is_local_partner = True
        rec.address = rec.address or data["address"]
        rec.phone = rec.phone or data["phone"]
        rec.signature_menu = data["signature_menu"]

    # --- VisitJeju/탐나오 spots.json 병합 ---------------------------------
    # 주소·좌표가 제주관광공사 공식 출처라 **영구 저장 가능**하다.
    # 그래서 이 1,672곳은 Google 조회 없이도 목적지 카드를 만들 수 있다.
    from tools.ingest.visitjeju import load_spots

    spots, spot_summary = load_spots()
    for spot in spots:
        ko_name = spot.names.get("ko") or next(iter(spot.names.values()), "")
        if not ko_name:
            continue
        key = normalize_name(ko_name)
        kind = "food" if spot.api_category in ("food", "cafe") else "attraction"
        rec = get(key, ko_name, kind, f"visitjeju:{spot.source}")

        rec.address = rec.address or spot.address
        rec.phone = rec.phone or spot.phone
        if rec.lat is None and spot.lat is not None:
            rec.lat, rec.lng = spot.lat, spot.lng

        rec.names_i18n = rec.names_i18n or dict(spot.names)
        rec.descriptions_i18n = rec.descriptions_i18n or dict(spot.descriptions)
        rec.companion_tags = rec.companion_tags or list(spot.companion_tags)
        rec.theme_tags = rec.theme_tags or list(spot.theme_tags)
        rec.season_tags = rec.season_tags or list(spot.season_tags)
        if rec.indoor is None:
            rec.indoor, rec.indoor_reason = spot.indoor, spot.indoor_reason
        if rec.estimated_stay_min is None:
            rec.estimated_stay_min, rec.stay_reason = spot.estimated_stay_min, spot.stay_reason
        rec.raw_tags = rec.raw_tags or list(spot.tags.get('ko', []))
        rec.pet_friendly = rec.pet_friendly or spot.pet_friendly
        rec.bookable = rec.bookable or spot.bookable
        rec.image = rec.image or spot.image
        rec.detail_url = rec.detail_url or spot.detail_url
        rec.api_category = rec.api_category or spot.api_category

    summary = {
        "files": {k: (v.name if v else None) for k, v in paths.items()},
        "visitjeju": spot_summary,
        "missing_files": missing,
        "counts": {
            "visitor_xls": len(visitors),
            "trend_csv": len(trend),
            "standard_csv": len(standard),
            "local_food_csv": len(local_food),
            "visitjeju_spots": len(spots),
            "merged": len(records),
        },
        "with_public_coords": sum(1 for r in records.values() if r.lat is not None),
        "with_public_address": sum(1 for r in records.values() if r.address),
        "with_foreign_visitors": sum(1 for r in records.values() if r.foreign_visitors),
        "local_partners": sum(1 for r in records.values() if r.is_local_partner),
        "with_companion_tags": sum(1 for r in records.values() if r.companion_tags),
        "with_theme_tags": sum(1 for r in records.values() if r.theme_tags),
        "with_zh_name": sum(1 for r in records.values() if r.names_i18n.get("zh")),
        "indoor_known": sum(1 for r in records.values() if r.indoor is not None),
    }
    return list(records.values()), summary
