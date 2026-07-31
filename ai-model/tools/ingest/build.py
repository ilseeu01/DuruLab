#!/usr/bin/env python
"""Phase 1 — 공공데이터 + Google Places → places.json / place_features.json 생성.

역할 분리 (RECOMMEND-두루.md §2):
  공공데이터 = "장소의 가치"  → 방문자 수, 로컬 인증, 좌표(표준데이터), 주소·전화(향토음식점)
  Google     = "장소의 사실"  → place_id, 좌표, 도로명주소, 영업시간, 전화, 폐업 여부

저장 정책:
  place_id와 공공데이터 출처 필드는 **영구**.
  Google 출처 필드는 25일 캐시(약관 30일 한도보다 짧게) — refresh.py로 갱신.
  평점·리뷰수는 요청조차 하지 않는다.

실행:
  cd server
  python tools/ingest/build.py                 # 전체 (Google 호출 있음)
  python tools/ingest/build.py --offline       # 공공데이터만 (Google 키 없이 검증)
  python tools/ingest/build.py --limit 10      # 소수만 (비용 확인용)
  python tools/ingest/build.py --no-discover   # 카페·쇼핑 보강 생략
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.ingest.areas import AREA_QUERY_NAME, area_of  # noqa: E402
from tools.ingest.google_places import (  # noqa: E402
    GooglePlace,
    PlacesClient,
    QuotaError,
    google_key,
    load_env,
)
from tools.ingest.sources import SourceRecord, load_all, normalize_name  # noqa: E402

SERVER_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = SERVER_DIR.parent
SEED_DIR = SERVER_DIR / "seed"
REVIEW_DIR = SERVER_DIR / "data" / "review"
CACHE_DIR = SERVER_DIR / "data" / "cache" / "google_places"

# --- Google primaryType → API-두루.md §1.2 category -------------------------
_CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("cafe", ("cafe", "coffee_shop", "bakery", "tea_house", "dessert_shop", "ice_cream_shop")),
    ("market", ("market", "farmers_market", "supermarket", "grocery_store", "fish_market")),
    ("lodging", ("hotel", "lodging", "guest_house", "resort_hotel", "motel", "hostel")),
    ("shop", ("store", "shopping_mall", "department_store", "gift_shop", "clothing_store",
              "book_store", "souvenir_store", "convenience_store")),
    ("food", ("restaurant", "food", "meal_takeaway", "meal_delivery", "bar", "pub", "food_court")),
    ("attraction", ("tourist_attraction", "museum", "art_gallery", "aquarium", "zoo", "park",
                    "national_park", "hiking_area", "beach", "historical_landmark",
                    "cultural_landmark", "monument", "observation_deck", "botanical_garden",
                    "amusement_park", "water_park", "spa", "hot_spring", "garden",
                    "natural_feature", "scenic_spot", "campground", "wildlife_park",
                    "mountain_peak", "hiking_trail", "waterfall", "cave", "island",
                    "scenic_point", "plaza", "beach_resort")),
]

# 실내/실외 규칙. 애매한 타입은 여기에 넣지 않고 월별 변동으로 추정한다.
_INDOOR_TRUE = {"museum", "art_gallery", "aquarium", "cafe", "coffee_shop", "bakery", "restaurant",
                "shopping_mall", "department_store", "store", "book_store", "movie_theater",
                "library", "spa", "market", "supermarket", "food_court", "clothing_store"}
_INDOOR_FALSE = {"park", "national_park", "hiking_area", "beach", "botanical_garden", "garden",
                 "campground", "zoo", "natural_feature", "scenic_spot", "wildlife_park",
                 "observation_deck", "mountain_peak", "hiking_trail", "waterfall",
                 "island", "scenic_point", "plaza", "beach_resort"}

_STAY_MIN = {"attraction": 90, "food": 45, "cafe": 50, "market": 60, "shop": 60, "etc": 60}

# 임시 theme_tags 매핑. Phase 1.5의 Claude 태깅이 이 값을 덮어쓴다.
_THEME_BY_TYPE: list[tuple[tuple[str, ...], list[str]]] = [
    (("park", "national_park", "hiking_area", "beach", "botanical_garden", "garden",
      "natural_feature", "scenic_spot", "observation_deck"), ["nature"]),
    (("museum", "art_gallery", "historical_landmark", "cultural_landmark", "monument"), ["package"]),
    (("aquarium", "zoo", "amusement_park", "water_park", "wildlife_park"), ["activity"]),
    (("spa", "hot_spring"), ["resort"]),
]
_THEME_BY_CATEGORY = {"cafe": ["cafe"], "food": ["food"], "market": ["food", "package"],
                      "shop": ["package"], "attraction": ["nature"]}

# 카페·쇼핑 보강 검색어 (온보딩 스타일 중 공공데이터가 못 채우는 둘)
_DISCOVERY = {
    "cafe": ("카페", "디저트 카페"),
    "shop": ("기념품 가게", "특산물 매장"),
}


def category_of(place: GooglePlace | None, kind: str) -> str:
    """Google 타입으로 카테고리를 정한다. Google이 없으면 공공데이터 종류를 쓴다."""
    if place is not None:
        types = [place.primary_type or ""] + place.types
        for category, tokens in _CATEGORY_RULES:
            if any(t in tokens for t in types):
                return category
    return "food" if kind == "food" else "attraction"


def infer_indoor(
    place: GooglePlace | None, category: str, monthly: list[float]
) -> tuple[bool | None, str]:
    """(indoor, 근거). 판정 못 하면 (None, 'unknown') — 중립값으로 처리된다."""
    if place is not None:
        types = set([place.primary_type or ""] + place.types)
        if types & _INDOOR_FALSE:
            return False, "google_type_outdoor"
        if types & _INDOOR_TRUE:
            return True, "google_type_indoor"

    # 월별 방문 변동: 겨울/여름 비가 낮으면 야외 성향이다.
    if len(monthly) == 12 and sum(monthly) > 0:
        winter = [monthly[11], monthly[0], monthly[1]]
        summer = [monthly[6], monthly[7]]
        if min(summer) > 0:
            ratio = statistics.mean(winter) / statistics.mean(summer)
            if ratio < 0.55:
                return False, f"seasonality({ratio:.2f})"
            if ratio > 0.85:
                return True, f"seasonality({ratio:.2f})"
            return None, f"seasonality_ambiguous({ratio:.2f})"

    if category in ("cafe", "food", "shop", "market"):
        return True, "category_default"
    return None, "unknown"


def theme_tags_for(place: GooglePlace | None, category: str) -> list[str]:
    if place is not None:
        types = set([place.primary_type or ""] + place.types)
        for tokens, tags in _THEME_BY_TYPE:
            if types & set(tokens):
                return list(tags)
    return list(_THEME_BY_CATEGORY.get(category, []))


def build_place(
    record: SourceRecord, place: GooglePlace | None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
    """(places.json 항목, place_features.json 항목, 출처 기록). 필수 필드 없으면 None."""
    # VisitJeju가 카테고리를 알려주면 그걸 쓴다 (Google 타입 추정보다 정확하다)
    category = record.api_category or category_of(place, record.kind)

    # 좌표·주소는 공공 출처를 우선한다 — 영구 저장이 가능하기 때문.
    lat = record.lat if record.lat is not None else (place.lat if place else None)
    lng = record.lng if record.lng is not None else (place.lng if place else None)
    # Google 주소는 도로명 형태일 때만 받는다 — 자연 명소에는 서술형 주소가 온다.
    address = record.address or (place.road_address if place else None)
    phone = record.phone or (place.phone if place else None)

    if lat is None or lng is None or not address:
        return None  # 목적지 카드를 만들 수 없는 POI는 시드에 넣지 않는다 (PRD KR2)

    place_id = f"plc_{normalize_name(record.name)[:24]}"
    # indoor: VisitJeju 태그 판정이 가장 신뢰도 높다 → Google 타입 → 월별 변동
    if record.indoor is not None:
        indoor, indoor_reason = record.indoor, f"visitjeju:{record.indoor_reason}"
    else:
        indoor, indoor_reason = infer_indoor(place, category, record.monthly_total)

    entry: dict[str, Any] = {
        "id": place_id,
        "name_ko": record.name,
        "name_i18n": record.names_i18n.get("zh") or record.name,
        "addr_road_ko": address,
        "lat": round(float(lat), 6),
        "lng": round(float(lng), 6),
        "category": category,
        "indoor": indoor,
        "open_hours": (place.open_hours if place else []) or [],
        "closed_dates": [],
        "payment": [],  # 소상공인 등록(PRD F7) 또는 현장 확인으로 채운다
        "is_local_partner": record.is_local_partner,
        "summary_i18n": (record.descriptions_i18n.get("zh")
                         or record.signature_menu or ""),
        "phone": phone,
    }

    total_visitors = (record.foreign_visitors or 0) + (record.domestic_visitors or 0)
    features: dict[str, Any] = {
        "area": area_of(address, record.name),
        "theme_tags": record.theme_tags or theme_tags_for(place, category),
        "companion_tags": list(record.companion_tags),
        "season_tags": list(record.season_tags),
        # 신경망 아이템 타워의 입력 텍스트. 이름·설명·원본 태그를 한 문장으로 합친다 —
        # 태그가 없는 장소도 이름·설명만으로 임베딩되므로 콜드스타트가 처리된다.
        "search_text": " / ".join(
            part for part in (
                record.name,
                record.descriptions_i18n.get("ko") or record.signature_menu or "",
                ", ".join(record.raw_tags),
            ) if part
        ),
        "pet_friendly": record.pet_friendly,
        "bookable": record.bookable,
        # 원본 stay_minutes(소스별 상수 60/90)를 쓰지 않는다 — visitjeju.py 주석 참조
        "avg_stay_min": record.estimated_stay_min or _STAY_MIN.get(category, 60),
        # popularity 입력은 **총 방문자**다. 외국인 통계는 26곳뿐이라 그것만 쓰면
        # 내국인 39만인 곳이 중립값으로 떨어져 오히려 불리해진다.
        # "외국인이 실제로 가는가"는 아래 foreigner_ratio가 별도 피처로 담당한다.
        "annual_visitors": total_visitors or None,
        "foreign_visitors": record.foreign_visitors or None,
        "foreigner_ratio": (
            round(record.foreign_visitors / total_visitors, 4)
            if record.foreign_visitors and total_visitors
            else None
        ),
        "visitors_year": record.visitors_year,
        "bubble_score": 0.0,
        "permanently_closed": bool(place and place.permanently_closed),
        "hours_checked_days_ago": 0 if place else None,
    }

    provenance = {
        "sources": record.sources,
        "google_place_id": place.place_id if place else None,
        "google_fetched_at": datetime.now(timezone.utc).isoformat() if place else None,
        "fields": {
            "lat_lng": "public" if record.lat is not None else ("google" if place else None),
            "addr_road_ko": "public" if record.address else ("google" if place else None),
            "phone": "public" if record.phone else ("google" if place else None),
            "open_hours": "google" if place and place.open_hours else None,
            "indoor": indoor_reason,
            "theme_tags": "visitjeju_tags" if record.theme_tags else "provisional_rule",
            "companion_tags": "visitjeju_tags" if record.companion_tags else None,
            "avg_stay_min": record.stay_reason or "category_default",
            "name_i18n": "visitjeju" if record.names_i18n.get("zh") else None,
        },
    }
    return entry, features, provenance


def discover_extra(client: PlacesClient, existing_ids: set[str], per_query: int) -> list[GooglePlace]:
    """카페·쇼핑 보강. 권역별로 검색해 한 지역에 몰리지 않게 한다."""
    found: dict[str, GooglePlace] = {}
    for area, area_name in AREA_QUERY_NAME.items():
        for keywords in _DISCOVERY.values():
            for keyword in keywords:
                for place in client.search_text(f"{area_name} {keyword}", max_results=per_query):
                    if not place.address or "제주" not in place.address:
                        continue
                    if place.permanently_closed or place.place_id in existing_ids:
                        continue
                    found.setdefault(place.place_id, place)
    return list(found.values())


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 시드 빌드")
    parser.add_argument("--offline", action="store_true", help="Google 호출 없이 공공데이터만")
    parser.add_argument("--limit", type=int, help="공공 POI 중 N개만 처리 (비용 확인용)")
    parser.add_argument("--no-discover", action="store_true", help="카페·쇼핑 보강 생략")
    parser.add_argument("--per-query", type=int, default=10, help="보강 검색어당 최대 결과")
    parser.add_argument("--google-all", action="store_true",
                        help="주소·좌표가 이미 있어도 Google을 조회한다(영업시간 확보용, 느림)")
    args = parser.parse_args()

    records, summary = load_all()
    print(f"공공데이터 {summary['counts']['merged']}곳 로드")
    for key, value in summary["counts"].items():
        print(f"  {key:16s} {value}")
    print(f"  공공 좌표 있음   {summary['with_public_coords']}")
    print(f"  공공 주소 있음   {summary['with_public_address']}")
    print(f"  외국인 통계 있음 {summary['with_foreign_visitors']}")

    client: PlacesClient | None = None
    if not args.offline:
        try:
            client = PlacesClient(google_key(load_env(REPO_DIR / ".env")), CACHE_DIR)
        except QuotaError as exc:
            print(f"\n❌ Google 키 문제: {exc}\n   --offline 로 공공데이터만 빌드할 수 있다.")
            return 2

    targets = records[: args.limit] if args.limit else records
    places: dict[str, dict[str, Any]] = {}
    features: dict[str, dict[str, Any]] = {}
    sources_out: dict[str, dict[str, Any]] = {}
    dropped: list[tuple[str, str]] = []
    resolved_ids: set[str] = set()

    print(f"\n[1/3] 공공 POI {len(targets)}곳 해소" + (" (offline)" if args.offline else ""))
    for index, record in enumerate(targets, 1):
        place = None
        # 공공 출처로 주소·좌표가 모두 있으면 Google 조회를 건너뛴다.
        # 영업시간은 못 얻지만, 없으면 is_open_at이 통과시키므로 후보에서 빠지지 않는다.
        needs_google = args.google_all or record.lat is None or not record.address
        if client is not None and needs_google:
            try:
                place = client.resolve(record.name, record.address)
            except QuotaError as exc:
                print(f"\n❌ Google 호출 중단: {exc}")
                return 2
            if place is not None:
                resolved_ids.add(place.place_id)
        built = build_place(record, place)
        if built is None:
            dropped.append((record.name, "좌표 또는 주소 없음"))
            continue
        entry, feature, provenance = built
        places[entry["id"]] = entry
        features[entry["id"]] = feature
        sources_out[entry["id"]] = provenance
        if index % 200 == 0:
            print(f"  {index}/{len(targets)} 처리 (API {client.api_calls if client else 0}회)")

    if client is not None and not args.no_discover:
        print("\n[2/3] 카페·쇼핑 보강 검색")
        extra = discover_extra(client, resolved_ids, args.per_query)
        print(f"  후보 {len(extra)}곳")
        for place in extra:
            record = SourceRecord(
                name=place.name,
                kind="food" if (place.primary_type or "").endswith("restaurant") else "attraction",
                sources=["google_discovery"],
            )
            built = build_place(record, place)
            if built is None:
                continue
            entry, feature, provenance = built
            if entry["id"] in places:
                continue
            places[entry["id"]] = entry
            features[entry["id"]] = feature
            sources_out[entry["id"]] = provenance
    else:
        print("\n[2/3] 보강 검색 생략")

    print("\n[3/3] 파일 쓰기")
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    (SEED_DIR / "places.json").write_text(
        json.dumps(list(places.values()), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (SEED_DIR / "place_features.json").write_text(
        json.dumps(features, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (SEED_DIR / "place_sources.json").write_text(
        json.dumps(sources_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # indoor 검수표 — 사람이 눈으로 확인할 대상만 골라 낸다
    with (REVIEW_DIR / "indoor_review.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["place_id", "이름", "카테고리", "indoor(추정)", "근거", "확인(O/X)"])
        for pid, entry in places.items():
            reason = sources_out[pid]["fields"]["indoor"]
            if reason.startswith("google_type"):
                continue  # 타입으로 확정된 건 검수 불필요
            writer.writerow([pid, entry["name_ko"], entry["category"], entry["indoor"], reason, ""])

    by_category: dict[str, int] = {}
    for entry in places.values():
        by_category[entry["category"]] = by_category.get(entry["category"], 0) + 1
    unknown_indoor = sum(1 for e in places.values() if e["indoor"] is None)
    no_hours = sum(1 for e in places.values() if not e["open_hours"])
    with_area = sum(1 for f in features.values() if f["area"])

    print(f"\n== 결과 ==")
    print(f"  places.json          {len(places)}곳")
    print(f"  카테고리별           {dict(sorted(by_category.items(), key=lambda kv: -kv[1]))}")
    print(f"  로컬 파트너          {sum(1 for e in places.values() if e['is_local_partner'])}")
    print(f"  권역 판정됨          {with_area}/{len(places)}")
    print(f"  indoor 미판정        {unknown_indoor} (검수표: data/review/indoor_review.csv)")
    print(f"  영업시간 없음        {no_hours}")
    print(f"  외국인 통계 있음     {sum(1 for f in features.values() if f['annual_visitors'])}")
    if client is not None:
        print(f"  Google API 호출      {client.api_calls}회 (캐시 히트 {client.cache_hits})")
    if dropped:
        print(f"\n  제외 {len(dropped)}곳 (좌표/주소 없음):")
        for name, reason in dropped[:10]:
            print(f"    · {name} — {reason}")
        if len(dropped) > 10:
            print(f"    … 외 {len(dropped) - 10}곳")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
