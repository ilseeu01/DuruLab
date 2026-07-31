"""VisitJeju/탐나오 spots.json 파서 + 태그 → 라벨 유도.

이 파일이 하는 일의 핵심은 **태그를 지도학습 라벨로 바꾸는 것**이다.
data/spots.json의 ko 레코드에는 장소당 평균 5.8개 태그가 붙어 있고,
그 태그가 온보딩 입력과 거의 1:1로 대응한다:

  커플 304 · 친구 287 · 아이 201 · 어린이 182 · 혼자 154 · 부모 143  → Companion
  실내관광지 118 · 실내 78                                        → indoor
  자연경관 425 · 문화관광 203 · 휴식/힐링 116 · 액티비티 126          → 여행 스타일
  무장애관광 131                                                 → parents 적합
  맑음 310 · 흐림 99                                             → 날씨 민감도

그래서 companion_tags/indoor/theme_tags를 규칙이나 LLM 없이 실데이터로 채울 수 있다.

주의 — stay_minutes는 쓰지 않는다:
  원본은 source별 상수다(visitjeju 60 / 탐나오 90). 태그로 판단 가능한 668곳 중
  605곳(90%)이 이 값과 어긋난다 — 오름·올레길은 더 길고 포토스팟은 훨씬 짧다.
  방향이 반대라서 그냥 쓰면 하루 일정에 들어가는 장소 수가 어긋난다.
  대신 태그 기반으로 estimated_stay_min을 파생한다.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parents[3] / "data"

# 표시·검색에 쓸 언어 (API-두루.md의 locale과 대응)
LANGS = ("ko", "zh", "en", "ja")

# --- 태그 → Companion (온보딩 6개) -----------------------------------------
_COMPANION_TAGS: dict[str, tuple[str, ...]] = {
    "solo": ("혼자", "혼행", "나홀로", "혼저옵서개"),
    "couple": ("커플", "연인", "데이트"),
    "friends": ("친구", "우정"),
    "family": ("아이", "어린이", "가족", "유아", "키즈", "아이동반"),
    "parents": ("부모", "어르신", "효도", "무장애관광", "무장애"),
    "group": ("단체", "워크숍", "수학여행"),
}

# --- 태그 → 여행 스타일 (온보딩 6개: package/food/resort/activity/nature/cafe) ---
_THEME_TAGS: dict[str, tuple[str, ...]] = {
    # ⚠ 2글자 이하 키워드는 부분일치 오탐을 낸다 — "회"가 '피로회복'에 걸려
    #   족욕 스파를 food로 분류한 사고가 있었다. 최소 2글자 + 모호한 것은 제외한다.
    "nature": ("자연경관", "오름", "해변", "폭포", "곶자왈", "동굴", "일몰", "일출",
               "바다", "생태", "습지", "해수욕장", "걷기/등산", "올레길", "경관/포토",
               "포토스팟", "전망대"),
    "activity": ("액티비티", "레저/체험", "체험", "체험관광", "테마공원", "워터파크", "스포츠",
                 "카트", "승마", "낚시", "요트", "다이빙", "서핑", "골프", "레저"),
    "package": ("문화관광", "역사유적", "문화유적지", "박물관", "미술관", "전시", "기념관",
                "유적지", "사적지", "세계문화유산", "테마파크"),
    "resort": ("휴식/힐링", "힐링", "휴양", "스파", "온천", "찜질", "명상", "요가", "웰니스",
               "치유", "족욕"),
    "food": ("맛집", "향토음식", "먹거리", "음식", "식당", "흑돼지", "해산물", "횟집", "물회"),
    "cafe": ("카페", "디저트", "베이커리", "커피", "브런치", "빵집", "로스터리"),
}

# --- 실내/실외 --------------------------------------------------------------
_INDOOR_TAGS = ("실내", "실내관광지", "박물관", "미술관", "전시", "아쿠아리움", "수족관",
                "찜질", "스파", "실내체험", "카페", "공연장", "영화관")
_OUTDOOR_TAGS = ("자연경관", "오름", "해변", "폭포", "해수욕장", "걷기/등산", "올레길",
                 "야외", "공원", "숲", "곶자왈", "캠핑", "전망대", "일몰", "일출")

# --- 체류시간 보정 (분). 위에서 아래로 첫 매칭을 쓴다 ------------------------
_STAY_RULES: tuple[tuple[int, tuple[str, ...]], ...] = (
    (100, ("걷기/등산", "올레길", "등산", "트레킹", "오름", "도보여행")),
    (90, ("테마공원", "테마파크", "워터파크", "박물관", "미술관", "수족관", "아쿠아리움",
          "체험관광", "레저/체험", "해수욕장", "골프")),
    (75, ("스파", "찜질", "온천", "웰니스", "족욕", "공연")),
    (25, ("포토스팟", "경관/포토", "전망대", "조형물", "등대")),
)
_STAY_BY_CATEGORY = {"food": 45, "wellness": 75, "beach": 90, "activity": 90,
                     "culture": 75, "nature": 60, "attraction": 60}

# --- 계절·날씨 --------------------------------------------------------------
_SEASON_TAGS = {"spring": ("봄",), "summer": ("여름",), "autumn": ("가을",),
                "winter": ("겨울",), "all": ("사계절",)}

# --- VisitJeju category → API-두루.md §1.2 category -------------------------
_CATEGORY_MAP = {
    "nature": "attraction", "activity": "attraction", "culture": "attraction",
    "attraction": "attraction", "beach": "attraction", "food": "food", "wellness": "etc",
}


@dataclass(slots=True)
class SpotRecord:
    """spots.json의 한 장소 (4개 언어를 합친 것)."""

    spot_id: str
    source: str  # visitjeju | tamnao
    category: str  # VisitJeju 원본 카테고리
    names: dict[str, str] = field(default_factory=dict)  # lang → 이름
    descriptions: dict[str, str] = field(default_factory=dict)
    tags: dict[str, list[str]] = field(default_factory=dict)  # lang → 태그 목록
    address: str | None = None
    phone: str | None = None
    lat: float | None = None
    lng: float | None = None
    image: str | None = None
    detail_url: str | None = None
    bookable: bool = False
    dist_jeju_km: float | None = None

    # 태그에서 유도한 라벨
    companion_tags: list[str] = field(default_factory=list)
    theme_tags: list[str] = field(default_factory=list)
    season_tags: list[str] = field(default_factory=list)
    indoor: bool | None = None
    indoor_reason: str = "unknown"
    estimated_stay_min: int = 60
    stay_reason: str = "default"
    pet_friendly: bool = False

    @property
    def api_category(self) -> str:
        """카페는 VisitJeju가 food로 뭉쳐놨으니 태그·이름으로 분리한다."""
        if self.category == "food":
            blob = f"{self.names.get('ko', '')} {' '.join(self.tags.get('ko', []))}"
            if any(k in blob for k in ("카페", "커피", "디저트", "베이커리", "빵")):
                return "cafe"
            return "food"
        return _CATEGORY_MAP.get(self.category, "etc")


def split_tags(raw: str | None) -> list[str]:
    """'걷기/등산,봄,가을' 또는 전각 콤마 구분을 목록으로. 슬래시는 유지한다
    ('걷기/등산', '경관/포토'는 하나의 태그다)."""
    if not raw:
        return []
    parts = re.split(r"[,，、]", raw)
    return [p.strip() for p in parts if p.strip()]


def _assert_needles_safe() -> None:
    """1글자 키워드는 부분일치 오탐이 확실하므로 아예 금지한다."""
    # _SEASON_TAGS는 제외 — '봄'처럼 1글자지만 완전일치로 매칭하므로 안전하다.
    for table in (_COMPANION_TAGS, _THEME_TAGS):
        for key, needles in table.items():
            for needle in needles:
                if len(needle) < 2:
                    raise ValueError(f"{key}의 키워드 '{needle}'가 1글자다 — 오탐 위험")


_assert_needles_safe()


def _match(tags: list[str], needles: tuple[str, ...]) -> list[str]:
    """태그 목록에서 키워드를 포함하는 것들을 찾는다(부분 일치)."""
    hits = []
    for tag in tags:
        for needle in needles:
            if needle in tag:
                hits.append(tag)
                break
    return hits


def derive_labels(record: SpotRecord) -> None:
    """ko 태그에서 companion/theme/season/indoor/체류시간을 유도한다."""
    ko_tags = record.tags.get("ko", [])
    blob = f"{record.names.get('ko', '')} {record.descriptions.get('ko', '')}"

    record.companion_tags = [
        key for key, needles in _COMPANION_TAGS.items() if _match(ko_tags, needles)
    ]
    record.theme_tags = [
        key for key, needles in _THEME_TAGS.items() if _match(ko_tags, needles)
    ]
    # 태그가 없으면 카테고리로 최소한의 스타일을 준다 (전부 빈 배열이면 학습 신호가 없다)
    if not record.theme_tags:
        fallback = {"nature": ["nature"], "beach": ["nature"], "activity": ["activity"],
                    "culture": ["package"], "attraction": ["package"],
                    "wellness": ["resort"], "food": ["food"]}
        record.theme_tags = list(fallback.get(record.category, []))
        if record.api_category == "cafe":
            record.theme_tags = ["cafe"]

    # 계절은 완전일치 — '봄'을 부분일치시키면 '봄꽃', '뽐봄' 같은 데 걸린다.
    tag_set = set(ko_tags)
    record.season_tags = [
        key for key, needles in _SEASON_TAGS.items() if tag_set & set(needles)
    ]
    record.pet_friendly = bool(_match(ko_tags, ("반려동물",)))

    # 실내/실외 — 실내 태그가 실외 태그를 이긴다(실내 표기는 명시적일 때만 붙는다)
    if _match(ko_tags, _INDOOR_TAGS):
        record.indoor, record.indoor_reason = True, "tag_indoor"
    elif _match(ko_tags, _OUTDOOR_TAGS):
        record.indoor, record.indoor_reason = False, "tag_outdoor"
    elif record.category in ("nature", "beach"):
        record.indoor, record.indoor_reason = False, "category_outdoor"
    elif record.api_category in ("cafe", "food"):
        record.indoor, record.indoor_reason = True, "category_indoor"
    else:
        record.indoor, record.indoor_reason = None, "unknown"

    # 체류시간 — 원본 stay_minutes(소스별 상수)를 버리고 태그로 다시 계산
    for minutes, needles in _STAY_RULES:
        if _match(ko_tags, needles):
            record.estimated_stay_min = minutes
            record.stay_reason = f"tag:{needles[0]}"
            break
    else:
        if record.bookable:
            record.estimated_stay_min, record.stay_reason = 90, "bookable_product"
        else:
            record.estimated_stay_min = _STAY_BY_CATEGORY.get(record.category, 60)
            record.stay_reason = f"category:{record.category}"

    # 이름·설명에 '카페'가 있으면 체류시간을 카페 기준으로
    if record.api_category == "cafe" and record.stay_reason.startswith("category"):
        record.estimated_stay_min, record.stay_reason = 50, "cafe"
    _ = blob  # 향후 설명 기반 보정 여지


def load_spots(path: Path | None = None) -> tuple[list[SpotRecord], dict[str, Any]]:
    """spots.json → 장소별 SpotRecord + 요약 통계."""
    target = path or (DATA_DIR / "spots.json")
    if not target.exists():
        return [], {"missing": str(target)}

    rows = json.loads(target.read_text(encoding="utf-8"))
    by_id: dict[str, SpotRecord] = {}

    for row in rows:
        spot_id = str(row["id"])
        lang = row.get("lang") or "ko"
        record = by_id.get(spot_id)
        if record is None:
            record = SpotRecord(
                spot_id=spot_id,
                source=row.get("source") or "visitjeju",
                category=row.get("category") or "attraction",
                bookable=bool(row.get("bookable")),
            )
            by_id[spot_id] = record

        if row.get("name"):
            record.names[lang] = row["name"].strip()
        if row.get("description"):
            record.descriptions[lang] = row["description"].strip()
        tags = split_tags(row.get("tags"))
        if tags:
            record.tags[lang] = tags

        # 위치·연락처는 언어와 무관하므로 처음 본 값을 쓴다 (ko가 가장 신뢰도 높다)
        if lang == "ko" or record.address is None:
            record.address = record.address or (row.get("address") or "").strip() or None
            record.phone = record.phone or (row.get("phone") or "").strip() or None
        if record.lat is None and row.get("lat") is not None:
            record.lat, record.lng = row.get("lat"), row.get("lng")
        record.image = record.image or row.get("image") or row.get("thumbnail")
        record.detail_url = record.detail_url or row.get("detail_url")
        if record.dist_jeju_km is None:
            record.dist_jeju_km = row.get("dist_jeju_km")

    records = list(by_id.values())
    for record in records:
        derive_labels(record)

    summary = {
        "records": len(rows),
        "places": len(records),
        "by_source": _count(r.source for r in records),
        "by_api_category": _count(r.api_category for r in records),
        "with_coords": sum(1 for r in records if r.lat is not None),
        "with_address": sum(1 for r in records if r.address),
        "with_zh_name": sum(1 for r in records if r.names.get("zh")),
        "with_companion_tags": sum(1 for r in records if r.companion_tags),
        "with_theme_tags": sum(1 for r in records if r.theme_tags),
        "indoor_known": sum(1 for r in records if r.indoor is not None),
        "stay_overridden": sum(1 for r in records if r.stay_reason.startswith("tag:")),
        "pet_friendly": sum(1 for r in records if r.pet_friendly),
        "bookable": sum(1 for r in records if r.bookable),
    }
    return records, summary


def _count(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
