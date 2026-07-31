"""추천 피처 계산.

규칙: 피처 17개(연령 제외)는 모두 [0,1]이고 "높을수록 좋다". 계산 불가(데이터 없음)면 None을 반환하고
scorer가 route_weights.yaml의 neutral_values로 대체한다.

Place는 API-두루.md §1.2의 dict를 그대로 받는다(Pydantic 모델은 M1에서 생긴다).
서버 내부 보강 필드는 PlaceFeature로 분리했다 — API로 나가는 Place 스키마를 오염시키지 않기 위함.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Mapping, Protocol

from .profile import TravelerProfile

# 요일 토큰 → date.weekday() (월=0 … 일=6)
_WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}

# ---------------------------------------------------------------------------
# 이동시간 — 데모는 mock(BUILD-ORDER §0), 정식판은 provider 교체
# ---------------------------------------------------------------------------

# mock 계수. 실측 데이터로 캘리브레이션할 대상이다(RECOMMEND-두루.md §3 D단계).
ROAD_DETOUR_FACTOR = 1.3  # 직선거리 → 실도로 거리 보정
TAXI_KMH = 40.0
BUS_KMH = 22.0
WALK_KMH = 4.5
TAXI_BOARDING_MIN = 3.0
BUS_WAIT_MIN = 10.0
TAXI_BASE_FARE_KRW = 4_000
TAXI_PER_KM_KRW = 800


class TravelTimeProvider(Protocol):
    """ODsay/TMAP/Google Distance Matrix로 교체할 지점.

    지도·경로 provider는 BUILD-ORDER §0대로 인터페이스 뒤에 둔다.
    Google Distance Matrix는 한국 대중교통 경로가 제한적이므로 taxi/walk에만 쓰고
    bus는 ODsay를 권장한다.
    """

    def __call__(
        self, lat1: float, lng1: float, lat2: float, lng2: float, mode: str = "taxi"
    ) -> float:
        """분 단위 소요시간."""
        ...


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def mock_travel_minutes(
    lat1: float, lng1: float, lat2: float, lng2: float, mode: str = "taxi"
) -> float:
    """BUILD-ORDER §0의 '직선거리 × 계수' mock. M1의 이동시간 계산기도 이 함수를 쓴다."""
    road_km = haversine_km(lat1, lng1, lat2, lng2) * ROAD_DETOUR_FACTOR
    match mode:
        case "walk":
            return road_km / WALK_KMH * 60
        case "bus":
            return road_km / BUS_KMH * 60 + BUS_WAIT_MIN
        case _:
            return road_km / TAXI_KMH * 60 + TAXI_BOARDING_MIN


def mock_fare_krw(lat1: float, lng1: float, lat2: float, lng2: float) -> int:
    """택시 예상 요금 mock. 목적지 카드 user_note_i18n용."""
    road_km = haversine_km(lat1, lng1, lat2, lng2) * ROAD_DETOUR_FACTOR
    return int(round((TAXI_BASE_FARE_KRW + road_km * TAXI_PER_KM_KRW) / 100) * 100)


# ---------------------------------------------------------------------------
# 서버 내부 보강 데이터 / 컨텍스트
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PlaceFeature:
    """server/seed/place_features.json 한 항목. 모든 필드가 선택 — 없으면 중립 처리."""

    area: str | None = None  # route_weights.yaml areas.adjacency의 키
    theme_tags: list[str] = field(default_factory=list)  # Interest 값과 같은 어휘
    companion_tags: list[str] = field(default_factory=list)  # Companion 값과 같은 어휘
    avg_stay_min: int | None = None
    annual_visitors: int | None = None  # 총 방문자(내국인+외국인). 입장객 통계 기준
    foreign_visitors: int | None = None  # 외국인 방문자 (참고용, 점수 계산에는 ratio를 쓴다)
    foreigner_ratio: float | None = None  # 외국인 비중 0~1 → foreigner_familiarity 피처
    visitors_year: str | None = None  # 통계 기준 연도 (추적용)
    bubble_score: float = 0.0  # 0=로컬, 1=면세점·대형 관광버스 코스
    permanently_closed: bool = False
    hours_checked_days_ago: int | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlaceFeature":
        """place_features.json 항목 → PlaceFeature. 모르는 키는 무시한다.

        수집 파이프라인이 필드를 추가해도 스코어러가 터지지 않게 하려는 것이다.
        """
        known = {f for f in cls.__slots__}
        return cls(**{k: v for k, v in data.items() if k in known and not k.startswith("_")})


@dataclass(slots=True)
class SlotContext:
    """'이 날, 이 시각, 이 위치에서 다음 한 곳을 고른다'는 상황."""

    on: date
    slot_start_min: int  # 도착 예정 시각(자정 기준 분). 09:30 → 570
    anchor_lat: float  # 직전 항목 또는 숙소
    anchor_lng: float
    next_anchor: tuple[float, float] | None = None  # 그날 마지막에 돌아갈 지점(숙소 등)
    rain_prob: float = 0.0  # 0~1. 데모는 mock, 정식판은 기상청
    weather_alert: str | None = None  # "heavy_rain" | "typhoon" | None
    day_area: str | None = None  # 그날의 주 권역
    picked_categories: list[str] = field(default_factory=list)
    planned_place_ids: set[str] = field(default_factory=set)
    local_partner_count_today: int = 0
    travel_time: Callable[..., float] = mock_travel_minutes
    transport_mode: str = "taxi"  # 렌터카 불가 전제라 기본 택시


# ---------------------------------------------------------------------------
# 영업시간 파싱
# ---------------------------------------------------------------------------


def parse_hhmm(value: str) -> int:
    hh, mm = value.split(":")
    return int(hh) * 60 + int(mm)


def expand_days(token: str) -> set[int]:
    """'mon-sun', 'sat,sun', 'wed', 'fri-mon'(주 넘김)을 요일 인덱스 집합으로."""
    days: set[int] = set()
    for part in token.replace(" ", "").lower().split(","):
        if not part:
            continue
        if "-" in part:
            start_name, end_name = part.split("-", 1)
            start, end = _WEEKDAYS[start_name], _WEEKDAYS[end_name]
            cursor = start
            while True:
                days.add(cursor)
                if cursor == end:
                    break
                cursor = (cursor + 1) % 7
        else:
            days.add(_WEEKDAYS[part])
    return days


def open_intervals(place: Mapping[str, Any], on: date) -> list[tuple[int, int]]:
    """해당 날짜의 (개점분, 폐점분) 목록. 자정을 넘기면 폐점분 > 1440."""
    intervals: list[tuple[int, int]] = []
    for rule in place.get("open_hours") or []:
        if on.weekday() not in expand_days(rule.get("days", "mon-sun")):
            continue
        start = parse_hhmm(rule["open"])
        end = parse_hhmm(rule["close"])
        if end <= start:  # 22:00~02:00
            end += 24 * 60
        intervals.append((start, end))
    return intervals


def is_open_at(place: Mapping[str, Any], on: date, minute: int, grace_min: int = 0) -> bool:
    """open_hours가 아예 없으면 '정보 없음'이므로 열려있다고 본다(하드 필터로 쓰지 않기 위함)."""
    intervals = open_intervals(place, on)
    if not intervals:
        return True
    return any(start - grace_min <= minute < end for start, end in intervals)


def minutes_until_close(place: Mapping[str, Any], on: date, minute: int) -> int | None:
    intervals = open_intervals(place, on)
    if not intervals:
        return None
    remaining = [end - minute for start, end in intervals if start - 60 <= minute < end]
    return max(remaining) if remaining else 0


def time_slot_scores(config: Mapping[str, Any], minute: int) -> Mapping[str, float] | None:
    """slot_start_min이 속한 시간대의 카테고리 점수표."""
    normalized = minute % (24 * 60)
    for slot in config["time_of_day"]["slots"]:
        start, end = parse_hhmm(slot["from"]), parse_hhmm(slot["to"])
        inside = start <= normalized < end if start < end else (normalized >= start or normalized < end)
        if inside:
            return slot["scores"]
    return None


# ---------------------------------------------------------------------------
# 피처 계산
# ---------------------------------------------------------------------------


def _clamp01(value: float) -> float:
    return 0.0 if value < 0 else 1.0 if value > 1 else value


def compute_features(
    place: Mapping[str, Any],
    feat: PlaceFeature,
    ctx: SlotContext,
    profile: TravelerProfile,
    config: Mapping[str, Any],
    category_scores: Mapping[str, float],
    neural_score: float | None = None,
) -> dict[str, float | None]:
    """route_weights.yaml base_weights의 모든 키에 대해 값을 만든다. None = 데이터 없음."""
    norm = config["normalization"]
    category = place.get("category", "etc")
    lat, lng = float(place["lat"]), float(place["lng"])

    travel_min = ctx.travel_time(ctx.anchor_lat, ctx.anchor_lng, lat, lng, ctx.transport_mode)
    out: dict[str, float | None] = {}

    # --- 동선 ---
    out["travel_time_fit"] = math.exp(-travel_min / float(norm["travel_time_tau_min"]))

    if ctx.next_anchor is None:
        out["detour_fit"] = None
    else:
        nlat, nlng = ctx.next_anchor
        direct = ctx.travel_time(ctx.anchor_lat, ctx.anchor_lng, nlat, nlng, ctx.transport_mode)
        via = travel_min + ctx.travel_time(lat, lng, nlat, nlng, ctx.transport_mode)
        extra = max(0.0, via - direct)
        out["detour_fit"] = 1.0 - _clamp01(extra / float(norm["detour_max_extra_min"]))

    if feat.area is None or ctx.day_area is None:
        out["area_coherence"] = None
    elif feat.area == ctx.day_area:
        out["area_coherence"] = 1.0
    else:
        areas = config["areas"]
        neighbors = areas["adjacency"].get(ctx.day_area, [])
        out["area_coherence"] = float(areas["adjacent_score"]) if feat.area in neighbors else 0.0

    # --- 프로필 적합 ---
    affinity = float(category_scores.get(category, 0.5))
    if profile.interests and feat.theme_tags:
        wanted = {i.value for i in profile.interests}
        if wanted & set(feat.theme_tags):
            affinity = min(1.0, affinity + float(config["category_affinity"]["theme_bonus"]))
    out["category_affinity"] = affinity

    # pace는 온보딩 문항이 없어 보통 None이다. 그때는 중립 — 체류시간 선호를
    # 알 수 없는데 임의로 balanced라고 가정하면 없는 정보를 만들어내는 셈이다.
    if feat.avg_stay_min is None or profile.pace is None:
        out["pace_fit"] = None
    else:
        lo, hi = norm["stay_min_range"]
        stay_norm = _clamp01((feat.avg_stay_min - lo) / max(1, hi - lo))
        target = {"relaxed": 0.75, "balanced": 0.5, "packed": 0.25}[profile.pace.value]
        out["pace_fit"] = 1.0 - abs(stay_norm - target)

    out["companion_fit"] = _tag_fit(feat.companion_tags, profile.companion.value)
    # 성별에 대응하는 피처는 없다 — 장소에 '성별' 속성이 없기 때문이다.
    # 성별은 resolve_weights의 profile_modifiers 축과 세그먼트 학습에서 작동한다.

    # --- 제품 목표 ---
    local = 1.0 if place.get("is_local_partner") else 0.0
    sat = config["saturation"]["local_partner"]
    if local:
        # 로컬 부스트를 관심사 적합도로 게이팅한다.
        # 실측 근거: 시드의 로컬 파트너 62곳이 전부 음식점이라, 게이팅이 없으면
        # '자연+카페'를 고른 사용자의 1~3위가 모두 국수집이 된다. 그건 KR3 달성이
        # 아니라 오추천이고, 오추천은 다음 슬롯의 로컬 방문까지 잃게 만든다.
        gate = float(sat.get("affinity_gate", 0.0))
        local *= gate + (1.0 - gate) * affinity
        if ctx.local_partner_count_today >= int(sat["target_per_day"]):
            local *= float(sat["after_target_multiplier"])
    out["local_partner"] = local

    out["bubble_avoidance"] = 1.0 - _clamp01(feat.bubble_score)

    payments = place.get("payment") or []
    table = config["payment_compat"]
    out["payment_compat"] = (
        max(float(table.get(p, table["unknown"])) for p in payments)
        if payments
        else float(table["unknown"])
    )

    has_addr = bool((place.get("addr_road_ko") or "").strip())
    out["taxi_card_ready"] = (1.0 if place.get("phone") else 0.7) if has_addr else 0.0

    # --- 상황 ---
    if place.get("indoor") is None:
        out["weather_indoor_fit"] = None
    elif place["indoor"]:
        out["weather_indoor_fit"] = 1.0
    elif ctx.weather_alert in ("heavy_rain", "typhoon"):
        out["weather_indoor_fit"] = 0.0
    else:
        out["weather_indoor_fit"] = 1.0 - _clamp01(ctx.rain_prob)

    slot = time_slot_scores(config, ctx.slot_start_min)
    out["time_of_day_fit"] = float(slot.get(category, 0.5)) if slot else None

    remaining = minutes_until_close(place, ctx.on, ctx.slot_start_min)
    if remaining is None:
        out["open_margin_fit"] = None
    else:
        usable = remaining - (feat.avg_stay_min or 60)
        out["open_margin_fit"] = _clamp01(usable / float(norm["open_margin_target_min"]))

    # --- 품질/다양성 ---
    if feat.annual_visitors is None:
        out["popularity"] = None
    else:
        cap = float(norm["popularity_log_cap"])
        out["popularity"] = _clamp01(math.log1p(feat.annual_visitors) / math.log1p(cap))

    # 외국인이 이미 많이 가는 곳은 영어·중국어 안내와 외국인 응대가 준비돼 있다.
    # 두루 사용자의 완주 성공률(KR1)과 직결되는 신호라 popularity와 분리해 쓴다.
    if feat.foreigner_ratio is None:
        out["foreigner_familiarity"] = None
    else:
        full = float(norm["foreigner_ratio_full_score"])
        out["foreigner_familiarity"] = _clamp01(feat.foreigner_ratio / full)

    if feat.hours_checked_days_ago is None:
        out["data_freshness"] = None
    else:
        half = float(norm["freshness_half_life_days"])
        out["data_freshness"] = 0.5 ** (feat.hours_checked_days_ago / half)

    # 학습된 투타워 점수. 모델이 없거나 이 장소가 모델에 없으면 None → 중립.
    out["neural_affinity"] = neural_score

    same = ctx.picked_categories.count(category)
    penalties = config["saturation"]["diversity"]
    if same == 0:
        out["diversity"] = 1.0
    elif same == 1:
        out["diversity"] = float(penalties["same_category_penalty"])
    else:
        out["diversity"] = float(penalties["same_category_twice_penalty"])

    return out


def _tag_fit(tags: list[str], value: str | None) -> float | None:
    """태그가 없으면 정보 없음(None), 있는데 안 맞으면 감점."""
    if not tags or value is None:
        return None
    return 1.0 if value in tags else 0.3
