"""후보 장소 랭킹.

쓰이는 곳: Claude `search_places` 도구가 시드/TourAPI에서 후보를 뽑은 뒤,
컨텍스트에 넣기 전에 이 함수로 상위 N개만 남긴다(API-두루.md §3).

한 번의 rank_places 호출 = 일정의 한 슬롯. 하루 일정을 만들 때는 슬롯마다
SlotContext(앵커 좌표·시각·이미 고른 카테고리·로컬 카운트)를 갱신해 반복 호출한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from .features import PlaceFeature, SlotContext, compute_features, is_open_at, minutes_until_close
from .profile import TravelerProfile, interest_category_scores, resolve_weights

WEIGHTS_PATH = Path(__file__).with_name("route_weights.yaml")


@dataclass(slots=True)
class ScoredPlace:
    place_id: str
    score: float  # 0~1 (가중치 합으로 정규화)
    contributions: dict[str, float]  # 피처 → 최종 점수 기여분. 내림차순 정렬됨
    missing: list[str]  # 중립값으로 대체된 피처 (데이터 보강 우선순위 신호)

    def top_reasons(self, k: int = 3) -> list[str]:
        """reason_i18n 생성에 넘길 근거 피처 키. 번역은 서버 i18n 책임(API §3)."""
        return list(self.contributions)[:k]


@dataclass(slots=True)
class Rejection:
    place_id: str
    rule: str  # 어떤 하드 필터에 걸렸는지 (로깅·데이터 품질 추적용)


# ---------------------------------------------------------------------------
# 설정 로드 + 검증
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def load_weights(path: str | None = None) -> dict[str, Any]:
    """route_weights.yaml 로드 후 가드레일 검증. 실패 시 즉시 예외."""
    target = Path(path) if path else WEIGHTS_PATH
    config = yaml.safe_load(target.read_text(encoding="utf-8"))
    _validate(config)
    return config


def _validate(config: Mapping[str, Any]) -> None:
    base = config.get("base_weights")
    if not base:
        raise ValueError("base_weights가 비어 있다")

    guardrails = config.get("guardrails", {})
    for name in guardrails.get("required_features", ()):
        if name not in base:
            raise ValueError(f"필수 피처 '{name}'가 base_weights에 없다 (오타 확인)")

    lo = float(guardrails.get("min_weight", 0.0))
    hi = float(guardrails.get("max_weight", float("inf")))
    floors: Mapping[str, float] = guardrails.get("min_weight_per_feature", {})

    for name in floors:
        if name not in base:
            raise ValueError(f"min_weight_per_feature의 '{name}'가 base_weights에 없다")

    for name, value in base.items():
        if not lo <= float(value) <= hi:
            raise ValueError(f"가중치 {name}={value}가 [{lo}, {hi}] 범위를 벗어났다")
        floor = floors.get(name)
        if floor is not None and float(value) < float(floor):
            raise ValueError(
                f"가중치 {name}={value}가 제품 하한 {floor} 미만이다 "
                "(guardrails.min_weight_per_feature 주석 참조)"
            )

    if not guardrails.get("no_paid_promotion", False):
        # BM-두루.md 모델 D: 유료 노출은 하지 않는다. 이 플래그를 끄는 변경은 리뷰 대상.
        raise ValueError("guardrails.no_paid_promotion을 false로 바꾸려면 BM 문서 개정이 먼저다")


# ---------------------------------------------------------------------------
# 하드 필터
# ---------------------------------------------------------------------------


def max_travel_min_for(config: Mapping[str, Any], profile: TravelerProfile | None) -> float | None:
    """프로필별 이동 상한.

    override가 하나라도 적용되면 그중 최솟값(가장 보수적인 값)을 쓰고,
    없으면 max_travel_min을 폴백으로 쓴다. 기본값을 min()에 함께 넣으면
    'packed는 65분까지 허용'처럼 상한을 올리는 override가 무력해진다.
    """
    rules = config["hard_filters"]
    fallback = rules.get("max_travel_min")

    applicable: list[float] = []
    if profile is not None:
        overrides = rules.get("max_travel_min_overrides", {})
        for axis, axis_value in profile.modifier_axes().items():
            value = overrides.get(axis, {}).get(axis_value)
            if value is not None:
                applicable.append(float(value))

    if applicable:
        return min(applicable)
    return float(fallback) if fallback is not None else None


def hard_filter_rule(
    place: Mapping[str, Any],
    feat: PlaceFeature,
    ctx: SlotContext,
    config: Mapping[str, Any],
    profile: TravelerProfile | None = None,
) -> str | None:
    """제외 사유를 반환. None이면 통과."""
    rules = config["hard_filters"]
    place_id = str(place.get("id", ""))

    if rules.get("drop_already_planned") and place_id in ctx.planned_place_ids:
        return "already_planned"

    if rules.get("drop_permanently_closed") and feat.permanently_closed:
        return "permanently_closed"

    if rules.get("drop_missing_taxi_fields"):
        if not (place.get("addr_road_ko") or "").strip():
            return "missing_addr_road_ko"
        if place.get("lat") is None or place.get("lng") is None:
            return "missing_coords"

    if rules.get("respect_closed_dates") and ctx.on.isoformat() in (place.get("closed_dates") or []):
        return "closed_date"

    if rules.get("respect_open_hours"):
        grace = int(rules.get("open_hours_grace_min", 0))
        if not is_open_at(place, ctx.on, ctx.slot_start_min, grace):
            return "closed_at_slot"
        remaining = minutes_until_close(place, ctx.on, ctx.slot_start_min)
        if remaining is not None and remaining < int(rules.get("min_stay_before_close_min", 0)):
            return "closing_too_soon"

    max_travel = max_travel_min_for(config, profile)
    if max_travel is not None:
        minutes = ctx.travel_time(
            ctx.anchor_lat, ctx.anchor_lng, float(place["lat"]), float(place["lng"]),
            ctx.transport_mode,
        )
        if minutes > float(max_travel):
            return "too_far"

    return None


# ---------------------------------------------------------------------------
# 점수 계산
# ---------------------------------------------------------------------------


def score_place(
    place: Mapping[str, Any],
    feat: PlaceFeature,
    ctx: SlotContext,
    profile: TravelerProfile,
    config: Mapping[str, Any],
    weights: Mapping[str, float] | None = None,
    category_scores: Mapping[str, float] | None = None,
    neural_score: float | None = None,
) -> ScoredPlace:
    """가중 평균 점수. weights/category_scores를 넘기면 슬롯마다 재계산하지 않는다."""
    resolved = dict(weights) if weights is not None else resolve_weights(config, profile)
    cats = category_scores if category_scores is not None else interest_category_scores(config, profile)
    neutral = config.get("neutral_values", {})

    values = compute_features(place, feat, ctx, profile, config, cats, neural_score)

    total_weight = sum(resolved.values())
    if total_weight <= 0:
        raise ValueError("가중치 총합이 0이다")

    contributions: dict[str, float] = {}
    missing: list[str] = []
    weighted_sum = 0.0

    for name, weight in resolved.items():
        raw = values.get(name)
        if raw is None:
            raw = float(neutral.get(name, 0.5))
            missing.append(name)
        part = weight * float(raw)
        weighted_sum += part
        contributions[name] = part / total_weight

    ordered = dict(sorted(contributions.items(), key=lambda kv: kv[1], reverse=True))
    return ScoredPlace(
        place_id=str(place.get("id", "")),
        score=weighted_sum / total_weight,
        contributions=ordered,
        missing=missing,
    )


# ---------------------------------------------------------------------------
# 랭킹
# ---------------------------------------------------------------------------


def rank_places(
    places: Iterable[Mapping[str, Any]],
    features: Mapping[str, PlaceFeature],
    ctx: SlotContext,
    profile: TravelerProfile,
    config: Mapping[str, Any] | None = None,
    top_n: int | None = None,
    use_neural: bool = True,
) -> tuple[list[ScoredPlace], list[Rejection]]:
    """후보를 걸러 점수순으로 자른다.

    반환: (선택된 후보, 제외된 후보+사유). 제외 목록은 로깅해서 데이터 품질을 추적한다
    — missing_addr_road_ko가 많다면 도로명주소 보강이 급하다는 뜻이다(PRD KR2).
    """
    cfg = config if config is not None else load_weights()
    ranking = cfg["ranking"]
    guardrails = cfg["guardrails"]
    limit = int(top_n if top_n is not None else ranking["top_n"])

    weights = resolve_weights(cfg, profile)
    cats = interest_category_scores(cfg, profile)

    # 투타워 점수는 프로필당 한 번만 계산한다 (장소마다 다시 계산할 필요가 없다).
    neural: Mapping[str, float] = {}
    if use_neural:
        try:
            from .neural import load_model
        except ImportError:
            # numpy가 없는 환경(경량 배포·CI)에서도 서버가 떠야 한다.
            # 신경망 점수는 중립값으로 처리되고 선형 스코어러만 동작한다.
            load_model = None  # type: ignore[assignment]
        if load_model is not None:
            model = load_model()
            if model is not None:
                neural = model.score_map(profile)

    scored: list[ScoredPlace] = []
    rejected: list[Rejection] = []
    is_local: dict[str, bool] = {}

    for place in places:
        place_id = str(place.get("id", ""))
        feat = features.get(place_id, PlaceFeature())
        rule = hard_filter_rule(place, feat, ctx, cfg, profile)
        if rule is not None:
            rejected.append(Rejection(place_id=place_id, rule=rule))
            continue
        is_local[place_id] = bool(place.get("is_local_partner"))
        scored.append(
            score_place(
                place, feat, ctx, profile, cfg,
                weights=weights, category_scores=cats,
                neural_score=neural.get(place_id),
            )
        )

    min_score = float(ranking.get("min_score", 0.0))
    eligible = [s for s in scored if s.score >= min_score]
    for s in scored:
        if s.score < min_score:
            rejected.append(Rejection(place_id=s.place_id, rule="below_min_score"))

    # 동점 시 place_id로 안정 정렬 — 같은 입력이면 항상 같은 결과여야 A/B가 성립한다.
    eligible.sort(key=lambda s: (-s.score, s.place_id))

    selected = _apply_local_partner_quota(eligible, is_local, guardrails, limit)
    return selected, rejected


def _apply_local_partner_quota(
    eligible: list[ScoredPlace],
    is_local: Mapping[str, bool],
    guardrails: Mapping[str, Any],
    limit: int,
) -> list[ScoredPlace]:
    """상위 N에 로컬 가게를 최소 1곳 넣고(PRD KR3), 동시에 상한도 지킨다(BM 신뢰 보호)."""
    head = eligible[:limit]
    min_local = int(guardrails.get("min_local_partner_in_topn", 0))
    max_share = float(guardrails.get("max_local_partner_share", 1.0))
    max_local = max(min_local, int(limit * max_share))

    locals_in_head = [s for s in head if is_local.get(s.place_id)]

    # 부족하면 뒤에서 최고점 로컬을 끌어올려 비로컬 최하위와 교체
    if len(locals_in_head) < min_local:
        tail_locals = [s for s in eligible[limit:] if is_local.get(s.place_id)]
        need = min_local - len(locals_in_head)
        for promoted in tail_locals[:need]:
            for index in range(len(head) - 1, -1, -1):
                if not is_local.get(head[index].place_id):
                    head[index] = promoted
                    break

    # 넘치면 초과분을 비로컬 상위 후보로 교체
    locals_in_head = [s for s in head if is_local.get(s.place_id)]
    if len(locals_in_head) > max_local:
        head_ids = {s.place_id for s in head}
        spares = [s for s in eligible if not is_local.get(s.place_id) and s.place_id not in head_ids]
        for demoted in locals_in_head[max_local:]:
            if not spares:
                break
            head[head.index(demoted)] = spares.pop(0)

    head.sort(key=lambda s: (-s.score, s.place_id))
    return head
