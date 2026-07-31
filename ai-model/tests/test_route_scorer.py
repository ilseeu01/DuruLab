"""추천 스코어러 테스트.

실행: cd server && uv run pytest tests/test_route_scorer.py
"""

from __future__ import annotations

from datetime import date

import pytest

from app.services.recommend import (
    Companion,
    Gender,
    Interest,
    Pace,
    PlaceFeature,
    SlotContext,
    TravelerProfile,
    load_weights,
    rank_places,
    resolve_weights,
    score_place,
)
from app.services.recommend.features import compute_features, expand_days, minutes_until_close
from app.services.recommend.profile import interest_category_scores
from app.services.recommend.scorer import hard_filter_rule

# 제주시청 근처를 앵커로 사용
ANCHOR = (33.4996, 126.5312)


def make_place(place_id: str, **overrides):
    place = {
        "id": place_id,
        "name_ko": "테스트 장소",
        "name_i18n": "测试地点",
        "addr_road_ko": "제주특별자치도 제주시 문연로 6",
        "lat": 33.4890,
        "lng": 126.5000,
        "category": "attraction",
        "indoor": False,
        "open_hours": [{"days": "mon-sun", "open": "09:00", "close": "18:00"}],
        "closed_dates": [],
        "payment": ["card"],
        "is_local_partner": False,
        "phone": "064-000-0000",
    }
    place.update(overrides)
    return place


def make_ctx(**overrides) -> SlotContext:
    base = {
        "on": date(2026, 8, 3),  # 월요일
        "slot_start_min": 10 * 60,
        "anchor_lat": ANCHOR[0],
        "anchor_lng": ANCHOR[1],
        "day_area": "jeju_city",
    }
    base.update(overrides)
    return SlotContext(**base)


@pytest.fixture
def config():
    return load_weights()


# ---------------------------------------------------------------------------
# 설정 파일 무결성 — 가장 중요한 테스트
# ---------------------------------------------------------------------------


def test_every_weight_has_a_matching_feature(config):
    """base_weights 키와 compute_features 출력 키가 정확히 일치해야 한다.

    한쪽에만 있으면 가중치를 올려도 아무 일이 안 일어나거나(오타), 피처가
    조용히 무시된다. 가중치 파일 튜닝에서 가장 흔한 사고라 테스트로 못 박는다.
    """
    profile = TravelerProfile()
    values = compute_features(
        make_place("plc_a"),
        PlaceFeature(),
        make_ctx(),
        profile,
        config,
        interest_category_scores(config, profile),
    )
    assert set(config["base_weights"]) == set(values)


def test_profile_modifiers_reference_real_features(config):
    """profile_modifiers의 모든 피처 이름이 base_weights에 존재해야 한다."""
    for axis, values in config["profile_modifiers"].items():
        for value, table in values.items():
            for feature in table:
                assert feature in config["base_weights"], f"{axis}.{value}.{feature}"


def test_all_categories_covered_by_time_of_day(config):
    """시간대 점수표가 API §1.2의 category enum을 모두 다뤄야 한다."""
    categories = {"attraction", "food", "cafe", "market", "shop", "etc"}
    for slot in config["time_of_day"]["slots"]:
        missing = categories - set(slot["scores"])
        assert not missing, f"{slot['name']} 슬롯에 {missing} 누락"


def test_weights_respect_product_floors(config):
    """제품 요구사항이 걸린 피처는 하한 이상이어야 한다 (학습이 지우는 사고 방지)."""
    floors = config["guardrails"]["min_weight_per_feature"]
    for name, floor in floors.items():
        assert config["base_weights"][name] >= floor, f"{name}이 하한 {floor} 미만"


def test_load_rejects_weights_below_product_floor(config, tmp_path):
    import yaml

    broken = {k: v for k, v in config.items() if not k.startswith("_")}
    broken["base_weights"] = dict(config["base_weights"]) | {"taxi_card_ready": 0.0}
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(broken, allow_unicode=True), encoding="utf-8")

    with pytest.raises(ValueError, match="taxi_card_ready"):
        load_weights(str(path))


def test_score_stays_in_unit_range(config):
    profile = TravelerProfile(companion=Companion.COUPLE, interests=[Interest.NATURE])
    scored = score_place(make_place("plc_a"), PlaceFeature(), make_ctx(), profile, config)
    assert 0.0 <= scored.score <= 1.0
    assert pytest.approx(sum(scored.contributions.values()), abs=1e-9) == scored.score


# ---------------------------------------------------------------------------
# 하드 필터
# ---------------------------------------------------------------------------


def test_closed_date_is_filtered(config):
    place = make_place("plc_a", closed_dates=["2026-08-03"])
    assert hard_filter_rule(place, PlaceFeature(), make_ctx(), config) == "closed_date"


def test_closed_at_slot_is_filtered(config):
    place = make_place("plc_a", open_hours=[{"days": "mon-sun", "open": "13:00", "close": "18:00"}])
    # 10:00 도착 + grace 20분 → 아직 안 열었다
    assert hard_filter_rule(place, PlaceFeature(), make_ctx(), config) == "closed_at_slot"


def test_closing_too_soon_is_filtered(config):
    place = make_place("plc_a")  # 18:00 마감
    ctx = make_ctx(slot_start_min=17 * 60 + 45)  # 15분 남음 < min_stay_before_close_min(30)
    assert hard_filter_rule(place, PlaceFeature(), ctx, config) == "closing_too_soon"


def test_missing_road_address_is_filtered(config):
    """도로명주소가 없으면 목적지 카드(P0)를 만들 수 없으므로 추천 자체를 막는다."""
    place = make_place("plc_a", addr_road_ko="")
    assert hard_filter_rule(place, PlaceFeature(), make_ctx(), config) == "missing_addr_road_ko"


def test_too_far_is_filtered(config):
    """제주시 앵커 → 서귀포 남단은 택시 약 58분. 기본 상한 50분을 넘는다."""
    place = make_place("plc_far", lat=33.2450, lng=126.5600)
    assert hard_filter_rule(place, PlaceFeature(), make_ctx(), config) == "too_far"


def test_travel_limit_follows_profile(config):
    """같은 장소가 '빽빽하게'면 통과하고 '가족 동행'이면 걸러져야 한다."""
    place = make_place("plc_far", lat=33.2450, lng=126.5600)  # 약 58분
    ctx = make_ctx()

    packed = TravelerProfile(pace=Pace.PACKED)  # 상한 65
    family = TravelerProfile(companion=Companion.FAMILY)  # 상한 35

    assert hard_filter_rule(place, PlaceFeature(), ctx, config, packed) is None
    assert hard_filter_rule(place, PlaceFeature(), ctx, config, family) == "too_far"


def test_travel_limit_overrides_use_valid_axis_values(config):
    """max_travel_min_overrides의 축·값이 실제 enum과 일치해야 한다 (오타 방지)."""
    valid = {
        "pace": {p.value for p in Pace},
        "companion": {c.value for c in Companion},
        "party_size": {"1", "2", "3_4", "5plus"},
        "gender": {g.value for g in Gender},
    }
    overrides = config["hard_filters"].get("max_travel_min_overrides", {})
    for axis, table in overrides.items():
        assert axis in valid, f"알 수 없는 축: {axis}"
        assert set(table) <= valid[axis], f"{axis}에 잘못된 값: {set(table) - valid[axis]}"


def test_permanently_closed_is_filtered(config):
    feat = PlaceFeature(permanently_closed=True)
    assert hard_filter_rule(make_place("plc_a"), feat, make_ctx(), config) == "permanently_closed"


# ---------------------------------------------------------------------------
# 프로필 반영
# ---------------------------------------------------------------------------


def test_family_penalizes_distance_more_than_solo(config):
    """가족 동행은 travel_time_fit 계수가 1.45배 → 먼 곳의 점수 하락폭이 더 커야 한다."""
    near = make_place("plc_near", lat=33.4950, lng=126.5280)
    far = make_place("plc_far", lat=33.4200, lng=126.7000)
    ctx = make_ctx()

    def gap(profile: TravelerProfile) -> float:
        near_score = score_place(near, PlaceFeature(), ctx, profile, config).score
        far_score = score_place(far, PlaceFeature(), ctx, profile, config).score
        return near_score - far_score

    solo = TravelerProfile(companion=Companion.SOLO)
    family = TravelerProfile(companion=Companion.FAMILY)
    assert gap(family) > gap(solo)


def test_interests_drive_category_choice(config):
    food = make_place("plc_food", category="food")
    attraction = make_place("plc_attr", category="attraction")
    ctx = make_ctx(slot_start_min=12 * 60)  # 점심 슬롯

    foodie = TravelerProfile(interests=[Interest.FOOD])
    naturist = TravelerProfile(interests=[Interest.NATURE])

    assert (
        score_place(food, PlaceFeature(), ctx, foodie, config).score
        > score_place(attraction, PlaceFeature(), ctx, foodie, config).score
    )
    assert (
        score_place(attraction, PlaceFeature(), ctx, naturist, config).score
        > score_place(food, PlaceFeature(), ctx, naturist, config).score
    )


def test_gender_is_an_axis_but_starts_neutral(config):
    """성별은 모델 입력이지만 계수가 비어 있어(중립) 아직 점수를 바꾸지 않는다.

    학습이 profile_modifiers.gender를 채우면 이 테스트는 실패한다 — 그게 정상이고,
    그때 근거(데이터 규모·기간)를 YAML 주석에 남기고 이 테스트를 갱신한다.
    """
    assert set(config["profile_modifiers"]["gender"]) == {g.value for g in Gender}

    place = make_place("plc_a")
    ctx = make_ctx()
    base = score_place(place, PlaceFeature(), ctx, TravelerProfile(), config).score
    for gender in Gender:
        profile = TravelerProfile(gender=gender)
        assert score_place(place, PlaceFeature(), ctx, profile, config).score == base


def test_party_size_tightens_travel_limit(config):
    """5명 이상은 차량이 나뉘어 긴 이동에서 일행이 흩어진다 → 상한 40분."""
    place = make_place("plc_far", lat=33.2450, lng=126.5600)  # 약 58분
    ctx = make_ctx()

    two = TravelerProfile(party_size=2)  # pace/companion 미설정 → 기본 50
    six = TravelerProfile(party_size=6)  # → 40

    assert hard_filter_rule(place, PlaceFeature(), ctx, config, two) == "too_far"
    assert hard_filter_rule(place, PlaceFeature(), ctx, config, six) == "too_far"
    # 45분 거리에서 갈린다
    near = make_place("plc_mid", lat=33.3150, lng=126.5500)  # 약 44분
    assert hard_filter_rule(near, PlaceFeature(), ctx, config, two) is None
    assert hard_filter_rule(near, PlaceFeature(), ctx, config, six) == "too_far"


def test_party_size_bucket_boundaries():
    from app.services.recommend import party_size_bucket

    assert [party_size_bucket(n) for n in (1, 2, 3, 4, 5, 10)] == [
        "1", "2", "3_4", "3_4", "5plus", "5plus",
    ]
    assert party_size_bucket(None) is None


def test_gender_participates_in_segment_key():
    """세그먼트 학습에서 성별이 실제로 축으로 쓰이는지 확인."""
    female = TravelerProfile(companion=Companion.COUPLE, gender=Gender.FEMALE)
    male = TravelerProfile(companion=Companion.COUPLE, gender=Gender.MALE)
    assert female.segment_key() != male.segment_key()
    assert "female" in female.segment_key()


def test_ui_option_sets_match_config(config):
    """고정된 온보딩 UI 선택지와 설정 파일 키가 어긋나면 즉시 실패해야 한다."""
    assert {i.value for i in Interest} == set(config["category_affinity"]["interests"])
    assert {c.value for c in Companion} == set(config["profile_modifiers"]["companion"])
    assert {p.value for p in Pace} == set(config["profile_modifiers"]["pace"])
    assert {"1", "2", "3_4", "5plus"} == set(config["profile_modifiers"]["party_size"])


def test_resolve_weights_respects_frozen_and_bounds(config):
    profile = TravelerProfile(
        companion=Companion.PARENTS, pace=Pace.RELAXED, party_size=6
    )
    weights = resolve_weights(config, profile)
    assert all(w <= config["guardrails"]["max_weight"] for w in weights.values())
    for name, floor in config["guardrails"]["min_weight_per_feature"].items():
        assert weights[name] >= floor  # 프로필 수정자도 제품 하한을 깨지 못한다
    # 세 축의 이동 계수가 곱해져 base(1.00)보다 확실히 커야 한다
    assert weights["travel_time_fit"] > config["base_weights"]["travel_time_fit"]


# ---------------------------------------------------------------------------
# 제품 목표 (로컬 상권)
# ---------------------------------------------------------------------------


def test_local_partner_quota_is_enforced(config):
    """점수가 낮아도 로컬 가게 1곳은 상위 N에 들어와야 한다 (PRD KR3)."""
    non_local = [
        make_place(f"plc_n{i}", lat=33.4990 - i * 0.0005, lng=126.5300, category="attraction")
        for i in range(config["ranking"]["top_n"])
    ]
    # 멀고 카테고리도 안 맞는 로컬 가게 = 자연 점수로는 밀린다
    weak_local = make_place(
        "plc_local", lat=33.4600, lng=126.6100, category="food", is_local_partner=True
    )
    profile = TravelerProfile(interests=[Interest.NATURE])

    picked, _ = rank_places(non_local + [weak_local], {}, make_ctx(), profile, config)
    assert "plc_local" in {s.place_id for s in picked}


def test_local_partner_saturates_after_daily_target(config):
    """하루 1곳을 이미 확보했으면 로컬 가중치가 줄어든다."""
    local = make_place("plc_local", is_local_partner=True)
    profile = TravelerProfile()

    before = score_place(local, PlaceFeature(), make_ctx(local_partner_count_today=0), profile, config)
    after = score_place(local, PlaceFeature(), make_ctx(local_partner_count_today=1), profile, config)
    assert after.score < before.score


def test_local_partner_share_is_capped(config):
    """반대 방향: 로컬만 잔뜩 있어도 상위 N을 독점하지 않는다 (추천 신뢰 보호)."""
    top_n = config["ranking"]["top_n"]
    locals_ = [
        make_place(f"plc_l{i}", lat=33.4995, lng=126.5310, is_local_partner=True)
        for i in range(top_n)
    ]
    non_locals = [make_place(f"plc_n{i}", lat=33.4700, lng=126.5600) for i in range(top_n)]

    picked, _ = rank_places(locals_ + non_locals, {}, make_ctx(), TravelerProfile(), config)
    local_count = sum(1 for s in picked if s.place_id.startswith("plc_l"))
    assert local_count <= max(1, int(top_n * config["guardrails"]["max_local_partner_share"]))


# ---------------------------------------------------------------------------
# 상황 반영 · 결정성
# ---------------------------------------------------------------------------


def test_rain_alert_favors_indoor(config):
    indoor = make_place("plc_in", indoor=True)
    outdoor = make_place("plc_out", indoor=False)
    ctx = make_ctx(weather_alert="heavy_rain", rain_prob=0.9)
    profile = TravelerProfile()
    assert (
        score_place(indoor, PlaceFeature(), ctx, profile, config).score
        > score_place(outdoor, PlaceFeature(), ctx, profile, config).score
    )


def test_ranking_is_deterministic(config):
    places = [make_place(f"plc_{i}", lat=33.4990, lng=126.5300) for i in range(5)]
    profile = TravelerProfile()
    first, _ = rank_places(places, {}, make_ctx(), profile, config)
    second, _ = rank_places(list(reversed(places)), {}, make_ctx(), profile, config)
    assert [s.place_id for s in first] == [s.place_id for s in second]


def test_foreigner_familiarity_uses_real_ratios(config):
    """외국인 비중이 높은 곳이 유리해야 한다 (실측: 성산일출봉 25% vs 카멜리아힐 2%)."""
    place = make_place("plc_a")
    ctx = make_ctx()
    profile = TravelerProfile()

    high = score_place(place, PlaceFeature(foreigner_ratio=0.25), ctx, profile, config)
    low = score_place(place, PlaceFeature(foreigner_ratio=0.02), ctx, profile, config)
    assert high.score > low.score
    assert high.contributions["foreigner_familiarity"] > low.contributions["foreigner_familiarity"]


def test_pace_none_with_stay_data_is_neutral(config):
    """pace 문항이 없으면(None) 체류시간 데이터가 있어도 pace_fit은 중립이어야 한다.

    실데이터를 돌리다 터진 버그 — 테스트 픽스처에 avg_stay_min이 없어서
    이 분기를 아무도 안 타고 있었다.
    """
    feat = PlaceFeature(avg_stay_min=90)  # 실제 시드는 전부 이 값이 있다
    scored = score_place(make_place("plc_a"), feat, make_ctx(), TravelerProfile(), config)
    assert "pace_fit" in scored.missing
    assert scored.score > 0


def test_place_feature_from_dict_ignores_unknown_keys():
    """수집 파이프라인이 필드를 추가해도 스코어러가 터지지 않아야 한다."""
    feat = PlaceFeature.from_dict(
        {"area": "seongsan", "foreigner_ratio": 0.25, "visitors_year": "2025", "새필드": 123}
    )
    assert feat.area == "seongsan"
    assert feat.foreigner_ratio == 0.25


def test_missing_data_is_reported(config):
    """중립값으로 대체된 피처 목록 = 데이터 보강 우선순위 신호."""
    scored = score_place(make_place("plc_a"), PlaceFeature(), make_ctx(), TravelerProfile(), config)
    assert "popularity" in scored.missing
    assert "area_coherence" in scored.missing  # PlaceFeature.area 미입력


def test_rejections_are_reported_with_reasons(config):
    places = [make_place("plc_ok"), make_place("plc_bad", addr_road_ko="")]
    _, rejected = rank_places(places, {}, make_ctx(), TravelerProfile(), config)
    assert {(r.place_id, r.rule) for r in rejected} >= {("plc_bad", "missing_addr_road_ko")}


# ---------------------------------------------------------------------------
# 영업시간 파서
# ---------------------------------------------------------------------------


def test_expand_days_handles_ranges_and_wrap():
    assert expand_days("mon-sun") == set(range(7))
    assert expand_days("sat,sun") == {5, 6}
    assert expand_days("fri-mon") == {4, 5, 6, 0}
    assert expand_days("wed") == {2}


def test_overnight_hours_do_not_close_early():
    """22:00~02:00 영업장은 자정 넘어서도 열려 있어야 한다."""
    bar = make_place("plc_bar", open_hours=[{"days": "mon-sun", "open": "22:00", "close": "02:00"}])
    assert minutes_until_close(bar, date(2026, 8, 3), 23 * 60) == 3 * 60


def test_local_boost_is_gated_by_affinity(config):
    """관심사와 안 맞는 로컬 가게는 부스트를 약하게 받아야 한다.

    실측 근거: 시드의 로컬 파트너 62곳이 전부 음식점이라, 게이팅이 없으면
    '자연+카페' 사용자의 상위 3곳이 모두 국수집이 됐다.
    """
    local_food = make_place("plc_local", category="food", is_local_partner=True)
    ctx = make_ctx()

    matched = TravelerProfile(interests=[Interest.FOOD])
    mismatched = TravelerProfile(interests=[Interest.NATURE])

    high = score_place(local_food, PlaceFeature(), ctx, matched, config)
    low = score_place(local_food, PlaceFeature(), ctx, mismatched, config)
    assert high.contributions["local_partner"] > low.contributions["local_partner"]

    # 그래도 0은 아니다 — 게이트 하한만큼은 남아 KR3 목표가 완전히 죽지 않는다.
    assert low.contributions["local_partner"] > 0


def test_local_quota_survives_the_gate(config):
    """게이팅 후에도 상위 N에 로컬 1곳은 들어가야 한다 (PRD KR3)."""
    non_local = [
        make_place(f"plc_n{i}", lat=33.4990 - i * 0.0004, lng=126.5300, category="attraction")
        for i in range(config["ranking"]["top_n"] + 3)
    ]
    local_food = make_place("plc_local", category="food", is_local_partner=True,
                            lat=33.4960, lng=126.5290)
    profile = TravelerProfile(interests=[Interest.NATURE])  # 음식점과 안 맞는 관심사

    picked, _ = rank_places(non_local + [local_food], {}, make_ctx(), profile, config)
    assert "plc_local" in {s.place_id for s in picked}
