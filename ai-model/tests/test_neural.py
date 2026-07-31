"""투타워 모델 추론 테스트.

가장 위험한 버그는 **학습 시점과 추론 시점의 프로필 인코딩 순서가 어긋나는 것**이다.
어긋나도 예외가 나지 않고 점수만 조용히 무의미해진다. 그래서 두 구현을 직접 비교한다.
"""

from __future__ import annotations

import pytest

from app.services.recommend import Companion, Gender, Interest, TravelerProfile

np = pytest.importorskip("numpy", reason="numpy 미설치 환경에서는 신경망 경로를 건너뛴다")


def test_profile_encoding_matches_training():
    """neural.py의 인코딩이 train_two_tower.py의 것과 정확히 같아야 한다."""
    from app.services.recommend.neural import TwoTowerModel
    from app.services.recommend.profile import party_size_bucket
    from tools.nn.train_two_tower import (
        COMPANIONS,
        GENDERS,
        PARTY_BUCKETS,
        PROFILE_DIM,
        encode_profile,
    )

    schema = {
        "genders": list(GENDERS),
        "companions": list(COMPANIONS),
        "party_buckets": list(PARTY_BUCKETS),
        "interests": [i.value for i in Interest],
    }
    dummy = TwoTowerModel(
        place_ids=[],
        index={},
        item_vectors=np.zeros((0, 4), dtype=np.float32),
        user_w1=np.zeros((4, PROFILE_DIM), dtype=np.float32),
        user_b1=np.zeros(4, dtype=np.float32),
        user_w2=np.zeros((4, 4), dtype=np.float32),
        user_b2=np.zeros(4, dtype=np.float32),
        user_ln_w=np.ones(4, dtype=np.float32),
        user_ln_b=np.zeros(4, dtype=np.float32),
        schema=schema,
        holdout_pair_accuracy=0.0,
    )

    cases = [
        TravelerProfile(
            companion=Companion.FAMILY,
            gender=Gender.FEMALE,
            party_size=4,
            interests=[Interest.NATURE, Interest.CAFE],
        ),
        TravelerProfile(companion=Companion.GROUP, party_size=7, interests=[Interest.PACKAGE]),
        TravelerProfile(companion=Companion.SOLO),  # 성별·인원 미입력
    ]
    for profile in cases:
        expected = encode_profile(
            profile.gender.value if profile.gender else None,
            profile.companion.value,
            party_size_bucket(profile.party_size) or "2",
            tuple(i.value for i in profile.interests),
        )
        actual = dummy.encode_profile(profile)
        # 인원 미입력이면 학습 쪽은 기본 버킷을 쓰므로 그 축만 0으로 맞춰 비교한다
        if profile.party_size is None:
            start = len(GENDERS) + len(COMPANIONS)
            expected[start : start + len(PARTY_BUCKETS)] = 0.0
        assert np.array_equal(expected, actual), f"{profile}: 인코딩 불일치"


def test_interest_vocabulary_matches_training():
    """온보딩 스타일 6개가 학습 코드의 어휘와 같아야 한다."""
    from tools.nn.train_two_tower import INTERESTS

    assert {i.value for i in Interest} == set(INTERESTS)


def test_missing_model_is_not_an_error():
    """모델 파일이 없으면 None — 학습 전에도 서버가 떠야 한다."""
    from app.services.recommend.neural import load_model

    assert load_model("/tmp/does-not-exist-duru-model.npz") is None


def test_ranking_works_without_neural_model():
    """신경망이 없어도 점수가 나오고 neural_affinity는 중립으로 들어간다."""
    from datetime import date

    from app.services.recommend import PlaceFeature, SlotContext, load_weights, score_place

    place = {
        "id": "plc_a",
        "name_ko": "테스트",
        "addr_road_ko": "제주특별자치도 제주시 문연로 6",
        "lat": 33.489,
        "lng": 126.50,
        "category": "attraction",
        "indoor": False,
        "open_hours": [],
        "closed_dates": [],
        "payment": ["card"],
        "is_local_partner": False,
        "phone": "064-000-0000",
    }
    ctx = SlotContext(
        on=date(2026, 8, 3),
        slot_start_min=600,
        anchor_lat=33.4996,
        anchor_lng=126.5312,
        day_area="jeju_city",
    )
    scored = score_place(place, PlaceFeature(), ctx, TravelerProfile(), load_weights())
    assert "neural_affinity" in scored.missing
    assert 0.0 <= scored.score <= 1.0
