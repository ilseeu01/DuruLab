"""장소/경로 추천 스코어러.

사용 예 (Claude search_places 도구 안에서):

    from app.services.recommend import (
        PlaceFeature, SlotContext, TravelerProfile, load_weights, rank_places,
    )

    config = load_weights()
    picked, rejected = rank_places(candidates, feature_map, ctx, profile, config)
    #  → picked[:n]만 Claude 컨텍스트에 넣는다. picked[i].top_reasons()는 reason_i18n 근거.
"""

from .features import (
    PlaceFeature,
    SlotContext,
    haversine_km,
    mock_fare_krw,
    mock_travel_minutes,
)
from .profile import (
    Companion,
    Gender,
    Interest,
    Pace,
    TravelerProfile,
    interest_category_scores,
    party_size_bucket,
    resolve_weights,
)
from .scorer import Rejection, ScoredPlace, load_weights, rank_places, score_place

__all__ = [
    "Companion",
    "Gender",
    "Interest",
    "Pace",
    "PlaceFeature",
    "Rejection",
    "ScoredPlace",
    "SlotContext",
    "TravelerProfile",
    "haversine_km",
    "interest_category_scores",
    "load_weights",
    "mock_fare_krw",
    "mock_travel_minutes",
    "party_size_bucket",
    "rank_places",
    "resolve_weights",
    "score_place",
]
