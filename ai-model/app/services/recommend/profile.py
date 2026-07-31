"""온보딩에서 받은 여행자 프로필 → 가중치 벡터 해석.

값 집합의 **단일 진실은 구현된 온보딩 코드**다:
`app-ios/Duru/Onboarding/OnboardingDraft.swift`의 Gender / Companion / TravelStyle / partySize.
그쪽이 바뀌면 여기와 route_weights.yaml(profile_modifiers · category_affinity)을 함께 고친다.

  성별 (선택)            남성 · 여성
  동행 (선택)            혼자 · 커플 · 친구 · 가족 · 부모님 · 단체
  인원                   1~10 (기본 2)
  여행 스타일 (복수 선택)  패키지 · 미식 · 휴양 · 액티비티 · 자연 · 카페

연령대 문항은 온보딩에 없다 — 그래서 age 관련 축·피처를 두지 않는다. 문항이 생기면
AgeBand enum + profile_modifiers.age_band + PlaceFeature.age_tags를 되살리면 된다.

주의: TravelerProfile은 아직 API-두루.md에 없는 필드다. 서버 내부 모델로만 쓰고,
`POST /trips`에 profile을 싣는 계약 변경은 RECOMMEND-두루.md §6 승인 후에 한다.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Mapping

from pydantic import BaseModel, Field


class Interest(StrEnum):
    """여행 스타일 (복수 선택). OnboardingDraft.swift의 TravelStyle과 1:1."""

    PACKAGE = "package"  # 패키지 🧳 — ⚠ 의미 확인 필요 (RECOMMEND-두루.md §1 참조)
    FOOD = "food"  # 미식 🍜
    RESORT = "resort"  # 휴양 🌊
    ACTIVITY = "activity"  # 액티비티 🏄
    NATURE = "nature"  # 자연 🌿
    CAFE = "cafe"  # 카페 ☕


class Gender(StrEnum):
    """성별. 온보딩 화면의 2개 선택지와 1:1.

    점수에 어떻게 쓰이는지는 route_weights.yaml §4 gender 주석 참조 —
    고정관념을 손으로 넣지 않고, 중립에서 출발해 데이터로 학습하는 세그먼트 축이다.
    """

    FEMALE = "female"  # 여성
    MALE = "male"  # 남성


class Companion(StrEnum):
    """동행자. 온보딩 화면의 6개 선택지와 1:1."""

    SOLO = "solo"  # 혼자
    COUPLE = "couple"  # 커플
    FRIENDS = "friends"  # 친구
    FAMILY = "family"  # 가족
    PARENTS = "parents"  # 부모님
    GROUP = "group"  # 단체


PARTY_SIZE_RANGE = (1, 10)  # OnboardingDraft.partySizeRange


def party_size_bucket(size: int | None) -> str | None:
    """인원 수 → 수정자 축 값. 버킷으로 묶는 이유: 3명과 4명의 차이는 의미가 없고,
    5명 이상에서 '택시 한 대에 안 탄다'는 질적 변화가 생긴다."""
    if size is None:
        return None
    if size <= 1:
        return "1"
    if size == 2:
        return "2"
    if size <= 4:
        return "3_4"
    return "5plus"


class Pace(StrEnum):
    """여행 속도. 현재 온보딩 UI에는 문항이 없다.

    축은 남겨 둔다 — 트립 일수 대비 항목 수로 추정하거나, 나중에 문항이 추가되면
    바로 쓸 수 있다. 미입력이면 이 축의 수정자를 건너뛴다(= 기본 상한·가중치 사용).
    """

    RELAXED = "relaxed"
    BALANCED = "balanced"
    PACKED = "packed"


class TravelerProfile(BaseModel):
    """온보딩 입력. 모든 필드가 선택 — 미입력 축은 수정자를 건너뛴다."""

    companion: Companion = Companion.SOLO
    interests: list[Interest] = Field(default_factory=list)
    gender: Gender | None = None
    party_size: int | None = Field(default=None, ge=PARTY_SIZE_RANGE[0], le=PARTY_SIZE_RANGE[1])
    pace: Pace | None = None  # UI 문항 없음 (위 Pace 주석 참조)

    def modifier_axes(self) -> dict[str, str]:
        """profile_modifiers에서 조회할 (축 이름 → 값) 쌍. None인 축은 제외."""
        axes: dict[str, str] = {"companion": self.companion.value}
        if self.gender is not None:
            axes["gender"] = self.gender.value
        bucket = party_size_bucket(self.party_size)
        if bucket is not None:
            axes["party_size"] = bucket
        if self.pace is not None:
            axes["pace"] = self.pace.value
        return axes

    def segment_key(self) -> str:
        """세그먼트별 학습(RECOMMEND-두루.md §4)에서 쓰는 키.

        gender가 모델 입력으로 실제 작동하는 지점이 여기다 — 세그먼트를 나누는 축.
        """
        parts = [self.companion.value, self.gender.value if self.gender else "na"]
        parts.append(party_size_bucket(self.party_size) or "na")
        parts.append("+".join(sorted(i.value for i in self.interests)) or "none")
        return "|".join(parts)


def resolve_weights(config: Mapping[str, Any], profile: TravelerProfile) -> dict[str, float]:
    """base_weights에 프로필 축별 계수를 곱해 최종 가중치를 만든다.

    - 여러 축의 계수는 곱셈으로 합성한다 (family × relaxed → 이동 가중치 1.45×1.3).
    - guardrails의 max_weight / min_weight / min_weight_per_feature로 클램프한다.
    - guardrails.frozen_weights에 있는 피처는 프로필 수정자를 적용하지 않는다.
    """
    base: Mapping[str, float] = config["base_weights"]
    modifiers: Mapping[str, Mapping[str, Mapping[str, float]]] = config.get("profile_modifiers", {})
    guardrails: Mapping[str, Any] = config.get("guardrails", {})

    frozen = set(guardrails.get("frozen_weights", ()) or ())
    floors: Mapping[str, float] = guardrails.get("min_weight_per_feature", {}) or {}
    global_lo = float(guardrails.get("min_weight", 0.0))
    hi = float(guardrails.get("max_weight", float("inf")))

    resolved = {name: float(value) for name, value in base.items()}

    for axis, axis_value in profile.modifier_axes().items():
        axis_table = modifiers.get(axis, {})
        for feature, factor in (axis_table.get(axis_value) or {}).items():
            if feature in frozen:
                continue
            if feature not in resolved:
                # 오타로 조용히 무시되면 튜닝이 안 되므로 즉시 터뜨린다.
                raise KeyError(
                    f"profile_modifiers.{axis}.{axis_value}의 '{feature}'가 base_weights에 없다"
                )
            resolved[feature] *= float(factor)

    return {
        name: min(max(value, max(global_lo, float(floors.get(name, global_lo)))), hi)
        for name, value in resolved.items()
    }


def interest_category_scores(
    config: Mapping[str, Any], profile: TravelerProfile
) -> dict[str, float]:
    """선택한 여행 스타일의 카테고리 친화도를 카테고리별 최댓값으로 합성한다.

    합산이 아니라 최댓값인 이유: 스타일을 많이 고른 사용자의 모든 카테고리가
    1.0으로 포화되면 category_affinity 피처가 정보를 잃는다.
    아무것도 안 골랐으면 모든 카테고리를 중립(0.5)으로 둔다.
    """
    table: Mapping[str, Mapping[str, float]] = config["category_affinity"]["interests"]
    categories = {c for scores in table.values() for c in scores}

    if not profile.interests:
        return {c: 0.5 for c in categories}

    merged: dict[str, float] = {c: 0.0 for c in categories}
    for interest in profile.interests:
        for category, score in table.get(interest.value, {}).items():
            merged[category] = max(merged[category], float(score))
    return merged
