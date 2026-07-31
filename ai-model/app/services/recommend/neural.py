"""투타워 모델 추론 — numpy만 사용.

학습은 tools/nn/train_two_tower.py가 torch로 하고, 여기서는 저장된 가중치로
전방 계산만 한다. **서버 런타임에 torch가 필요 없다** — FastAPI 배포가 가벼워지고,
추론이 결정론적이며(같은 입력 = 같은 점수) 응답 시간이 밀리초다.

아이템 벡터는 학습 시점에 미리 계산해 저장한다. 런타임에는 유저 벡터 하나를 만들고
내적만 하면 되므로 장소 수가 늘어도 비용이 거의 안 오른다.

모델 파일이 없으면 조용히 비활성화된다 — 학습 전에도 서버가 뜨게 하려는 것이다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .profile import TravelerProfile, party_size_bucket

# 저장소 루트의 model/ 에 둔다 — 가중치 파일을 코드와 분리해 찾기 쉽게 했다.
MODEL_PATH = Path(__file__).resolve().parents[3] / "model" / "two_tower.npz"


@dataclass(slots=True)
class TwoTowerModel:
    place_ids: list[str]
    index: dict[str, int]
    item_vectors: np.ndarray  # [N, D], 이미 L2 정규화됨
    user_w1: np.ndarray
    user_b1: np.ndarray
    user_w2: np.ndarray
    user_b2: np.ndarray
    user_ln_w: np.ndarray
    user_ln_b: np.ndarray
    schema: dict[str, list[str]]
    holdout_pair_accuracy: float

    def encode_profile(self, profile: TravelerProfile) -> np.ndarray:
        """학습 시점의 encode_profile과 **반드시 동일한 순서**여야 한다.

        순서가 어긋나면 점수가 조용히 무의미해진다 — 그래서 스키마를 모델 파일에
        같이 저장하고 여기서 그것만 보고 인코딩한다(코드 상수를 두지 않는다).
        """
        genders = self.schema["genders"]
        companions = self.schema["companions"]
        buckets = self.schema["party_buckets"]
        interests = self.schema["interests"]

        size = len(genders) + len(companions) + len(buckets) + len(interests)
        vector = np.zeros(size, dtype=np.float32)

        offset = 0
        if profile.gender is not None and profile.gender.value in genders:
            vector[offset + genders.index(profile.gender.value)] = 1.0
        offset += len(genders)

        if profile.companion.value in companions:
            vector[offset + companions.index(profile.companion.value)] = 1.0
        offset += len(companions)

        bucket = party_size_bucket(profile.party_size)
        if bucket in buckets:
            vector[offset + buckets.index(bucket)] = 1.0
        offset += len(buckets)

        for interest in profile.interests:
            if interest.value in interests:
                vector[offset + interests.index(interest.value)] = 1.0
        return vector

    def user_vector(self, profile: TravelerProfile) -> np.ndarray:
        x = self.encode_profile(profile)
        h = self.user_w1 @ x + self.user_b1
        h = np.maximum(h, 0.0)  # ReLU
        h = self.user_w2 @ h + self.user_b2
        # LayerNorm (torch 기본 eps=1e-5)
        h = (h - h.mean()) / np.sqrt(h.var() + 1e-5)
        h = h * self.user_ln_w + self.user_ln_b
        norm = np.linalg.norm(h)
        return (h / norm if norm > 1e-6 else h).astype(np.float32)

    def scores(self, profile: TravelerProfile) -> np.ndarray:
        """모든 장소에 대한 [0,1] 점수. 코사인(-1~1)을 선형 변환한다."""
        cosine = self.item_vectors @ self.user_vector(profile)
        return ((cosine + 1.0) * 0.5).astype(np.float32)

    def score_map(self, profile: TravelerProfile) -> dict[str, float]:
        values = self.scores(profile)
        return {pid: float(values[i]) for pid, i in self.index.items()}


@lru_cache(maxsize=2)
def load_model(path: str | None = None) -> TwoTowerModel | None:
    """모델이 없으면 None — 학습 전에도 서버가 뜨게 한다."""
    target = Path(path) if path else MODEL_PATH
    if not target.exists():
        return None

    data = np.load(target, allow_pickle=True)
    place_ids = [str(x) for x in data["place_ids"]]
    return TwoTowerModel(
        place_ids=place_ids,
        index={pid: i for i, pid in enumerate(place_ids)},
        item_vectors=data["item_vectors"].astype(np.float32),
        user_w1=data["user_w1"].astype(np.float32),
        user_b1=data["user_b1"].astype(np.float32),
        user_w2=data["user_w2"].astype(np.float32),
        user_b2=data["user_b2"].astype(np.float32),
        user_ln_w=data["user_ln_w"].astype(np.float32),
        user_ln_b=data["user_ln_b"].astype(np.float32),
        schema=json.loads(str(data["profile_schema"])),
        holdout_pair_accuracy=float(data["holdout_pair_accuracy"]),
    )
