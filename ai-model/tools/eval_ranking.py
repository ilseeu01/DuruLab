#!/usr/bin/env python
"""신경망 ON/OFF 정량 비교.

지표 3개를 본다. 첫 번째는 태그 기반이라 학습 신호와 겹치므로 **단독으로 신뢰하면 안 되고**,
두 번째·세 번째가 독립적인 확인이다.

  ① tag_match      상위 N의 태그 유도 적합도 평균 (학습 신호와 겹침 — 내부 정합성 확인)
  ② foreign_visits 상위 N의 외국인 방문자 수 **평균** (태그와 무관 — 품질이 떨어지지 않았나)
                   중위값은 못 쓴다: 외국인 통계가 46곳뿐이라 상위 12의 중위값이 항상 0이다
  ③ coldstart_var  **태그 없는 장소만** 후보로 놓고 두 프로필을 비교했을 때 상위 집합이
                   얼마나 갈리는가(1 - Jaccard). 신경망이 없으면 태그 없는 곳은 전부
                   중립값이라 프로필과 무관하게 같은 순서가 나온다 → 0에 가깝다.
                   오르면 텍스트만으로 개인화가 작동한다는 뜻이다.

실행:
  cd server
  python tools/eval_ranking.py --profiles 300
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from app.services.recommend import (  # noqa: E402
    Companion,
    Gender,
    Interest,
    PlaceFeature,
    SlotContext,
    TravelerProfile,
    load_weights,
    rank_places,
)
from tools.nn.train_two_tower import match_score  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
ANCHORS = {  # 권역별 대표 앵커 (숙소 위치를 흉내낸다)
    "jeju_city": (33.4996, 126.5312),
    "seogwipo": (33.2541, 126.5601),
    "seongsan": (33.4581, 126.9425),
    "aewol": (33.4630, 126.3100),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="신경망 ON/OFF 정량 비교")
    parser.add_argument("--profiles", type=int, default=300)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    places = json.loads((DATA / "places.public.json").read_text(encoding="utf-8"))
    raw = json.loads((DATA / "place_features.public.json").read_text(encoding="utf-8"))
    features = {pid: PlaceFeature.from_dict(d) for pid, d in raw.items()}
    config = load_weights()
    rng = np.random.default_rng(args.seed)

    # 태그가 실제로 붙은 장소 (companion_tags가 있는 곳) — 콜드스타트 판정 기준
    tagged = {pid for pid, d in raw.items() if d.get("companion_tags")}
    print(f"시드 {len(places)}곳 · 태그 있음 {len(tagged)} / 없음 {len(places) - len(tagged)}")

    samples = []
    for _ in range(args.profiles):
        companion = Companion(str(rng.choice([c.value for c in Companion])))
        k = int(rng.integers(1, 4))
        interests = [Interest(v) for v in rng.choice([i.value for i in Interest], k, replace=False)]
        gender = rng.choice([Gender.FEMALE.value, Gender.MALE.value, None])
        profile = TravelerProfile(
            companion=companion,
            gender=Gender(gender) if gender else None,
            party_size=int(rng.integers(1, 9)),
            interests=interests,
        )
        area = str(rng.choice(list(ANCHORS)))
        hour = int(rng.choice([10, 12, 14, 16, 18]))
        samples.append((profile, area, hour))

    results: dict[bool, dict[str, list[float]]] = {
        True: {"tag": [], "foreign": [], "cold": []},
        False: {"tag": [], "foreign": [], "cold": []},
    }

    # 콜드스타트 실험용: 태그가 없는 장소만 후보로 남긴다
    untagged_places = [p for p in places if p["id"] not in tagged]
    print(f"콜드스타트 실험 후보(태그 없음) {len(untagged_places)}곳")

    # 서로 확실히 다른 프로필 쌍 — 신경망이 없으면 두 결과가 같아야 한다
    probe_pairs = [
        (TravelerProfile(companion=Companion.FAMILY, party_size=4,
                         interests=[Interest.ACTIVITY]),
         TravelerProfile(companion=Companion.SOLO, party_size=1,
                         interests=[Interest.CAFE])),
        (TravelerProfile(companion=Companion.PARENTS, party_size=3,
                         interests=[Interest.RESORT]),
         TravelerProfile(companion=Companion.FRIENDS, party_size=4,
                         interests=[Interest.NATURE])),
    ]

    for use_neural in (False, True):
        for profile, area, hour in samples:
            lat, lng = ANCHORS[area]
            ctx = SlotContext(
                on=date(2026, 8, 3), slot_start_min=hour * 60,
                anchor_lat=lat, anchor_lng=lng, day_area=area,
            )
            picked, _ = rank_places(
                places, features, ctx, profile, config,
                top_n=args.top, use_neural=use_neural,
            )
            if not picked:
                continue

            interests = tuple(i.value for i in profile.interests)
            scores = [
                match_score(
                    profile.companion.value, interests,
                    raw[s.place_id].get("companion_tags") or [],
                    raw[s.place_id].get("theme_tags") or [],
                )
                for s in picked
            ]
            results[use_neural]["tag"].append(statistics.mean(scores))

            visits = [raw[s.place_id].get("foreign_visitors") or 0 for s in picked]
            results[use_neural]["foreign"].append(statistics.mean(visits))

        # ③ 콜드스타트: 태그 없는 장소만 놓고 프로필을 바꿨을 때 상위 집합이 갈리는지
        for profile_a, profile_b in probe_pairs:
            for area in ("jeju_city", "seogwipo"):
                lat, lng = ANCHORS[area]
                ctx = SlotContext(on=date(2026, 8, 3), slot_start_min=10 * 60,
                                  anchor_lat=lat, anchor_lng=lng, day_area=area)
                top_a, _ = rank_places(untagged_places, features, ctx, profile_a, config,
                                       top_n=args.top, use_neural=use_neural)
                top_b, _ = rank_places(untagged_places, features, ctx, profile_b, config,
                                       top_n=args.top, use_neural=use_neural)
                set_a = {s.place_id for s in top_a}
                set_b = {s.place_id for s in top_b}
                if not set_a or not set_b:
                    continue
                jaccard = len(set_a & set_b) / len(set_a | set_b)
                results[use_neural]["cold"].append(1.0 - jaccard)

    print(f"\n프로필 {len(samples)}개 × 상위 {args.top}곳\n")
    header = f"  {'지표':22s} {'OFF':>10s} {'ON':>10s} {'변화':>10s}"
    print(header)
    print("  " + "─" * (len(header) - 2))
    for key, label, fmt in (
        ("tag", "① 태그 적합도 평균", "{:.4f}"),
        ("foreign", "② 외국인 방문 중위값", "{:.0f}"),
        ("cold", "③ 콜드스타트 변별력", "{:.1%}"),
    ):
        off = statistics.mean(results[False][key])
        on = statistics.mean(results[True][key])
        delta = on - off
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "=")
        print(f"  {label:22s} {fmt.format(off):>10s} {fmt.format(on):>10s} "
              f"{arrow}{fmt.format(abs(delta)):>9s}")

    print("\n  ① 학습 신호와 겹치므로 내부 정합성 확인용. 오르는 게 정상이고, 안 오르면"
          "\n     결합 가중치(neural_affinity)가 너무 낮다는 뜻이다."
          "\n  ② 태그와 무관한 독립 지표. 크게 떨어지면 신경망이 유명한 곳을 밀어낸 것이다."
          "\n  ③ 태그 없는 1,239곳만 놓고 프로필을 바꿨을 때 상위 집합이 갈리는 정도."
          "\n     OFF에서 0에 가깝다면 그 장소들은 프로필과 무관하게 같은 순서였다는 뜻이고,"
          "\n     ON에서 오른다면 텍스트만으로 개인화가 작동한 것이다 — 이게 신경망의 존재 이유다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
