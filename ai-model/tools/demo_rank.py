#!/usr/bin/env python
"""시드 실데이터로 랭킹을 눈으로 확인한다.

가중치를 고친 뒤 "그래서 추천이 어떻게 달라졌나"를 즉시 보는 용도.
프로필만 바꿔 돌려보면 개인화가 실제로 먹히는지 알 수 있다.

실행:
  cd server
  python tools/demo_rank.py
  python tools/demo_rank.py --hour 13 --rain 0.9 --area seogwipo
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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

DATA = Path(__file__).resolve().parents[1] / "data"

# 제주시청 — 제주시 숙소를 앵커로 가정
ANCHOR = (33.4996, 126.5312)

PROFILES: dict[str, TravelerProfile] = {
    "혼자·자연+카페": TravelerProfile(
        companion=Companion.SOLO, gender=Gender.FEMALE, party_size=1,
        interests=[Interest.NATURE, Interest.CAFE],
    ),
    "가족4명·액티비티": TravelerProfile(
        companion=Companion.FAMILY, party_size=4,
        interests=[Interest.ACTIVITY, Interest.NATURE],
    ),
    "커플·미식": TravelerProfile(
        companion=Companion.COUPLE, party_size=2, interests=[Interest.FOOD],
    ),
    "단체6명·패키지": TravelerProfile(
        companion=Companion.GROUP, party_size=6, interests=[Interest.PACKAGE],
    ),
    "부모님·휴양": TravelerProfile(
        companion=Companion.PARENTS, party_size=3, interests=[Interest.RESORT],
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description="실데이터 랭킹 확인")
    parser.add_argument("--hour", type=int, default=10, help="슬롯 시작 시각 (기본 10)")
    parser.add_argument("--rain", type=float, default=0.0, help="강수확률 0~1")
    parser.add_argument("--alert", choices=["heavy_rain", "typhoon"], help="기상 특보")
    parser.add_argument("--area", default="jeju_city", help="그날의 주 권역")
    parser.add_argument("--top", type=int, default=6)
    parser.add_argument("--no-neural", action="store_true", help="투타워 점수 없이 (A/B 비교용)")
    args = parser.parse_args()

    places = json.loads((DATA / "places.public.json").read_text(encoding="utf-8"))
    raw_features = json.loads((DATA / "place_features.public.json").read_text(encoding="utf-8"))
    features = {pid: PlaceFeature.from_dict(data) for pid, data in raw_features.items()}
    config = load_weights()

    from app.services.recommend.neural import load_model
    model = load_model()
    tag = "OFF" if args.no_neural else (
        f"ON (홀드아웃 정확도 {model.holdout_pair_accuracy:.3f})" if model else "없음")
    print(f"시드 {len(places)}곳 · 가중치 v{config['weights_version']} · 신경망 {tag}")
    print(f"상황: {args.hour:02d}:00 · 앵커 제주시청 · 권역 {args.area}"
          f" · 강수 {args.rain:.0%}{' · ' + args.alert if args.alert else ''}\n")

    for label, profile in PROFILES.items():
        ctx = SlotContext(
            on=date(2026, 8, 3),
            slot_start_min=args.hour * 60,
            anchor_lat=ANCHOR[0],
            anchor_lng=ANCHOR[1],
            day_area=args.area,
            rain_prob=args.rain,
            weather_alert=args.alert,
        )
        picked, rejected = rank_places(
            places, features, ctx, profile, config, use_neural=not args.no_neural
        )

        print(f"── {label}  (이동상한 {_limit(config, profile)}분)")
        for rank, scored in enumerate(picked[: args.top], 1):
            place = next(p for p in places if p["id"] == scored.place_id)
            local = " ★로컬" if place["is_local_partner"] else ""
            reasons = ", ".join(scored.top_reasons(3))
            print(f"  {rank}. {place['name_ko'][:20]:22s} {place['category']:10s}"
                  f" {scored.score:.3f}{local}")
            print(f"     {reasons}")
        counts: dict[str, int] = {}
        for item in rejected:
            counts[item.rule] = counts.get(item.rule, 0) + 1
        print(f"  제외 {len(rejected)}곳: {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}\n")
    return 0


def _limit(config, profile) -> float | None:
    from app.services.recommend.scorer import max_travel_min_for

    return max_travel_min_for(config, profile)


if __name__ == "__main__":
    raise SystemExit(main())
