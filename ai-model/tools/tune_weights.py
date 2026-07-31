#!/usr/bin/env python
"""route_weights.yaml의 base_weights를 평가하고 학습한다.

두 가지만 한다:

  evaluate  골든셋(사람이 만든 정답 일정)으로 현재 가중치를 채점한다. Stage 0.
  fit       선호 쌍(pairs)으로 Bradley-Terry 로지스틱 회귀를 돌려 가중치를 제안한다. Stage 1~2.

왜 선형 모델인가: 학습 결과가 그대로 사람이 읽는 YAML 숫자로 환원되어야 한다.
LightGBM 같은 모델로 갈아타는 시점과 조건은 RECOMMEND-두루.md §4에 적어 두었다.

`fit`은 파일을 직접 고치지 않는다. 제안값을 출력/저장할 뿐이고, 사람이 주석을 보며
YAML에 옮긴 뒤 weights_version과 changelog를 올린다. 주석이 곧 설계 근거라서 자동 덮어쓰기를 막았다.

실행:
  cd server
  python tools/tune_weights.py evaluate --golden data/golden.example.jsonl
  python tools/tune_weights.py fit --pairs data/pairs.jsonl --golden data/golden.example.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterator, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.recommend.features import PlaceFeature, SlotContext, compute_features  # noqa: E402
from app.services.recommend.profile import (  # noqa: E402
    TravelerProfile,
    interest_category_scores,
    resolve_weights,
)
from app.services.recommend.scorer import hard_filter_rule, load_weights, rank_places  # noqa: E402


@dataclass(slots=True)
class Candidate:
    place: dict[str, Any]
    feature: PlaceFeature


@dataclass(slots=True)
class Example:
    profile: TravelerProfile
    ctx: SlotContext
    candidates: list[Candidate]
    gold_place_ids: set[str]


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"파일이 없다: {path}\n형식은 RECOMMEND-두루.md §3-E 참조")
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            raw = raw.strip()
            if not raw or raw.startswith("//"):
                continue
            try:
                yield json.loads(raw)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no} JSON 파싱 실패 — {exc}") from exc


def parse_context(payload: Mapping[str, Any]) -> SlotContext:
    data = dict(payload)
    data["on"] = date.fromisoformat(data["on"])
    if "next_anchor" in data and data["next_anchor"] is not None:
        data["next_anchor"] = tuple(data["next_anchor"])
    if "planned_place_ids" in data:
        data["planned_place_ids"] = set(data["planned_place_ids"])
    return SlotContext(**data)


def parse_candidate(payload: Mapping[str, Any]) -> Candidate:
    return Candidate(
        place=dict(payload["place"]),
        feature=PlaceFeature(**payload.get("feature", {})),
    )


def parse_example(payload: Mapping[str, Any]) -> Example:
    return Example(
        profile=TravelerProfile(**payload.get("profile", {})),
        ctx=parse_context(payload["context"]),
        candidates=[parse_candidate(c) for c in payload["candidates"]],
        gold_place_ids=set(payload.get("gold_place_ids", [])),
    )


def feature_vector(
    candidate: Candidate, example: Example, config: Mapping[str, Any], order: list[str]
) -> list[float]:
    """None(데이터 없음)을 neutral_values로 채운 고정 순서 벡터."""
    neutral = config.get("neutral_values", {})
    values = compute_features(
        candidate.place,
        candidate.feature,
        example.ctx,
        example.profile,
        config,
        interest_category_scores(config, example.profile),
    )
    return [
        float(values[name]) if values[name] is not None else float(neutral.get(name, 0.5))
        for name in order
    ]


# ---------------------------------------------------------------------------
# evaluate — Stage 0
# ---------------------------------------------------------------------------


def evaluate(config: Mapping[str, Any], examples: list[Example]) -> dict[str, float]:
    """골든셋 지표.

    Recall@N   정답 장소가 상위 N 후보에 들어온 비율. 이게 스코어러의 1차 책임이다
               (Claude에게 정답을 보여주기라도 해야 고를 수 있다).
    MRR        정답의 순위 역수 평균. 상위에 얼마나 앞세웠는지.
    local_hit  로컬 가게가 상위 N에 든 슬롯 비율 (PRD KR3 가드레일).
    gold_drop  정답이 하드 필터에 걸린 횟수 — 0이 아니면 필터가 과하다는 뜻이므로 최우선 수정.
    """
    top_n = int(config["ranking"]["top_n"])
    recalls: list[float] = []
    reciprocal: list[float] = []
    local_hits = 0
    gold_dropped = 0
    trivial_slots = 0  # 후보 수 ≤ top_n → Recall@N이 자동 만점이 되는 슬롯
    rejection_counts: dict[str, int] = {}

    for example in examples:
        places = [c.place for c in example.candidates]
        features = {str(c.place["id"]): c.feature for c in example.candidates}

        for candidate in example.candidates:
            if str(candidate.place["id"]) not in example.gold_place_ids:
                continue
            rule = hard_filter_rule(
                candidate.place, candidate.feature, example.ctx, config, example.profile
            )
            if rule is not None:
                gold_dropped += 1
                rejection_counts[f"GOLD:{rule}"] = rejection_counts.get(f"GOLD:{rule}", 0) + 1

        picked, rejected = rank_places(
            places, features, example.ctx, example.profile, config, top_n=top_n
        )
        for item in rejected:
            rejection_counts[item.rule] = rejection_counts.get(item.rule, 0) + 1

        picked_ids = [s.place_id for s in picked]
        if len(places) - len(rejected) <= top_n:
            trivial_slots += 1
        if example.gold_place_ids:
            hit = len(example.gold_place_ids & set(picked_ids))
            recalls.append(hit / len(example.gold_place_ids))
            ranks = [i + 1 for i, pid in enumerate(picked_ids) if pid in example.gold_place_ids]
            reciprocal.append(1 / min(ranks) if ranks else 0.0)

        local_ids = {str(p["id"]) for p in places if p.get("is_local_partner")}
        if local_ids and local_ids & set(picked_ids):
            local_hits += 1

    total = max(1, len(examples))
    report = {
        f"recall@{top_n}": sum(recalls) / max(1, len(recalls)),
        "mrr": sum(reciprocal) / max(1, len(reciprocal)),
        "local_hit_rate": local_hits / total,
        "gold_dropped_by_filter": float(gold_dropped),
        "trivial_slot_rate": trivial_slots / total,
    }
    report["_rejections"] = rejection_counts  # type: ignore[assignment]
    return report


def print_report(title: str, report: Mapping[str, Any]) -> None:
    print(f"\n== {title} ==")
    for key, value in report.items():
        if key.startswith("_"):
            continue
        print(f"  {key:26} {value:.4f}")
    trivial = float(report.get("trivial_slot_rate", 0.0))
    if trivial > 0:
        print(
            f"  ⚠ 슬롯의 {trivial:.0%}가 후보 수 ≤ top_n이라 Recall@N이 자동 만점이다.\n"
            "    골든셋 슬롯마다 top_n의 3배 이상 후보를 넣어야 지표가 의미를 갖는다. MRR을 먼저 볼 것."
        )
    rejections = report.get("_rejections") or {}
    if rejections:
        print("  하드 필터 제외 내역 (많은 순):")
        for rule, count in sorted(rejections.items(), key=lambda kv: -kv[1]):
            flag = "  ← 정답이 걸렸다!" if rule.startswith("GOLD:") else ""
            print(f"    {rule:28} {count}{flag}")


# ---------------------------------------------------------------------------
# fit — Stage 1~2 (Bradley-Terry)
# ---------------------------------------------------------------------------


def build_pairs(
    config: Mapping[str, Any], examples: list[Example], order: list[str]
) -> list[list[float]]:
    """(정답, 비정답) 쌍마다 피처 차분 벡터을 만든다. 라벨은 항상 '앞이 이김'."""
    diffs: list[list[float]] = []
    for example in examples:
        winners = [c for c in example.candidates if str(c.place["id"]) in example.gold_place_ids]
        losers = [c for c in example.candidates if str(c.place["id"]) not in example.gold_place_ids]
        for win in winners:
            wv = feature_vector(win, example, config, order)
            for lose in losers:
                lv = feature_vector(lose, example, config, order)
                diffs.append([a - b for a, b in zip(wv, lv)])
    return diffs


def fit_bradley_terry(
    diffs: list[list[float]],
    order: list[str],
    start: Mapping[str, float],
    guardrails: Mapping[str, Any],
    *,
    epochs: int = 400,
    lr: float = 0.5,
    l2: float = 0.01,
) -> tuple[dict[str, float], float]:
    """P(win) = sigmoid(w·(f_win - f_lose))의 로그우도를 경사하강으로 최대화.

    가드레일을 매 스텝 투영(projection)한다: 음수 금지, 상한 클램프, frozen 고정.
    학습이 가중치 파일의 불변 조건을 깨지 못하게 하는 게 요점이다.
    """
    frozen = set(guardrails.get("frozen_weights", ()))
    global_lo = float(guardrails.get("min_weight", 0.0))
    hi = float(guardrails.get("max_weight", float("inf")))
    floors: Mapping[str, float] = guardrails.get("min_weight_per_feature", {})
    lows = [max(global_lo, float(floors.get(name, global_lo))) for name in order]

    weights = [float(start[name]) for name in order]
    initial_sum = sum(weights) or 1.0
    n = max(1, len(diffs))

    loss = float("nan")
    for _ in range(epochs):
        grad = [0.0] * len(order)
        loss = 0.0
        for diff in diffs:
            z = sum(w * d for w, d in zip(weights, diff))
            p = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
            loss -= math.log(max(p, 1e-12))
            for i, d in enumerate(diff):
                grad[i] += (p - 1.0) * d  # -∂logP/∂w
        loss = loss / n + l2 * sum(w * w for w in weights)

        for i, name in enumerate(order):
            if name in frozen:
                continue
            step = grad[i] / n + 2 * l2 * weights[i]
            weights[i] = min(max(weights[i] - lr * step, lows[i]), hi)

    # BT는 가중치 전체 스케일에 자유도가 있다. 사람이 프라이어와 비교할 수 있도록
    # 총합을 원래 값으로 되돌린다(순위는 스케일에 불변).
    current_sum = sum(weights) or 1.0
    scale = initial_sum / current_sum
    scaled = {
        name: (
            float(start[name])
            if name in frozen
            else min(max(w * scale, low), hi)  # 재스케일 후에도 하한을 다시 지킨다
        )
        for name, w, low in zip(order, weights, lows)
    }
    return scaled, loss


def main() -> int:
    parser = argparse.ArgumentParser(description="두루 추천 가중치 평가·학습")
    parser.add_argument("command", choices=["evaluate", "fit"])
    parser.add_argument("--golden", type=Path, help="골든셋 jsonl")
    parser.add_argument("--pairs", type=Path, help="선호 쌍 jsonl (없으면 --golden으로 쌍을 만든다)")
    parser.add_argument("--weights", type=Path, help="route_weights.yaml 경로(기본: 패키지 내부)")
    parser.add_argument("--out", type=Path, help="제안 가중치를 JSON으로 저장")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--l2", type=float, default=0.01)
    args = parser.parse_args()

    config = load_weights(str(args.weights) if args.weights else None)
    order = list(config["base_weights"])

    source = args.pairs or args.golden
    if source is None:
        raise SystemExit("--golden 또는 --pairs 중 하나는 필요하다")
    examples = [parse_example(row) for row in read_jsonl(source)]
    print(f"예제 {len(examples)}건 로드: {source}")

    if args.command == "evaluate":
        print_report(f"현재 가중치 v{config['weights_version']}", evaluate(config, examples))
        return 0

    diffs = build_pairs(config, examples, order)
    if not diffs:
        raise SystemExit("선호 쌍을 만들 수 없다 — gold_place_ids가 비어 있는지 확인")
    print(f"선호 쌍 {len(diffs)}개로 학습")

    before = evaluate(config, examples)
    proposed, loss = fit_bradley_terry(
        diffs,
        order,
        config["base_weights"],
        config["guardrails"],
        epochs=args.epochs,
        lr=args.lr,
        l2=args.l2,
    )

    print(f"\n최종 loss {loss:.4f}")
    print("\n== 제안 base_weights (YAML에 옮길 값) ==")
    for name in order:
        old = float(config["base_weights"][name])
        new = proposed[name]
        arrow = "→" if abs(new - old) > 1e-6 else "="
        print(f"  {name:22} {old:6.3f} {arrow} {new:6.3f}")

    # 제안값으로 다시 채점 — 골든셋이 나빠지면 채택하지 않는다.
    trial = dict(config)
    trial["base_weights"] = proposed
    after = evaluate(trial, examples)
    print_report("학습 전", before)
    print_report("학습 후", after)

    top_n_key = f"recall@{config['ranking']['top_n']}"
    if after[top_n_key] < before[top_n_key] - 1e-9:
        print("\n⚠ 골든셋 Recall이 떨어졌다. 채택하지 말고 쌍 데이터 품질부터 확인할 것.")

    if args.out:
        args.out.write_text(
            json.dumps({"base_weights": proposed}, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n저장: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
