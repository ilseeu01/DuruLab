#!/usr/bin/env python
"""투타워 추천 모델 학습 (Bradley–Terry / BPR).

구조
    아이템 타워:  고정 텍스트 임베딩(384) ── Linear(384→D) ── LayerNorm ── 정규화
    유저 타워:    프로필 원핫(18) ── Linear(18→D) ── ReLU ── Linear(D→D) ── 정규화
    점수:         코사인 유사도

왜 이 크기인가
    학습 파라미터가 약 1.3만 개다. 텍스트 임베딩을 고정하고 투영층만 학습하기 때문이다.
    장소 1,956곳 규모에서 트랜스포머를 파인튜닝하면 과적합하고, 반대로 파라미터가
    너무 적으면 태그 조합을 표현하지 못한다. 그 사이를 노린 크기다.

학습 라벨은 VisitJeju 태그에서 유도한다 (사용자 로그가 0이므로).
    companion_tags에 프로필의 동행이 있으면 positive
    theme_tags에 프로필의 여행 스타일이 있으면 positive
    둘 다 없으면 negative
    → 이 규칙 자체는 단순하지만, 모델은 **텍스트에서** 그 규칙을 재현하는 법을 배운다.
      그래서 태그가 없는 장소(약 1,000곳)에도 점수를 줄 수 있다 — 이게 학습의 목적이다.

산출: server/app/services/recommend/two_tower.npz
    numpy만으로 추론할 수 있게 가중치를 저장한다 → FastAPI 런타임에 torch가 필요 없다.

실행:
  cd server
  python tools/nn/train_two_tower.py
  python tools/nn/train_two_tower.py --dim 32 --epochs 40
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

SERVER_DIR = Path(__file__).resolve().parents[2]
SEED_DIR = SERVER_DIR / "seed"
NN_DIR = SERVER_DIR / "data" / "nn"
OUT_PATH = SERVER_DIR / "model" / "two_tower.npz"

GENDERS = ("female", "male")
COMPANIONS = ("solo", "couple", "friends", "family", "parents", "group")
PARTY_BUCKETS = ("1", "2", "3_4", "5plus")
INTERESTS = ("package", "food", "resort", "activity", "nature", "cafe")

PROFILE_DIM = len(GENDERS) + len(COMPANIONS) + len(PARTY_BUCKETS) + len(INTERESTS)  # 18


def encode_profile(
    gender: str | None, companion: str, party_bucket: str, interests: tuple[str, ...]
) -> np.ndarray:
    """프로필 → 18차원 원핫/멀티핫. neural.py의 인코딩과 반드시 동일해야 한다."""
    vector = np.zeros(PROFILE_DIM, dtype=np.float32)
    offset = 0
    if gender in GENDERS:
        vector[offset + GENDERS.index(gender)] = 1.0
    offset += len(GENDERS)
    vector[offset + COMPANIONS.index(companion)] = 1.0
    offset += len(COMPANIONS)
    vector[offset + PARTY_BUCKETS.index(party_bucket)] = 1.0
    offset += len(PARTY_BUCKETS)
    for interest in interests:
        if interest in INTERESTS:
            vector[offset + INTERESTS.index(interest)] = 1.0
    return vector


def match_score(
    companion: str, interests: tuple[str, ...], companion_tags: list[str], theme_tags: list[str]
) -> float:
    """태그 유도 적합도 0~1. 학습 라벨의 근거이자 평가 기준이다."""
    score = 0.0
    if companion_tags:
        score += 0.5 if companion in companion_tags else 0.0
    if interests and theme_tags:
        hits = sum(1 for i in interests if i in theme_tags)
        score += 0.5 * hits / len(interests)
    return score


def build_pairs(
    features: dict[str, dict],
    id_index: dict[str, int],
    train_ids: list[str],
    rng: np.random.Generator,
    n_profiles: int,
    pairs_per_profile: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(프로필 벡터, positive 아이템 인덱스, negative 아이템 인덱스)."""
    tags = {
        pid: (features[pid].get("companion_tags") or [], features[pid].get("theme_tags") or [])
        for pid in train_ids
    }

    users: list[np.ndarray] = []
    positives: list[int] = []
    negatives: list[int] = []

    for _ in range(n_profiles):
        gender = rng.choice([*GENDERS, None])
        companion = str(rng.choice(COMPANIONS))
        bucket = str(rng.choice(PARTY_BUCKETS))
        k = int(rng.integers(1, 4))  # 온보딩 권장 최대 3개
        interests = tuple(rng.choice(INTERESTS, size=k, replace=False).tolist())

        scored = [(pid, match_score(companion, interests, *tags[pid])) for pid in train_ids]
        pos_pool = [pid for pid, s in scored if s >= 0.5]
        neg_pool = [pid for pid, s in scored if s == 0.0]
        if not pos_pool or not neg_pool:
            continue

        user_vec = encode_profile(gender, companion, bucket, interests)
        for _ in range(pairs_per_profile):
            users.append(user_vec)
            positives.append(id_index[str(rng.choice(pos_pool))])
            negatives.append(id_index[str(rng.choice(neg_pool))])

    return (
        np.stack(users).astype(np.float32),
        np.array(positives, dtype=np.int64),
        np.array(negatives, dtype=np.int64),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="투타워 모델 학습")
    parser.add_argument("--dim", type=int, default=32, help="공유 임베딩 차원")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--profiles", type=int, default=4000)
    parser.add_argument("--pairs-per-profile", type=int, default=8)
    parser.add_argument("--holdout", type=float, default=0.2, help="학습에서 제외할 장소 비율")
    parser.add_argument("--seed", type=int, default=20260731)
    args = parser.parse_args()

    import torch
    import torch.nn as nn

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    emb_path = NN_DIR / "item_text_emb.npz"
    if not emb_path.exists():
        raise SystemExit(f"임베딩이 없다: {emb_path}\n먼저 python tools/nn/embed.py 를 실행해라")
    data = np.load(emb_path, allow_pickle=True)
    place_ids = [str(x) for x in data["place_ids"]]
    item_emb = data["vectors"].astype(np.float32)
    features = json.loads((SEED_DIR / "place_features.json").read_text(encoding="utf-8"))
    id_index = {pid: i for i, pid in enumerate(place_ids)}

    # 홀드아웃: 장소 단위로 나눈다. 같은 장소가 학습·평가에 다 들어가면
    # "텍스트로 일반화했는지"를 볼 수 없다.
    shuffled = place_ids.copy()
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * (1 - args.holdout))
    train_ids, eval_ids = shuffled[:cut], shuffled[cut:]
    print(f"장소 {len(place_ids)}곳 → 학습 {len(train_ids)} / 홀드아웃 {len(eval_ids)}")

    users, pos, neg = build_pairs(
        features, id_index, train_ids, rng, args.profiles, args.pairs_per_profile
    )
    eval_users, eval_pos, eval_neg = build_pairs(
        features, id_index, eval_ids, np.random.default_rng(args.seed + 1),
        max(400, args.profiles // 8), 4,
    )
    print(f"학습쌍 {len(pos):,} / 홀드아웃쌍 {len(eval_pos):,}")

    class TwoTower(nn.Module):
        def __init__(self, text_dim: int, dim: int, dropout: float) -> None:
            super().__init__()
            # 아이템: 고정 임베딩에 대한 선형 투영 하나. 은닉층을 두지 않는 이유는
            # 데이터 규모 대비 파라미터를 억제하려는 것 — 사실상 거리 학습(metric learning)이다.
            self.item_drop = nn.Dropout(dropout)
            self.item = nn.Linear(text_dim, dim, bias=False)
            self.item_norm = nn.LayerNorm(dim)
            # 유저: 입력이 18차원 원핫이라 은닉층 하나를 둬 조합(동행×스타일)을 표현한다.
            self.user = nn.Sequential(
                nn.Linear(PROFILE_DIM, dim), nn.ReLU(), nn.Linear(dim, dim)
            )
            self.user_norm = nn.LayerNorm(dim)

        def item_vec(self, x: torch.Tensor) -> torch.Tensor:
            v = self.item_norm(self.item(self.item_drop(x)))
            return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        def user_vec(self, x: torch.Tensor) -> torch.Tensor:
            v = self.user_norm(self.user(x))
            return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    model = TwoTower(item_emb.shape[1], args.dim, args.dropout)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"학습 파라미터 {n_params:,}개 · 쌍당 {len(pos)/n_params:.2f}")

    items_t = torch.from_numpy(item_emb)
    users_t = torch.from_numpy(users)
    pos_t, neg_t = torch.from_numpy(pos), torch.from_numpy(neg)
    eu = torch.from_numpy(eval_users)
    ep, en = torch.from_numpy(eval_pos), torch.from_numpy(eval_neg)

    def pair_accuracy(u: torch.Tensor, p: torch.Tensor, n: torch.Tensor) -> float:
        model.eval()
        with torch.no_grad():
            iv = model.item_vec(items_t)
            uv = model.user_vec(u)
            sp = (uv * iv[p]).sum(-1)
            sn = (uv * iv[n]).sum(-1)
            return float((sp > sn).float().mean())

    print(f"\n학습 전 홀드아웃 쌍 정확도: {pair_accuracy(eu, ep, en):.3f} (무작위 = 0.500)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    batch = 1024
    best_acc, best_state, patience = 0.0, None, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(pos_t))
        total = 0.0
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            iv = model.item_vec(items_t)
            uv = model.user_vec(users_t[idx])
            sp = (uv * iv[pos_t[idx]]).sum(-1)
            sn = (uv * iv[neg_t[idx]]).sum(-1)
            # BPR: positive가 negative보다 높기만 하면 된다 (절대 점수는 자유)
            loss = -torch.nn.functional.logsigmoid((sp - sn) * 10.0).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach().item() * len(idx)

        acc = pair_accuracy(eu, ep, en)
        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:>3}  loss {total/len(order):.4f}  홀드아웃 정확도 {acc:.3f}")
        if acc > best_acc + 1e-4:
            best_acc, patience = acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 8:
                print(f"  early stop (epoch {epoch})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\n최종 홀드아웃 쌍 정확도: {best_acc:.3f}")

    # 동행별 AUC — 어떤 세그먼트에서 잘 되는지 본다
    print("\n=== 동행별 홀드아웃 정확도 ===")
    for companion in COMPANIONS:
        rng2 = np.random.default_rng(abs(hash(companion)) % 2**31)
        uu, pp, nn_ = [], [], []
        tags = {pid: (features[pid].get("companion_tags") or [],
                      features[pid].get("theme_tags") or []) for pid in eval_ids}
        for _ in range(300):
            k = int(rng2.integers(1, 4))
            interests = tuple(rng2.choice(INTERESTS, size=k, replace=False).tolist())
            scored = [(pid, match_score(companion, interests, *tags[pid])) for pid in eval_ids]
            pos_pool = [pid for pid, s in scored if s >= 0.5]
            neg_pool = [pid for pid, s in scored if s == 0.0]
            if not pos_pool or not neg_pool:
                continue
            vec = encode_profile(None, companion, "2", interests)
            for _ in range(4):
                uu.append(vec)
                pp.append(id_index[str(rng2.choice(pos_pool))])
                nn_.append(id_index[str(rng2.choice(neg_pool))])
        if not pp:
            print(f"  {companion:9s} 평가쌍 없음 (태그 부족)")
            continue
        acc = pair_accuracy(
            torch.from_numpy(np.stack(uu).astype(np.float32)),
            torch.from_numpy(np.array(pp)),
            torch.from_numpy(np.array(nn_)),
        )
        print(f"  {companion:9s} {acc:.3f}  ({len(pp)}쌍)")

    # numpy 추론용 가중치 저장 — 서버 런타임에 torch를 요구하지 않는다
    model.eval()
    with torch.no_grad():
        item_vectors = model.item_vec(items_t).numpy().astype(np.float32)
    state = {k: v.numpy() for k, v in model.state_dict().items()}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        place_ids=np.array(place_ids),
        item_vectors=item_vectors,
        user_w1=state["user.0.weight"], user_b1=state["user.0.bias"],
        user_w2=state["user.2.weight"], user_b2=state["user.2.bias"],
        user_ln_w=state["user_norm.weight"], user_ln_b=state["user_norm.bias"],
        dim=np.array(args.dim),
        holdout_pair_accuracy=np.array(best_acc),
        n_params=np.array(n_params),
        profile_schema=np.array(json.dumps({
            "genders": GENDERS, "companions": COMPANIONS,
            "party_buckets": PARTY_BUCKETS, "interests": INTERESTS,
        }, ensure_ascii=False)),
    )
    print(f"\n저장: {OUT_PATH}  (아이템 벡터 {item_vectors.shape}, 유저 타워 가중치)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
