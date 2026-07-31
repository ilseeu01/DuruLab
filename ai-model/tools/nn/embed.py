#!/usr/bin/env python
"""장소 텍스트 → 다국어 문장 임베딩.

아이템 타워의 입력을 만든다. 임베딩 모델은 **고정**해서 쓴다(파인튜닝하지 않음) —
장소 1,956곳으로 트랜스포머를 미세조정하면 과적합한다. 대신 학습은 투영층만 한다.

다국어 모델을 쓰는 이유: 같은 임베딩 공간에 ko/zh/en/ja가 들어가므로,
중국어 사용자가 중국어로 입력해도 한국어 장소 설명과 매칭된다.

산출: server/data/nn/item_text_emb.npz  (place_ids, vectors[N,384])

실행:
  cd server
  python tools/nn/embed.py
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
OUT_DIR = SERVER_DIR / "data" / "nn"

# 다국어 문장 임베딩. 384차원, CPU로도 충분히 빠르다.
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main() -> int:
    parser = argparse.ArgumentParser(description="장소 텍스트 임베딩 계산")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    features = json.loads((SEED_DIR / "place_features.json").read_text(encoding="utf-8"))
    places = {p["id"]: p for p in json.loads((SEED_DIR / "places.json").read_text(encoding="utf-8"))}

    ids: list[str] = []
    texts: list[str] = []
    for place_id, feature in features.items():
        place = places.get(place_id)
        if place is None:
            continue
        text = (feature.get("search_text") or "").strip()
        if not text:
            text = place.get("name_ko", "")
        # 카테고리를 붙여 준다 — 이름만 있는 장소('도립미술관')의 신호를 보강한다.
        ids.append(place_id)
        texts.append(f"[{place.get('category', 'etc')}] {text}")

    print(f"장소 {len(ids)}곳 임베딩 · 모델 {args.model}")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model)
    vectors = model.encode(
        texts,
        batch_size=args.batch,
        show_progress_bar=True,
        normalize_embeddings=True,  # 코사인 유사도를 내적으로 계산할 수 있게
        convert_to_numpy=True,
    ).astype(np.float32)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "item_text_emb.npz"
    np.savez_compressed(out, place_ids=np.array(ids), vectors=vectors, model=args.model)
    print(f"\n저장: {out}  shape={vectors.shape}")

    # 정성 확인 — 임베딩이 의미를 잡았는지 최근접 이웃으로 본다
    name_of = {pid: places[pid]["name_ko"] for pid in ids}
    index = {pid: i for i, pid in enumerate(ids)}
    probes = [pid for pid in ids if name_of[pid] in ("국립제주박물관", "갯것이식당", "커피파인더")]
    for pid in probes[:3]:
        sims = vectors @ vectors[index[pid]]
        top = np.argsort(-sims)[1:5]
        print(f"\n  '{name_of[pid]}' 최근접:")
        for j in top:
            print(f"    {sims[j]:.3f}  {name_of[ids[j]]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
