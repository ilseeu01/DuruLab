"""주소 문자열 → 제주 권역 코드.

route_weights.yaml의 areas.adjacency 키와 1:1이어야 한다.
좌표가 아니라 주소로 판정하는 이유: 행정구역 경계가 곧 이동 동선의 경계이고,
좌표-폴리곤 매칭은 경계 데이터가 필요한데 그만한 정확도가 필요하지 않다.
"""

from __future__ import annotations

# 판정 순서가 중요하다 — 읍·면이 시보다 먼저 와야 한다.
# "제주특별자치도 제주시 애월읍 …"은 jeju_city가 아니라 aewol이다.
_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("udo", ("우도면",)),
    ("chuja", ("추자면",)),
    ("aewol", ("애월읍",)),
    ("hallim", ("한림읍",)),
    ("hangyeong", ("한경면",)),
    ("gujwa", ("구좌읍",)),
    ("jocheon", ("조천읍",)),
    ("daejeong", ("대정읍",)),
    ("namwon", ("남원읍",)),
    ("seongsan", ("성산읍",)),
    ("pyoseon", ("표선면",)),
    ("andeok", ("안덕면",)),
    ("seogwipo", ("서귀포시",)),
    ("jeju_city", ("제주시",)),
]

# 한라산 국립공원은 행정구역이 여러 시군에 걸쳐 있어 주소로 안 잡힌다.
_HALLASAN_HINTS = ("한라산", "1100로", "어리목", "성판악", "영실", "관음사", "돈내코", "윗세오름")

# 권역 → Google 검색에 쓸 한국어 지명 (카페·쇼핑 보강 검색용)
AREA_QUERY_NAME: dict[str, str] = {
    "jeju_city": "제주시",
    "aewol": "제주 애월",
    "hallim": "제주 한림",
    "hangyeong": "제주 한경면",
    "daejeong": "제주 대정읍",
    "andeok": "제주 안덕면",
    "seogwipo": "서귀포시",
    "namwon": "제주 남원읍",
    "pyoseon": "제주 표선",
    "seongsan": "제주 성산",
    "gujwa": "제주 구좌읍",
    "jocheon": "제주 조천",
}


def area_of(address: str | None, name: str | None = None) -> str | None:
    """주소(+이름)에서 권역 코드를 뽑는다. 판정 불가면 None(중립 처리)."""
    haystack = f"{address or ''} {name or ''}"
    if not haystack.strip():
        return None

    for hint in _HALLASAN_HINTS:
        if hint in haystack:
            return "hallasan"

    for code, tokens in _RULES:
        if any(token in haystack for token in tokens):
            return code
    return None


def is_jeju(address: str | None) -> bool:
    """제주 주소인지. Google 검색 결과가 다른 지역을 물어오는 사고를 막는다."""
    return bool(address) and ("제주" in address)
