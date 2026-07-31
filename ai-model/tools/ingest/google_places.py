"""Google Places API (New) 클라이언트.

약관 준수를 코드로 강제한다:
  · 필드마스크에서 rating / userRatingCount / reviews를 **아예 요청하지 않는다.**
    받지 않으면 실수로 저장할 일도 없다.
  · 응답은 캐시 디렉터리에 저장하되 TTL 25일 — 약관의 30일 캐시 한도보다 짧게 잡아
    refresh 배치가 만료 전에 갱신한다.
  · place_id만 영구 저장 대상이다. 나머지는 캐시이며 refresh로 갱신된다.

의존성 없음(stdlib urllib) — ingest 툴 때문에 서버 런타임 의존성을 늘리지 않는다.
"""

from __future__ import annotations

import hashlib
import json
import re
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

SEARCH_TEXT_URL = "https://places.googleapis.com/v1/places:searchText"

# 제주 전역을 덮는 위치 바이어스 (동서 약 73km)
JEJU_CENTER = (33.36, 126.53)
JEJU_RADIUS_M = 45_000.0

# 제주 좌표 경계. 주소 문자열로 "제주"를 찾는 방식은 못 쓴다 —
# Google은 성산일출봉 주소를 "서귀포시 성산 일출봉"으로 준다(도명 없음).
JEJU_BOUNDS = (33.10, 33.60, 126.10, 127.00)  # lat_min, lat_max, lng_min, lng_max

# 한국 도로명주소는 '…로/길 <건물번호>'로 끝난다. Google이 자연 명소에 주는
# "서귀포시 성산 일출봉" 같은 서술형 주소를 목적지 카드에 쓰면 기사가 못 찾는다.
_ROAD_ADDRESS = re.compile(r"(로|길)\s*\d")

# 평점·리뷰는 의도적으로 제외. 영업시간·전화는 Enterprise SKU로 과금된다.
FIELD_MASK = ",".join(
    (
        "nextPageToken",
        "places.id",
        "places.displayName",
        "places.formattedAddress",
        "places.shortFormattedAddress",
        "places.location",
        "places.primaryType",
        "places.types",
        "places.businessStatus",
        "places.regularOpeningHours",
        "places.nationalPhoneNumber",
    )
)

# Google의 요일 인덱스(0=일요일) → features.expand_days가 아는 토큰
_GOOGLE_DAY = {0: "sun", 1: "mon", 2: "tue", 3: "wed", 4: "thu", 5: "fri", 6: "sat"}
_DAY_ORDER = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _ssl_context() -> ssl.SSLContext:
    """macOS에 새로 깐 Python은 루트 인증서가 없어 CERTIFICATE_VERIFY_FAILED가 난다.

    certifi가 있으면 그 번들을 쓰고, 없으면 시스템 기본값으로 시도한다.
    검증을 끄는 선택지는 두지 않는다 — API 키가 실려 나가는 요청이다.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


@dataclass(slots=True)
class GooglePlace:
    place_id: str  # 영구 저장 가능
    name: str  # 이하 전부 25일 캐시 대상
    address: str | None
    lat: float | None
    lng: float | None
    primary_type: str | None
    types: list[str] = field(default_factory=list)
    business_status: str | None = None
    open_hours: list[dict[str, str]] = field(default_factory=list)
    phone: str | None = None

    @property
    def permanently_closed(self) -> bool:
        return self.business_status == "CLOSED_PERMANENTLY"

    @property
    def in_jeju(self) -> bool:
        if self.lat is None or self.lng is None:
            return False
        lat_min, lat_max, lng_min, lng_max = JEJU_BOUNDS
        return lat_min <= self.lat <= lat_max and lng_min <= self.lng <= lng_max

    @property
    def road_address(self) -> str | None:
        """도로명주소로 쓸 수 있는 형태일 때만 반환한다."""
        if self.address and _ROAD_ADDRESS.search(self.address):
            return self.address
        return None


class QuotaError(RuntimeError):
    """호출 한도·권한 문제. 재시도해도 소용없으므로 즉시 중단한다."""


class PlacesClient:
    def __init__(
        self,
        api_key: str,
        cache_dir: Path,
        *,
        ttl_days: int = 25,
        min_interval_s: float = 0.06,
    ) -> None:
        if not api_key:
            raise ValueError("Google API 키가 비어 있다")
        self._key = api_key
        self._cache = cache_dir
        self._cache.mkdir(parents=True, exist_ok=True)
        self._ttl = timedelta(days=ttl_days)
        self._min_interval = min_interval_s
        self._last_call = 0.0
        self._ssl = _ssl_context()
        self.api_calls = 0
        self.cache_hits = 0

    # -- 내부 ---------------------------------------------------------------

    def _cache_path(self, payload: dict[str, Any]) -> Path:
        key = hashlib.sha1(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        return self._cache / f"{key}.json"

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        path = self._cache_path(payload)
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            fetched = datetime.fromisoformat(cached["fetched_at"])
            if datetime.now(timezone.utc) - fetched < self._ttl:
                self.cache_hits += 1
                return cached["response"]

        gap = time.monotonic() - self._last_call
        if gap < self._min_interval:
            time.sleep(self._min_interval - gap)

        request = urllib.request.Request(
            SEARCH_TEXT_URL,
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "X-Goog-Api-Key": self._key,
                "X-Goog-FieldMask": FIELD_MASK,
            },
            method="POST",
        )

        last_error: Exception | None = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=30, context=self._ssl) as response:
                    body = json.loads(response.read().decode())
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:400]
                if exc.code in (400, 401, 403):
                    raise QuotaError(f"HTTP {exc.code}: {detail}") from exc
                last_error = RuntimeError(f"HTTP {exc.code}: {detail}")
                time.sleep(1.5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"Places 호출 실패: {last_error}")

        self._last_call = time.monotonic()
        self.api_calls += 1
        path.write_text(
            json.dumps(
                {"fetched_at": datetime.now(timezone.utc).isoformat(), "response": body},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return body

    # -- 공개 API -----------------------------------------------------------

    def search_text(self, query: str, *, max_results: int = 20) -> list[GooglePlace]:
        """텍스트 검색. max_results가 20을 넘으면 페이지네이션한다(페이지당 20)."""
        results: list[GooglePlace] = []
        page_token: str | None = None

        while len(results) < max_results:
            payload: dict[str, Any] = {
                "textQuery": query,
                "languageCode": "ko",
                "regionCode": "KR",
                "pageSize": min(20, max_results - len(results)),
                "locationBias": {
                    "circle": {
                        "center": {"latitude": JEJU_CENTER[0], "longitude": JEJU_CENTER[1]},
                        "radius": JEJU_RADIUS_M,
                    }
                },
            }
            if page_token:
                payload["pageToken"] = page_token

            body = self._post(payload)
            for raw in body.get("places", []):
                place = _to_place(raw)
                if place is not None:
                    results.append(place)

            page_token = body.get("nextPageToken")
            if not page_token:
                break

        return results

    def resolve(self, name: str, address_hint: str | None = None) -> GooglePlace | None:
        """알려진 장소 하나를 place_id로 해소한다.

        주소 힌트가 있으면 함께 넣어 동명이인을 줄인다. 제주 밖 결과는 버린다 —
        '민속자연사박물관' 같은 이름은 다른 지역에도 있다.
        """
        queries: list[str] = []
        if address_hint:
            queries.append(f"{name} {address_hint}")
        queries.append(f"{name} 제주")

        for query in queries:
            candidates = [p for p in self.search_text(query, max_results=5) if p.in_jeju]
            if not candidates:
                continue
            # 도로명주소가 있는 후보를 먼저 — 목적지 카드를 만들 수 있는 쪽이 낫다.
            candidates.sort(key=lambda p: (p.road_address is None, p.permanently_closed))
            return candidates[0]
        return None


def clean_korean_address(address: str | None) -> str | None:
    """Google formattedAddress를 목적지 카드에 쓸 수 있게 정리한다.

    실제로 관측된 이상 형태:
      "제주특별자치도 서귀포시 특별자치도, 1100로 2070-61"        ← 도명 중복
      "제주특별자치도 제주시 특별자치도, 구좌읍 해녀박물관길 26"
    기사에게 보여주는 화면이라 군더더기가 곧 오해로 이어진다.
    """
    if not address:
        return None
    text = address.replace("대한민국", " ")
    # '제주특별자치도' 뒤에 다시 나오는 '특별자치도[,]'를 제거
    text = re.sub(r"(?<=제주특별자치도)(.*?)특별자치도,?", r"\1", text)
    text = re.sub(r"\s*,\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text or None


def _to_place(raw: dict[str, Any]) -> GooglePlace | None:
    place_id = raw.get("id")
    if not place_id:
        return None
    location = raw.get("location") or {}
    address = clean_korean_address(
        raw.get("formattedAddress") or raw.get("shortFormattedAddress")
    )
    return GooglePlace(
        place_id=place_id,
        name=(raw.get("displayName") or {}).get("text") or "",
        address=address or None,
        lat=location.get("latitude"),
        lng=location.get("longitude"),
        primary_type=raw.get("primaryType"),
        types=list(raw.get("types") or []),
        business_status=raw.get("businessStatus"),
        open_hours=convert_opening_hours(raw.get("regularOpeningHours")),
        phone=raw.get("nationalPhoneNumber"),
    )


def convert_opening_hours(hours: dict[str, Any] | None) -> list[dict[str, str]]:
    """Google periods → API-두루.md §1.2 open_hours 형식.

    같은 영업 구간을 쓰는 요일을 콤마 토큰으로 묶는다("mon,tue,wed").
    features.expand_days가 콤마와 범위를 모두 파싱하므로 그대로 쓸 수 있다.
    """
    if not hours:
        return []

    per_day: dict[str, list[tuple[str, str]]] = {}
    for period in hours.get("periods", []):
        start, end = period.get("open"), period.get("close")
        if not start:
            continue
        day_token = _GOOGLE_DAY.get(start.get("day"))
        if day_token is None:
            continue
        open_hhmm = f"{start.get('hour', 0):02d}:{start.get('minute', 0):02d}"
        if end is None:  # 24시간 영업
            close_hhmm = "23:59"
        else:
            close_hhmm = f"{end.get('hour', 0):02d}:{end.get('minute', 0):02d}"
        per_day.setdefault(day_token, []).append((open_hhmm, close_hhmm))

    if not per_day:
        return []

    grouped: dict[tuple[tuple[str, str], ...], list[str]] = {}
    for day in _DAY_ORDER:
        intervals = tuple(sorted(per_day.get(day, ())))
        if not intervals:
            continue
        grouped.setdefault(intervals, []).append(day)

    out: list[dict[str, str]] = []
    for intervals, days in grouped.items():
        token = ",".join(days)
        for open_hhmm, close_hhmm in intervals:
            out.append({"days": token, "open": open_hhmm, "close": close_hhmm})
    return out


def load_env(path: Path) -> dict[str, str]:
    """의존성 없이 .env를 읽는다. 값에 =가 있어도 첫 =만 기준으로 자른다."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def google_key(env: dict[str, str]) -> str:
    """실제 .env가 GOOGLE_MAP_API_KEY(단수)를 쓰므로 별칭을 모두 받아준다."""
    for name in ("GOOGLE_MAP_API_KEY", "GOOGLE_MAPS_API_KEY", "GOOGLE_MAPS_SERVER_KEY"):
        if env.get(name):
            return env[name]
    raise QuotaError(
        "Google API 키를 찾지 못했다. .env에 GOOGLE_MAP_API_KEY를 넣어라"
    )


def sum_calls(clients: Iterable[PlacesClient]) -> int:
    return sum(c.api_calls for c in clients)
