# 추천 엔진 설계: 두루 (Duru)

**상태**: Draft v0.1
**작성일**: 2026-07-31
**연관 문서**: [PRD](./PRD-두루.md) · [TDD](./TDD-두루.md) · [API](./API-두루.md) · [BM](./BM-두루.md) · [BUILD-ORDER](./BUILD-ORDER-두루.md)

이 문서가 정의하는 것: **Claude가 일정을 짜기 전에, 어떤 장소 후보를 보여줄지 결정하는 스코어러**와
그 가중치를 어떤 데이터로 어떻게 학습하는지.

이 문서가 정의하지 않는 것: 일정의 최종 구성(그건 Claude 몫), UI, 온보딩 화면 문구.

---

## 0. 왜 별도 스코어러가 필요한가

Claude에게 POI 300곳을 다 넣고 "알아서 골라라"가 안 되는 이유 세 가지.

| 이유 | 설명 |
|------|------|
| 토큰 | POI 하나가 중문 소개까지 포함해 150~300토큰. 300곳이면 매 호출 5~9만 토큰. TDD §6의 비용 가드레일과 충돌 |
| 결정성 | LLM은 같은 입력에 다른 순서를 낼 수 있다. A/B 테스트와 회귀 방지가 성립하지 않는다 |
| 제품 제약 | "로컬 1일 1곳"(KR3), "도로명주소 없는 곳은 추천 금지"(KR2)는 확률이 아니라 규칙이어야 한다 |

그래서 **규칙·점수는 코드가, 선택·문장은 Claude가** 맡는다. TDD §5.2의 "규칙 엔진이 1차 필터,
Claude는 대안 생성만"과 같은 분업을 일정 생성에도 적용한 것이다.

### 구현 위치

```
server/app/services/recommend/
├── route_weights.yaml   ← 가중치 파일 (사람이 읽고 고치는 단일 진실)
├── profile.py           ← 온보딩 프로필 → 가중치 해석
├── features.py          ← 피처 18개 계산 + 영업시간 파서 + mock 이동시간
└── scorer.py            ← 하드 필터 → 점수 → 랭킹(로컬 쿼터 포함)
server/seed/place_features.json   ← 서버 내부 보강 데이터 (API로 안 나감)
server/tools/tune_weights.py      ← 평가(evaluate) / 학습(fit)
server/data/golden.example.jsonl  ← 골든셋 예제
server/data/raw/                  ← 내려받은 원본 데이터를 여기 둔다 (§2)
server/tests/test_route_scorer.py ← 29개 테스트
```

호출 지점은 Claude의 `search_places` 도구 내부다 (API §3).

```python
config = load_weights()
picked, rejected = rank_places(candidates, feature_map, ctx, profile, config)
# picked(상위 12곳)만 Claude 컨텍스트에 넣는다.
# picked[i].top_reasons() → reason_i18n 근거 ("비 예보 + 실내" 같은 문장의 재료)
# rejected → 로깅. missing_addr_road_ko가 쌓이면 주소 보강이 급하다는 신호
```

---

## 1. 피처와 가중치

`route_weights.yaml`에 전부 주석과 함께 들어 있다. 요약만 적는다.

**설계 규칙 4개** (파일 상단에도 있음):
1. 모든 피처는 `[0,1]`이고 "높을수록 좋다". 페널티는 `fit` 형태로 뒤집는다 → 모든 가중치가 양수.
2. 절대 제약(휴무·영업시간·폐업·이동 상한)은 가중치가 아니라 `hard_filters`. 가중치로 낮추면 "가끔 추천된다"는 뜻이다.
3. 프로필은 base_weights에 **곱셈**으로 적용. 축(companion/pace/age_band)별 계수를 모두 곱한다.
4. 학습은 base_weights 숫자만 바꾼다. 선형 모델을 유지하는 이유는 §4에.

**피처 17개**

| 구분 | 피처 |
|------|------|
| 동선 | `travel_time_fit` `detour_fit` `area_coherence` |
| 프로필 | `category_affinity` `companion_fit` `age_fit` `pace_fit` |
| 제품 목표 | `local_partner` `bubble_avoidance` `payment_compat` `taxi_card_ready` |
| 상황 | `weather_indoor_fit` `time_of_day_fit` `open_margin_fit` |
| 품질 | `popularity` `data_freshness` `diversity` |

성별에 대응하는 피처는 없다 — **장소에 '성별'이라는 속성이 없다.** 성별은 피처가 아니라
세그먼트 축으로 모델에 들어간다 (§5).

### 온보딩 UI ↔ 코드 값 매핑 (고정)

화면 선택지가 계약이다. 문구가 바뀌면 `profile.py`와 `route_weights.yaml`을 함께 고친다.

| 화면 문항 | 선택지 | 코드 값 | 쓰이는 곳 |
|---|---|---|---|
| 여행 스타일 (다중) | 쇼핑 · 미식 · 휴양 · 액티비티 · 자연 · 카페 | `shopping` `food` `healing` `activity` `nature` `cafe` | `category_affinity.interests` + `theme_tags` 매칭 |
| 성별 | 여성 · 남성 | `female` `male` | `profile_modifiers.gender`(중립 시작) + 세그먼트 키 |
| 동행자 | 혼자 · 커플 · 친구 · 가족 · 부모님 · 단체 | `solo` `couple` `friends` `family` `parents` `group` | `profile_modifiers.companion` + `companion_tags` + 이동 상한 |
| 연령대 | ⚠ 선택지 확인 필요 | `10s` `20s` `30s` `40s` `50plus` (잠정) | `profile_modifiers.age_band` + `age_tags` |
| — (문항 없음) | 여유 / 보통 / 빽빽 | `relaxed` `balanced` `packed` | `pace_fit`, 이동 상한. **현재 입력 없음** |

`test_ui_option_sets_match_config`가 이 매핑이 어긋나는 순간 실패한다.
`pace`는 UI 문항이 없어 축만 준비된 상태다 — 문항을 추가하거나 트립 일수÷항목 수로 추정하면 바로 켜진다.

**데이터가 없으면 중립값**(`neutral_values`)으로 대체하고 `ScoredPlace.missing`에 기록한다.
0.5가 기본이고 1.0을 쓰지 않는 이유: 데이터가 없는 게 이득이 되면 아무도 데이터를 채우지 않는다.

**가드레일** — 학습이 무엇을 해도 지켜야 하는 선. `_validate()`가 로드 시 검사하고 테스트가 못 박는다.

| 항목 | 값 | 근거 |
|------|-----|------|
| `no_paid_promotion` | true (불변) | BM 모델 D — 광고는 추천 신뢰를 판다 |
| `min_local_partner_in_topn` | 1 | PRD KR3 |
| `max_local_partner_share` | 0.4 | 로컬이 상위를 독점하면 그것도 신뢰 훼손 |
| `min_weight_per_feature` | 5개 피처에 하한 | 아래 실측 근거 |
| `frozen_weights` | 현재 없음 | 학습 금지 가중치가 필요해지면 여기에 |

피처별 하한을 넣은 건 이론이 아니라 실측이다. 골든셋 3슬롯(쌍 20개)으로 `fit`을 돌렸더니
`taxi_card_ready` 0.50 → **0.03**, `payment_compat` 0.45 → **0.00**으로 붕괴했다.
데이터가 적으면 학습은 제품 제약을 모른다 — 목적지 카드 품질(KR2)은 학습이 지울 수 있는 값이 아니다.

---

## 2. 데이터를 어디서 긁어오나

### 원칙

1. **공공데이터 우선.** 상업 사이트 스크래이핑은 마지막 수단이고, 대부분은 아예 하지 않는다.
2. **출처·라이선스를 기록한다.** 수집 파이프라인이 `place_sources.json`(place_id → source/license/url/수집일시)을 함께 쓴다. 스코어러는 이 파일을 읽지 않는다 — 법적 추적용이다.
3. **API가 있으면 API를 쓴다.** robots.txt·이용약관·쿼터를 확인하고, 응답은 캐시해서 재요청을 줄인다.

### 소스별 정리

| # | 소스 | 얻는 것 | 채우는 필드 | 주의 |
|---|------|---------|-------------|------|
| 1 | **Google Places API** (기본 POI 소스) | POI 검색·상세, 영업시간, 전화, 좌표, 평점·리뷰수, 사진 | `lat/lng` `phone` `open_hours` `category` | ⚠ **ToS 캐싱 제약** — `place_id`는 무기한 저장 가능하지만 **평점·리뷰수는 캐시/웨어하우징 불가**, 좌표는 최대 30일. 그래서 `popularity`를 Places 평점으로 채울 수 없다(→ 4·5번 사용) |
| 2 | **Google Routes / Distance Matrix** | 택시·도보·자동차 소요시간 | `travel_time` provider | 한국 대중교통 경로는 제한적 → **버스만 ODsay로 보완**. mock 계수 캘리브레이션의 정답 데이터(§3-D) |
| 3 | **도로명주소 개발자센터** (business.juso.go.kr) | 주소 검색·좌표 변환·정규화, **전체 주소 DB 파일 다운로드** | `addr_road_ko` (P0 필수) | **KR2 직결.** 도로명주소가 없으면 목적지 카드를 못 만들고 스코어러가 POI를 아예 제외한다. Google 주소 문자열은 표기가 흔들리므로 여기서 정규화한다 |
| 4 | **주요관광지점 입장객 통계** (know.tour.go.kr, 국가승인통계 113005) | 관광지점별 **월별 입장객 수**(내국인/외국인) | `annual_visitors` → `popularity` | ✅ 공공데이터라 저장·학습 제약 없음. 2004.07~ 축적. **`popularity`의 1차 소스** |
| 5 | **한국관광 데이터랩** (datalab.visitkorea.or.kr) | 지역별 방문자(이동통신 기반, 2020.01~), 카드 소비 | `popularity` 보정, 권역 인기도 | 회원가입 + 다운로드 전 설문 필요. 지점이 아니라 **지역 단위** |
| 6 | **제주데이터허브** (jejudatahub.net) | 제주 특화: 관광지 입장객 추이, 숙박·향토음식점 현황, 유동인구, 버스 | `annual_visitors` `area` `is_local_partner` 후보 | 제주 전용이라 밀도가 높다. `날짜별 지역 추천 데이터` 같은 가공 데이터셋도 있음 |
| 7 | **LOCALDATA** (localdata.go.kr) | 음식점·카페 **영업상태(영업/폐업)**, 개업일, 소재지 | `permanently_closed` `data_freshness` | 폐업 반영이 가장 확실. 업종별 전체 파일 + 월/일 변경분 제공. 월 1회 배치 대조로 폐업 POI 자동 제외 |
| 8 | **공공데이터포털 표준데이터** (data.go.kr) | 전국관광지정보 / 전국일반음식점 / 지역특화거리 표준데이터 | `category` `area` 초기 시드 | 그리드 다운로드는 5만 건 제한 → 전체는 API. 표준데이터라 스키마가 일정해 파싱이 쉽다 |
| 9 | **TourAPI 4.0 / Visit Jeju** | **다국어(중국어 간체) 소개문**, 휴무일, 실내외 | `name_i18n` `summary_i18n` `closed_dates` `indoor` | Google에 없는 유일한 것이 다국어 소개문이다 → 보완용으로만. 언어별 서비스 분리 + v3/v4 오퍼레이션명 상이 → **연동 전 확인 필요** |
| 10 | **기상청** 단기예보 + 기상자료개방포털(과거 관측) | 예보·특보 / 과거 강수 | `rain_prob` `weather_alert` | 과거 관측은 **오프라인 학습셋의 날씨 컨텍스트 재현**용(그날 실제로 비가 왔는지) |
| 11 | **ODsay LAB** | 제주 버스 경로·소요시간 | `travel_time` (bus) | Google이 못 채우는 구멍 |
| 12 | **OSM / Overpass** | 누락 POI, 건물·입구 좌표 | `lat/lng` | ODbL — 출처 표기 의무 |
| 13 | **소상공인 등록 폼** (PRD F7) | 로컬 가게 원천 | `is_local_partner` `payment` `theme_tags` | 유일하게 "긁지 않고 받는" 데이터. 신선도가 가장 높고 경쟁사가 복제할 수 없다 |

### 하지 않는 것

| 대상 | 이유 |
|------|------|
| 샤오홍슈(小红书) 크롤링 | 이용약관 위반, 리뷰 텍스트 저작권, 작성자 개인정보. **대안**: PRD §10대로 KOC 협업·수동 리서치로 시드 큐레이션(사람이 읽고 판단해 `theme_tags`를 붙이는 건 문제없다) |
| 네이버 플레이스·카카오맵·大众点评 리뷰 크롤링 | 같은 이유. 평점·리뷰수를 `popularity`로 쓰고 싶어도 합법적 경로가 없다 |
| **Google Places 평점·리뷰수를 DB에 저장** | ToS 위반. `place_id`만 무기한 저장하고, 평점은 필요할 때 실시간 조회해 Google 출처 표기와 함께 **표시만** 한다. 학습 피처로 웨어하우징하지 않는다 |
| 리뷰 원문 저장 | 저장하는 순간 저작권·개인정보 리스크. 필요하면 **집계값만** |

그래서 `popularity`는 **입장객 통계(4번) + 제주데이터허브(6번)** 로 채운다 — 공공데이터라
저장·학습 제약이 없다. 단점은 개별 음식점·카페 단위가 없다는 것이고, 그건 베타 이후
자체 로그(방문 확정 수)가 가장 정확한 인기도가 되므로 Stage 2에서 자체 데이터로 갈아탄다.

### 지금 다운로드할 것 (우선순위 순)

API 키가 필요한 것(Google·TourAPI·기상청)은 스크립트로 수집하고, 아래는 **사람이 브라우저에서
내려받아 `server/data/raw/`에 넣으면 되는 파일**이다. 넘길 때는 **원본 파일명·확장자를 바꾸지 말고**
어느 메뉴에서 언제 받았는지만 같이 적어 주면 된다.

| 순위 | 무엇 | 어디서 | 받는 메뉴 / 파일 | 왜 |
|---|---|---|---|---|
| **1** | 주요관광지점 입장객 통계 (제주, 최근 3년 월별) | [know.tour.go.kr 통계표](https://know.tour.go.kr/stat/visitStatDis/table.do) | 통계표 → 지역=제주 → 엑셀 내려받기. [지역별현황](https://know.tour.go.kr/stat/visitStatDis/area.do)도 함께 | `popularity`의 유일한 합법·안정 소스. 이게 없으면 인기도 피처가 통째로 중립값 |
| **2** | 제주 관광지 입장객 추이 · 숙박 · 향토음식점 현황 | [제주데이터허브](https://www.jejudatahub.net/) | 관광·여행 분류. [내국인관광지입장객수추이](https://www.jejudatahub.net/data/view/data/189), [관광 숙박업 정보](https://jejudatahub.net/data/view/data/837), [향토음식점 지정현황](https://www.jejudatahub.net/data/view/data/51) | 제주 전용 밀도. 향토음식점은 `is_local_partner` 후보 목록 그 자체 |
| **3** | 일반음식점 인허가 전체 (영업상태 포함) | [LOCALDATA 데이터다운로드](https://www.localdata.go.kr/devcenter/dataDown.do?menuNo=20001) | 업종 = 일반음식점 / 휴게음식점 전체 파일 | `permanently_closed`. 폐업한 가게를 추천하는 사고를 원천 차단 |
| **4** | 전국관광지정보 표준데이터 | [공공데이터포털](https://www.data.go.kr/data/15021141/standard.do) | CSV 내려받기 (그리드는 5만 건 제한) | 시드 POI 확장의 기본 골격. 스키마가 표준이라 파싱이 쉽다 |
| **5** | 지역별 방문자·소비 데이터 | [한국관광 데이터랩](https://datalab.visitkorea.or.kr/datalab/portal/loc/getAreaVisitDataForm.do) | 지역 = 제주. **회원가입 + 다운로드 전 설문 필요** | 권역(`area`) 단위 인기도 보정. 1번을 지역 레벨에서 검증 |
| 6 | 도로명주소 전체 DB | [도로명주소 개발자센터](https://business.juso.go.kr/) | 주소 DB 파일 또는 검색 API 키 | `addr_road_ko` 정규화 = KR2 품질. API 키만 있어도 됨 |
| 7 | 제주 과거 기상 관측 (최근 3년 일별) | [기상자료개방포털](https://data.kma.go.kr/) | 지상관측 ASOS 일자료 → 제주·서귀포·성산·고산 지점 | 학습셋의 날씨 컨텍스트 재현. "그날 비가 왔는데 야외를 추천했나"를 채점하려면 필수 |
| 8 | 전국일반음식점 표준데이터 | [공공데이터포털](https://www.data.go.kr/data/15096283/standard.do) | CSV | 3번과 교차 검증용 (선택) |

**1·2·3번만 있어도 `place_features.json`을 실제 데이터로 채우기 시작할 수 있습니다.**
파일을 주시면 제가 ①~⑤ 파이프라인 스크립트를 붙여 `places.json` + `place_features.json`을 만들겠습니다.

> 학습 방법론만 먼저 검증하고 싶다면 공개 벤치마크(Foursquare·Gowalla 체크인, Yelp Open Dataset)로
> 파이프라인을 돌려볼 수 있다. 다만 제주 POI가 아니므로 **가중치 값을 가져오면 안 되고**, 코드 경로와
> 지표 계산이 맞는지 확인하는 용도로만 쓴다. 필요하면 별도로 정리하겠다.

### 수집 파이프라인

```
① ingest      소스별 클라이언트 → 원본 JSON 그대로 저장 (재처리 가능하게)
② normalize   좌표계 통일, 도로명주소 정규화(5번), 카테고리 매핑 → places.json (API §1.2 스키마)
③ dedupe      좌표 80m 이내 + 상호 유사도 → 병합. 소스 우선순위: 소상공인 폼 > Visit Jeju > TourAPI > OSM
④ enrich      area/theme_tags/companion_tags/avg_stay_min/방문자수 → place_features.json
⑤ verify      LOCALDATA 폐업 대조, 도로명주소·전화 존재 검사, 영업시간 파싱 가능 검사
⑥ label       골든셋 / 선호 쌍 / 앱 로그 (§3)
⑦ tune        tools/tune_weights.py fit → 사람이 YAML에 반영
⑧ gate        tools/tune_weights.py evaluate → 골든셋 지표 하락 시 배포 차단
```

⑤가 통과하지 못한 POI는 시드에 넣지 않는다. "추천됐는데 목적지 카드가 안 열리는" 경험이
KR2를 직접 깎기 때문이다.

---

## 3. 학습 데이터: 무엇을 라벨로 쓰나

### A. 골든셋 (Stage 0, 지금 당장 만들 수 있는 것)

팀이 손으로 만드는 정답. **한 줄 = 일정의 한 슬롯**이고, "이 프로필·이 시각·이 위치라면 여기가 맞다"를 적는다.
목표 규모는 **20~30 슬롯**(3일 일정 7~10개분), 프로필 조합을 골고루 섞는다.

`server/data/golden.example.jsonl`에 3건이 들어 있다. 형식은 §3-E.

⚠️ **후보를 충분히 넣어야 한다.** 슬롯당 후보가 `top_n`(12)보다 적으면 Recall@N이 자동으로 1.0이 돼
지표가 무의미해진다. `evaluate`가 `trivial_slot_rate`로 경고한다. 슬롯당 후보 **36곳 이상**(top_n의 3배)을 권장.

### B. LLM-as-judge 부트스트랩 (Stage 1)

실사용 로그가 0인 상태에서 수천 건 라벨을 만드는 방법. Claude에게 **쌍 비교**를 시킨다.

```
[프로필] 커플, 여유, 관심사=자연·음식
[상황]   8월 3일 10:00, 제주시청 출발, 비 확률 10%
A: 용두암 (야외, 40분, 도보 접근 가능)
B: 시내면세점 (실내, 90분, 중국계 관광 코스)
→ 이 여행자에게 더 맞는 곳은? 이유 한 줄.
```

- **Batch API로 50% 절감**, 프로필·규칙 설명은 프롬프트 캐싱으로 재사용.
- **순환 논리 주의**: Claude가 만든 라벨로 Claude 파이프라인을 튜닝하는 구조다. 반드시 골든셋(A)과
  베타 실측(C)으로 교차 검증하고, Stage 1 결과만으로 배포하지 않는다.
- 쌍 선택은 무작위가 아니라 **점수 근접 쌍**(현재 스코어러 점수차 0.05 이내)을 우선한다. 이미 잘 가르는
  쌍을 또 물어봐도 배우는 게 없다.

### C. 앱 실측 암묵 피드백 (Stage 2 — 진짜 학습 신호)

| 신호 | 출처 | 의미 | 노이즈 |
|------|------|------|--------|
| `state=done` | `PATCH /items/{id}` | 실제 방문 = 강한 positive | 앱에서 체크를 안 하는 사용자 |
| `state=skipped` | 같음 | 거부 | 이유 불명 — 피로·날씨·동행자 사정이 섞인다 |
| 목적지 카드 열림 | `GET /items/{id}/taxi-card` | **가장 강한 positive** (이동을 실행함) | 프리페치와 구분해야 한다 → 프리페치는 서버 로그에서 배제 |
| 제안 수락/거절 | `POST /proposals/{id}/respond` | 재계획 대안의 품질 (KR4) | — |
| 챗에서 "다른 곳" 요청 | `POST /chat` | 후보 **집합 전체** 거부 → 랭킹 실패 라벨 | — |
| 확정 전 항목 삭제 | 앱 편집 이벤트 | 사전 거부 (방문 전 판단) | — |

**노출 편향 보정이 필수다.** 상위에 보여준 곳이 더 많이 선택되는 건 당연하다.
- Claude에 넘긴 후보 **순서와 점수를 함께 로깅**한다.
- 트래픽의 **5%는 상위 후보를 무작위 셔플**해 탐색 데이터를 만든다.
- 학습 시 IPS(inverse propensity scoring)로 노출 확률의 역수를 가중한다.

### D. 이동시간 캘리브레이션 (별도 트랙)

mock 계수(`ROAD_DETOUR_FACTOR=1.3`, `TAXI_KMH=40`)를 실측으로 교체한다.
제주 내 좌표쌍 200개를 뽑아 ODsay/TMAP/Distance Matrix로 실제 소요시간을 받고,
시간대별(출퇴근·성수기) 회귀로 계수를 다시 잡는다. `travel_time_fit`이 가장 큰 가중치라
여기가 틀리면 다른 학습이 다 헛수고다. **다른 학습보다 먼저 하는 게 맞다.**

### E. 파일 포맷

`golden.jsonl` / `pairs.jsonl` 공통 (한 줄):

```jsonc
{
  "profile": { "companion": "couple", "pace": "balanced", "interests": ["nature", "food"] },
  "context": {
    "on": "2026-08-03",           // YYYY-MM-DD
    "slot_start_min": 600,        // 자정 기준 분. 10:00 → 600
    "anchor_lat": 33.4996,        // 직전 항목 또는 숙소
    "anchor_lng": 126.5312,
    "day_area": "jeju_city",      // route_weights.yaml areas.adjacency의 키
    "rain_prob": 0.1,             // 선택
    "weather_alert": null,        // "heavy_rain" | "typhoon" | null
    "next_anchor": [33.49, 126.53],       // 선택. 그날 돌아갈 지점
    "planned_place_ids": [],              // 선택
    "local_partner_count_today": 0        // 선택
  },
  "candidates": [
    { "place": { /* API §1.2 Place */ }, "feature": { /* place_features.json 항목 */ } }
  ],
  "gold_place_ids": ["plc_yongduam", "plc_local_noodle"]
}
```

`//` 로 시작하는 줄은 주석으로 건너뛴다.

---

## 4. 학습 4단계

| Stage | 방법 | 진입 조건 | 산출물 | 검증 지표 |
|-------|------|-----------|--------|-----------|
| **0. 수동 프라이어** | 도메인 지식으로 가중치 설정 | 지금 (완료) | `route_weights.yaml` v0.1.0 | 골든셋 MRR, `gold_dropped_by_filter=0` |
| **1. LLM-as-judge** | Bradley–Terry 로지스틱 회귀 | POI 150곳+, 골든셋 20슬롯+, 쌍 2,000+ | v0.2.x | 골든셋 Recall@12·MRR **상승**, 가드레일 무위반 |
| **2. 실측 암묵 피드백** | 같은 BT + IPS 보정, 세그먼트별 | 베타 세션 1,000+, 슬롯 라벨 5,000+ | v0.3.x | 온라인 KR1·KR3·KR4, skip률 |
| **3. 온라인 적응** | contextual bandit(Thompson) | 일 활성 세션 200+ | 세그먼트별 가중치 | 가드레일 하한 유지 하 KR 개선 |

### 왜 선형 Bradley–Terry인가

$$P(A \succ B) = \sigma\big(w \cdot (f_A - f_B)\big)$$

- 학습 결과가 **그대로 YAML 숫자**다. 사람이 읽고, 이유를 달고, 되돌릴 수 있다.
- 피처 기여도를 그대로 `reason_i18n` 근거로 쓸 수 있다 ("비 예보 + 실내여서 여기로 바꿨어요").
- 가드레일을 **매 스텝 투영(projection)** 으로 강제할 수 있다 — 음수 금지, 상한, 피처별 하한, frozen 고정.
- 데이터가 적을 때 과적합이 덜하다. 지금 규모(POI 30곳, 로그 0)에서 트리 모델은 의미가 없다.

### LightGBM(LambdaMART)으로 갈아타는 조건

둘 다 만족할 때만:
1. 슬롯 라벨 **50,000건 이상**
2. 오프라인 평가에서 선형 모델 대비 NDCG@12가 **3%p 이상** 높다는 증거

그 시점에 `route_weights.yaml`의 역할이 바뀐다: 점수 계산은 모델이, 파일은 **하드 필터 + 가드레일 +
사후 제약**(로컬 쿼터, 상한)만 담당한다. 가드레일은 모델로 넘기지 않는다 — 제품 규칙은 학습 대상이 아니다.

### 세그먼트별 가중치

`companion × pace` = 15조합. 조합마다 따로 학습하면 데이터가 쪼개져 과적합한다.
**계층적 축소(shrinkage)**를 쓴다: 조합별 가중치 = 전체 가중치 + λ·(조합 잔차),
λ는 해당 조합의 라벨 수에 비례. 라벨이 적은 조합은 자동으로 전체 가중치에 수렴한다.

### 실행

```bash
cd server
python tools/tune_weights.py evaluate --golden data/golden.jsonl
python tools/tune_weights.py fit --pairs data/pairs.jsonl --golden data/golden.jsonl --out /tmp/w.json
```

`fit`은 **YAML을 직접 고치지 않는다.** 제안값을 출력하고, 사람이 주석을 보며 옮긴 뒤
`weights_version`과 `changelog`를 올린다. 주석이 곧 설계 근거라서 자동 덮어쓰기를 막았다.
골든셋 Recall이 떨어지면 스크립트가 경고하고, CI는 그때 배포를 막는다.

---

## 5. 개인정보와 편향

### 성별은 모델 입력이다 — 단, 손으로 채우지 않는다

온보딩이 성별을 받으므로 모델 입력으로 쓴다. 들어가는 방식이 중요하다.

**하지 않는 방식**: `profile_modifiers.gender.female = {cafe 가중치 ×1.3}` 처럼 계수를 사람이 써넣기.
그건 데이터가 아니라 고정관념이고, 한번 넣으면 학습이 그 값을 출발점으로 삼아 스스로 강화한다
("여성에게 카페를 더 보여줌 → 여성이 카페를 더 많이 고름 → 계수가 더 커짐").

**하는 방식**: 성별을 **세그먼트 축**으로 넣고 계수는 중립(빈 표)에서 출발해 데이터가 채운다.

| 경로 | 어떻게 |
|---|---|
| Stage 1 | LLM-as-judge 프롬프트에 성별을 포함해 쌍 비교 → Bradley–Terry 회귀로 계수 추정 |
| Stage 2 | 실제 로그의 세그먼트별 학습. `profile.segment_key()`가 성별을 포함하므로 자동으로 분리된다 |

그때까지 성별은 점수를 바꾸지 않는다. `test_gender_is_an_axis_but_starts_neutral`이 이 상태를
검증하고, 학습이 계수를 채우면 **이 테스트가 실패한다** — 그게 정상이고, 그때 근거(데이터 규모·기간)를
YAML 주석에 남기고 테스트를 갱신한다. 즉 "언제, 무슨 데이터로 성별을 쓰기 시작했는지"가 기록으로 남는다.

`age_band`도 같은 방식이지만 계수를 이미 넣어 뒀다 — 연령대는 이동 부담·영업시간 여유처럼
**취향이 아닌 물리적 제약**과 연결되므로 초기값을 손으로 넣어도 고정관념 문제가 작다.

권장 처리:
- 성별·연령대는 **앱 로컬 보관**, 서버에는 추천 요청 시점에만 전송하고 상시 저장하지 않는다 (TDD §7의 위치 처리와 동일 원칙).
- 프로필을 서버에 저장해야 한다면 트립 단위로만 두고 트립 종료 후 파기.
- 온보딩에 "건너뛰기"를 반드시 둔다. 미입력이면 해당 축의 수정자를 그냥 건너뛴다(코드가 이미 그렇게 동작한다).

---

## 6. API 계약 변경 제안 (승인 필요)

온보딩 프로필을 서버가 받으려면 계약이 바뀌어야 한다. CLAUDE.md 규칙대로 **문서 수정을 먼저 제안**한다.
승인 전까지 `TravelerProfile`은 서버 내부 모델로만 존재하고 엔드포인트는 건드리지 않았다.

**API-두루.md §2 Trips 수정안**

```diff
- | `POST` | `/trips` | 트립 생성. body: `{start_date, end_date, party_size, locale}` → `{trip_id}` |
+ | `POST` | `/trips` | 트립 생성. body: `{start_date, end_date, party_size, locale, profile?}` → `{trip_id}` |
```

**API-두루.md §1에 추가할 스키마 (§1.4 TravelerProfile)**

```json
{
  "companion": "couple",
  "interests": ["nature", "food"],
  "gender": "female",
  "age_band": "30s"
}
```

| 필드 | 값 | 필수 |
|------|-----|------|
| `companion` | `solo \| couple \| friends \| family \| parents \| group` | 아니오 (기본 `solo`) |
| `interests` | `shopping \| food \| healing \| activity \| nature \| cafe` 배열 | 아니오 (빈 배열 = 중립) |
| `gender` | `female \| male` | 아니오 (§5대로 중립에서 출발) |
| `age_band` | `10s \| 20s \| 30s \| 40s \| 50plus` — ⚠ 실제 선택지 확인 필요 | 아니오 |
| `pace` | `relaxed \| balanced \| packed` — 현재 UI 문항 없음 | 아니오 |

값 집합은 §1의 온보딩 매핑 표와 같고, `test_ui_option_sets_match_config`가 어긋남을 잡는다.

**UI/UX와 확정할 것** (김회창·이혜진):
- `interests` 다중 선택 **개수 제한**. 6개를 다 고르면 모든 카테고리가 1.0으로 포화돼 신호가 사라진다 → 최대 3개 권장.
- 연령대 선택지 확정 (코드는 `10s/20s/30s/40s/50plus` 잠정값).
- 여행 속도(여유/보통/빽빽) 문항 추가 여부. 없으면 `pace` 가중치와 이동 상한 조절이 계속 잠긴다.
- 성별·연령의 "건너뛰기" 제공 여부 (미입력이면 코드가 해당 축을 건너뛴다).

---

## 7. 마일스톤 매핑

BUILD-ORDER §2에 이 기능은 없다. 데모 범위 밖이라는 뜻이므로 순서를 명시한다.

| 시점 | 범위 |
|------|------|
| **M2 (데모)** | `search_places`가 `rank_places`로 상위 12곳만 넘기게 연결. 시드 30곳이면 랭킹 효과는 작지만 **로컬 1일 1곳 쿼터**가 M2 완료 조건("로컬 가게가 일자마다 1곳 이상")을 코드로 보장한다 |
| **M2 이후** | 온보딩 프로필 (§6 계약 승인 후) |
| **베타 (M7 신설 제안)** | 데이터 수집 파이프라인 ①~⑤, POI 300곳, 골든셋 30슬롯, Stage 1 학습 |
| **정식판** | 로깅·IPS·Stage 2, 세그먼트별 가중치 |

데모 전날 규칙(BUILD-ORDER §4)대로, M4·M5 리허설 기간에는 가중치를 건드리지 않는다.

---

## 8. Claude 모델 선택

TDD §6 표를 유지한다 (일정·재계획 `claude-sonnet-5`, 통역 `claude-haiku-4-5`).
추천 파이프라인에서 모델을 쓰는 곳은 두 군데다.

| 용도 | 모델 | 근거 |
|------|------|------|
| 일정 생성 시 후보 선택·문장 | `claude-sonnet-5` | 스코어러가 후보를 12개로 줄여주므로 컨텍스트가 작다. 요청당 비용이 중요 |
| Stage 1 라벨 생성 (LLM-as-judge) | `claude-opus-5` + Batch API | 오프라인 배치라 지연 무관, 라벨 품질이 학습 전체를 좌우. Batch 50% 할인 |

**`claude-fable-5`는 런타임에 쓰지 않는다.** 이유 세 가지:
1. 입력·출력 단가가 Opus 5의 정확히 2배 ($10/$50 vs $5/$25 per MTok). 일정 생성은 사용자당 여러 번 호출된다.
2. thinking을 끌 수 없고 단일 요청이 수 분까지 걸릴 수 있다 → M2 완료 조건("30초 내 3일 일정")과 충돌.
3. **30일 데이터 보존이 필수**라 ZDR(zero data retention)로 못 쓴다. TDD §7의 "대화 로그는 동의 시에만 보관" 정책과 정면 충돌한다.

**TDD 문서 불일치 하나**: TDD §3 AI 행은 "복잡한 재계획은 claude-opus-5"인데 §6 표와 CLAUDE.md는
"재계획 sonnet"이다. 어느 쪽으로든 통일이 필요하다 (재계획은 규칙 엔진이 1차 필터링하므로 sonnet 권장).

---

## 9. 미해결 질문

| 질문 | 오너 | 기한 |
|------|------|------|
| TourAPI 4.0 중문 서비스의 정확한 엔드포인트·오퍼레이션명 | 주겸비 | 베타 전 |
| 온보딩 문항 확정 (companion/pace 분리 여부, 성별 포함 여부) | 김회창·이혜진 | M2 이후 |
| §6 API 계약 변경 승인 | 팀 공동 | M2 이후 |
| 골든셋 30슬롯 작성 담당 분배 | 김바우 | 베타 전 |
| `popularity`를 리뷰 데이터 없이 어디까지 채울 수 있는가 | 주겸비 | 베타 전 |
| 이동시간 실측 캘리브레이션(ODsay vs TMAP 중 무엇) | 이혜진 | 베타 전 |
