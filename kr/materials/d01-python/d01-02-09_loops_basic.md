---
layout: page
lang: kr
permalink: /kr/materials/d01-02-09_loops_basic
title: "반복문"
description: >-
    정해진 컬렉션이나 조건이 충족되는 동안 동일한 처리 블록을 되풀이해, 대량 데이터 순회와 상태 수렴을 자동화하는 제어문인 반복문에 대하여 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **반복문(Loop)이란?**
    - 이터러블(iterable)의 요소를 순차 소비하거나(`for`), 불리언 조건이 참인 동안(`while`) 지정된 블록을 반복 실행하는 제어 구조임
    - 수동 복사·붙여넣기 대신 **루프 변수·종료 조건·누적 상태**를 명시해 처리량을 입력 크기($n$)에 맞게 확장함<br><br>

    > - **이터러블(Iterable):** for 루프나 언패킹처럼 순회(iteration)할 수 있는 객체
    >   - 내부적으로 __iter__()(또는 시퀀스 프로토콜 __getitem__())을 제공해 반복자(iterator)를 돌려줄 수 있는 컨테이너·스트림
    >   - 예: list, tuple, dict(기본은 키), set, str, range, 파일 객체, 제너레이터
    > - **이터러블 요소(Element / Item):** 그 안에 들어 있어 한 번에 하나씩 꺼내지는 개별 값(참조)
    >   - 순회 과정에서 각 단계의 루프 변수에 바인딩되는 항목
    >   - 예: 
    >       - ["B01", "B02"]의 요소는 "B01", "B02"
    >       - {"B01": 41.5}를 그냥 순회할 때 꺼내지는 요소는 키 "B01"임
    >       - 값·쌍이 필요하면 .values(), .items()를 순회함
    > - **실무 체크포인트:**
    >   - **일회성 여부:** 리스트·튜플·딕셔너리·집합은 여러 번 다시 순회할 수 있지만, 제너레이터·이터레이터·파일 객체는 **1회 소비 후 소진**됨
    >   - **문자열 함정:** `str`도 이터러블이라 `"B01"`을 넘기면 배치 코드 1개가 아니라 `'B'`, `'0'`, `'1'` 세 문자로 분해됨
    {: .yellow-quote}

<br>

- **특징**
    - **이터러블 기반 `for` 루프:**
        - 리스트·튜플·딕셔너리·집합·문자열·`range()` 등 이터레이터 프로토콜을 따르는 대상을 일관된 방식으로 순회함

    - **조건 기반 `while` 루프:**
        - 사전 확정된 횟수가 아니라 재시도 한도, 센서 안정화, 큐 소진 같은 **상태 조건**이 거짓이 될 때까지 반복함

    - **흐름 제어 키워드:**
        - `break`(루프 즉시 탈출), `continue`(현재 반복만 건너뛰고 다음 회차로 이동), 루프 `else`(중단 없이 정상 종료 시 1회 실행)를 지원함

    - **지연 평가(Lazy Evaluation) 친화:**
        - `range()`, `enumerate()`, `zip()`은 전체 리스트를 미리 만들지 않고 필요할 때만 값을 생성해 메모리를 절약함

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-09_loops-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>


## 2. 주요 활용 분야

- **배치 로그·센서 시계열 집계:**
    - 다중 시험 회차의 온도·전압·전류 레코드를 순회하며 평균, 이상치, 누적 합계 산출

- **데이터 정제 및 스키마 변환:**
    - 원시 측정값 필터링, 단위 변환, 리포트 포맷 조립

- **폴링·재시도·수렴 제어:**
    - 계측기 응답 대기, 통신 재시도, 임계치 도달 시까지의 루프 제어

- **교차 검증 및 매칭:**
    - 두 시퀀스의 동시 인덱싱(`zip`)과 위치 추적(`enumerate`)

<br>

## 3. R&D 시나리오 데이터셋 구성

- 무선 핸디 진공청소기 **V-Mini 2026**의 배치별 온도·전압 로그와 재시도 큐를 반복문 실습 기준으로 구성함

```python
batch_logs = [
    {"batch": "B01", "voltage_v": 25.2, "temp_c": 41.5},
    {"batch": "B02", "voltage_v": 21.8, "temp_c": 73.4},
    {"batch": "B03", "voltage_v": 17.5, "temp_c": 82.3},
    {"batch": "B04", "voltage_v": 24.6, "temp_c": 54.2},
]

retry_queue = [False, False, True]   # 센서 안정화 여부 시뮬레이션
temp_limit_c = 80.0
```

<br>

## 4. 반복문 사용법과 주요 기능 예제

### 4.1 기본 for 순회와 range()

- 시퀀스 요소를 직접 순회하거나 정수 인덱스 구간(`start`, `stop`, `step`)을 생성해 정해진 횟수만큼 반복하는 구조
- 파이썬의 `for`는 C 스타일 `i++`가 아니라 **참조 바인딩 순회**
    - 인덱스 번호가 꼭 필요하지 않다면 `range(len(seq))` 대신 요소 직접 순회가 가독성과 안전성 면에서 유리함

- **실습 코드**

    ```python
    for rec in batch_logs:
        print(f"{rec['batch']}: {rec['temp_c']}C")

    for step in range(0, 10, 2):
        print("샘플링 오프셋(s):", step)
    ```

### 4.2 enumerate()와 zip()을 활용한 병렬·인덱스 순회

- `enumerate()`는 `(순번, 요소)` 쌍을 제공, `zip()`은 여러 이터러블의 같은 위치 요소를 묶어 동시에 순회하는 헬퍼임
- 수동 카운터 변수(`idx += 1`) 누락을 막고, 길이가 다른 시퀀스를 `zip()`으로 묶을 때는 **가장 짧은 쪽 기준**으로 종료됨
    - 엄격한 길이 일치는 `strict=True` 검토

- **실습 코드**

```python
codes = [r["batch"] for r in batch_logs]
temps = [r["temp_c"] for r in batch_logs]

for idx, (code, temp) in enumerate(zip(codes, temps), start=1):
    print(f"[{idx}] {code} -> {temp}C")
```

### 4.3 while 루프와 탈출·건너뛰기

- **while 루프:**
    - 조건식이 참인 동안 반복하는 구문
    - 루프 조기 종료(`break`)·현재 회차 스킵(`continue`)을 제어함
    - 매 반복마다 루프 조건에 영향을 주는 상태가 갱신되어야 함
    - 상한 가드(`max_retries`) 없이 `while True:`를 두면 무한 루프의 위험이 큼
    - while에는 상한 카운터·타임아웃을 두고, for 순회 중 원본 리스트 변형은 피하는 것이 반복 구문의 종료를 보장할 수 있음

- **실습 코드**

    ```python
    attempt = 0
    max_retries = 5

    while attempt < max_retries:
        stabilized = retry_queue[attempt] if attempt < len(retry_queue) else True
        attempt += 1

        if not stabilized:
            print(f"시도 {attempt}: 센서 미안정 -> 재대기")
            continue

        print(f"시도 {attempt}: 센서 안정화 완료")
        break
    ```

### 4.4 루프 else 절(검색·검증 완료 판정)

- `break`로 중단되지 않고 루프가 끝까지 소진되었을 때만 실행되는 보조 블록
- "이상 항목을 찾지 못했음" 같은 사후 플래그 변수를 줄일 수 있음
- 초심자 가독성을 위해 헬퍼 함수 + `return`으로 분리하는 편이 명확할 때도 많음

- **실습 코드**

    ```python
    for rec in batch_logs:
        if rec["temp_c"] > temp_limit_c:
            print(f"임계치 초과 감지: {rec['batch']} ({rec['temp_c']}C)")
            break
    else:
        print("전 배치 온도 기준 통과")
    ```

### 4.5 리스트 컴프리헨션과 제너레이터 식

- **리스트 컴프리헨션:**
    - 기존 이터러블을 변환·필터링해 새 리스트를 간결히 만든 표현식
    - 또는 한 번에 하나씩 꺼내는 스트림(제너레이터 식)을 구성하는 표현식

- **제너레이터 식:**
    - 리스트를 한꺼번에 메모리에 만들지 않고, 순회할 때마다 조건과 변환 규칙에 따라 요소를 하나씩 지연 생성(lazy evaluation)하는 간결한 이터레이터 표현식
    - 단순 필터·투영은 `for` + `append()`보다 간결하지만, 대량 데이터 집계(`sum()`, `any()`, `all()`)에는 괄호형 제너레이터 식을 써서 중간 리스트 메모리를 아낄 수 있음

- **실습 코드**

    ```python
    high_temp_batches = [r["batch"] for r in batch_logs if r["temp_c"] >= 70.0]
    avg_temp_c = sum(r["temp_c"] for r in batch_logs) / len(batch_logs)

    print("주의/초과 배치:", high_temp_batches)
    print(f"평균 온도: {avg_temp_c:.2f}C")
    ```

### 4.6 순회 중 원본 변경 회피 및 중첩 루프 비용

- 반복 대상 컨테이너를 직접 수정하지 않고 안전한 복사·새 구조로 처리함
- 중첩 루프의 $O(n \cdot m)$ 비용을 인지할 수 있음
- 리스트 순회 중 `append()`·`remove()`를 섞으면 의도치 않은 무한 루프나 요소 누락이 발생함
- 필터링은 새 리스트로 구성하고 교차 대조는 `set`/`dict` 조회로 비용을 낮춤

- **실습 코드**

    ```python
    alert_set = {"B02", "B03"}
    matched = [rec["batch"] for rec in batch_logs if rec["batch"] in alert_set]
    print("경고 대조 결과:", matched)
    ```

> - **관용구 선택:**
>   - 인덱스 병행은 `enumerate`/`zip`
>   - 대량 집계는 제너레이터 식
>   - 집합 대조는 `set` 조회로 $O(n^2)$ 회피 가능
{: .yellow-quote}

<br>

## 5. 챕터별 통합 실습

- **목적:**
    - 시험 회차·수질·리뷰 점수를 병렬 순회하면서 저평점·과열 조기 중단(`break`), 정상 종료(`else`), 재시험 루프(`while`)의 동작을 확인

- **실습 코드:**

    ```python
    runs = [
        ("R01", 92.8, 4.1, 5),
        ("R02", 93.2, 4.0, 4),
        ("R03", 97.1, 3.2, 2),
        ("R04", 92.9, 4.2, 5),
    ]

    for run_id, temp_c, flow_s, score in runs:
        if score <= 2 or temp_c > 96.5:
            print(f"{run_id}: 이상 감지({temp_c}°C, 평점 {score}) -> 배치 검증 중단")
            break
        if flow_s < 3.5:
            continue
        print(f"{run_id}: 정상({temp_c}°C, {flow_s}mL/s, 평점 {score})")
    else:
        print("중단 없이 통과")

    retest = 0
    while retest < 2:
        retest += 1
        print(f"펌프 압력 재점검 {retest}회차")
    ```

- **확인 결과:**
    - `R03`에서 조기 중단되어 `R04`가 미처리로 남는지 확인
    - `else`가 건너뛰어지는지 확인
    - 이어지는 `while` 재점검이 2회 수행되는지 확인