---
layout: page
lang: kr
permalink: /kr/materials/d01-02-10_comprehensions
title: "리스트 컴프리헨션"
description: >-
    기존 이터러블의 요소를 변환·필터링해 새 리스트를 간결하고 선언적으로 생성하는 파이썬 전용 축약 구문인 리스트 컴프리헨션을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **리스트 컴프리헨션(List Comprehension)이란?**
    - 기존 이터러블의 요소를 변환·필터링해 새 리스트를 간결하고 선언적으로 생성하는 파이썬 전용 축약 구문
    - `[표현식 for 항목 in 이터러블 if 조건]` 형태로 **새 리스트 객체를 한 번에 구성**함
    - 빈 리스트 생성 🡪 `for` 순회 🡪 `if` 판정 🡪 `append()` 호출이라는 보일러플레이트를 응축하되,
    - 실행 의미는 기본적으로 순차 누적과 동일함

- **특징**
    - **선언적 가독성:**
        - "무엇을 변환해 어떤 조건으로 남길지"가 한 줄에 드러나 단순 매핑·필터링 코드가 짧아짐

    - **전용 스코프(Python 3+):**
        - 컴프리헨션 내부의 루프 변수는 바깥 스코프를 오염시키지 않음

    - **직접 `append()` 대비 유리한 내부 최적화:**
        - C 레벨의 리스트 빌딩 경로를 타므로 동등한 `for`+`append()` 루프보다 빠른 편임

    - **중첩·조건 위치 규칙:**
        - 필터 `if`는 뒤쪽에, 값 선택형 조건부 표현식(`A if cond else B`)은 앞쪽 `표현식` 자리에 위치함

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-10_comprehensions-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>


## 2. 주요 활용 분야

- **센서 로그 단위 변환·정규화:**
    - 원시 전압·온도 배열을 SI 단위나 보정값 배열로 일괄 변환

- **이상치·결측 필터링:**
    - 임계치 초과/미달 또는 `None` 항목을 제외한 검증 대상 리스트 추출

- **평탄화(Flattening) 및 전처리:**
    - 중첩 배치·채널 목록을 단일 분석 입력 시퀀스로 전개

- **리포트·파생 필드 조립:**
    - 기존 레코드에서 요약 문자열이나 판정 라벨 목록 생성

<br>

## 3. R&D 시나리오 데이터셋 구성

- 무선 핸디 진공청소기 **V-Mini 2026**의 배치별 시험 로그와 2차원 셀 온도 매트릭스를 컴프리헨션 실습 기준으로 구성함

```python
batch_logs = [
    {"batch": "B01", "voltage_v": 25.2, "temp_c": 41.5, "valid": True},
    {"batch": "B02", "voltage_v": 21.8, "temp_c": 73.4, "valid": True},
    {"batch": "B03", "voltage_v": 17.5, "temp_c": 82.3, "valid": True},
    {"batch": "B04", "voltage_v": 24.6, "temp_c": None, "valid": False},
]

cell_temps_matrix = [
    [41.0, 41.8, 42.1],
    [67.5, 68.2, 68.9],
    [81.9, 82.3, 82.7],
]
```

<br>

## 4. 리스트 컴프리헨션 사용법과 주요 기능 예제

### 4.1 기본 변환과 필터링

- **변환(Mapping)**
    - 각 요소를 새 값으로 매핑하는 연산

- **필터링(Filtering)**
    - 조건을 만족하는 요소만 선별해 새 리스트에 담는 연산
    - `if`가 `for` 뒤에 오면 **포함 여부 필터**로 동작
    - `None` 같은 결측값을 먼저 걸러낸 뒤 수치 연산을 수행하면 `TypeError`를 예방할 수 있음

- **실습 코드**

    ```python
    # 유효한 온도만 추출 후 화씨 변환
    temps_f = [
        round(r["temp_c"] * 1.8 + 32, 1)
        for r in batch_logs
        if r["valid"] and r["temp_c"] is not None
    ]
    print("화씨 변환 목록:", temps_f)
    ```

### 4.2 조건부 표현식 결합

- 요소별로 서로 다른 라벨이나 보정값을 선택해 **모든 항목을 유지한 채 값만 치환**하는 패턴 ('if-else' in 표현식)
- 필터링(`if` 뒤 배치)과 달리 요소 개수가 줄어들지 않음
- `else`를 반드시 포함해야 하므로 `for` 앞에 작성함

- **실습 코드**

    ```python
    labels = [
        "OVERHEAT" if (r["temp_c"] is not None and r["temp_c"] > 80.0) else "NORMAL"
        for r in batch_logs
    ]
    print("배치 상태 라벨:", labels)
    ```

### 4.3 중첩 for를 활용한 평탄화

- 2차원 이상의 중첩 시퀀스를 순회 순서대로 펼쳐 1차원 리스트로 만드는 작업
- 중첩 'for'가 2단계 이상이거나 조건이 길어지면 일반 'for' 루프나 헬퍼 함수로 분리
- 중첩 'for'는 **바깥 루프 🡪 안쪽 루프** 순서로 읽힘 🡪 `for row in matrix for val in row` 순서를 지켜야 직관적임

- **실습 코드**

    ```python
    flattened_temps = [
        temp
        for row in cell_temps_matrix
        for temp in row
    ]
    print("평탄화 온도 목록:", flattened_temps)
    ```

### 4.4 중첩 리스트 생성 시 얕은 복사 함정 회피

- 2차원 그리드·버퍼를 초기화할 때 행마다 독립된 리스트를 생성하는 패턴
- `[[0.0] * 3] * 4`는 같은 내부 리스트 참조 4개를 복제하지만,
- `[ [0.0 for _ in range(3)] for _ in range(4) ]`는 행마다 새 리스트를 할당해 독립성을 보장함

- **실습 코드**

    ```python
    grid = [[0.0 for _ in range(3)] for _ in range(4)]
    grid[0][1] = 75.0
    print("0행 수정 후 1행:", grid[1])
    ```

<br>

> 아래의 항목은 실무 시 발생할 수 있는 문제이지만 이해가 되지 않는다면 지금은 그냥 넘어가도 문제없음
{: .pink-quote}

### 4.5 부작용 배제와 제너레이터 식 전환

- 컴프리헨션 내부에서 외부 상태 변형을 피하고, 단순 집계·스트리밍에는 제너레이터 식으로 전환하는 기준
    - 단순 집계는 제너레이터 식, 행 초기화는 컴프리헨션 기반 독립 생성, 부작용 코드 금지
- `print()`나 카운터 증감 같은 부작용을 넣으면 의도가 흐려짐
- `sum()`·`max()`·`any()`에 넘길 때는 중간 리스트를 만들지 않는 제너레이터 식이 메모리 효율적임

- **실습 코드**

    ```python
    # 권장: 집계에는 제너레이터 식 사용(중간 리스트 미생성)
    max_valid_temp = max(
        r["temp_c"]
        for r in batch_logs
        if r["temp_c"] is not None
    )
    print("최고 유효 온도:", max_valid_temp)
    ```

<br>

## 5. 챕터별 통합 실습

- **목적:**
    - 원시 시험·리뷰 레코드 배열에서 출하 후보 온도 리스트, 부품별 평점 맵, 고위험 부품 집합을 한 번에 파생할 수 있는지 확인

- **실습 코드:**

    ```python
    records = [
        {"part": "HTR-01", "market": "KR-220V", "temp": 93.1, "score": 5, "cost": 34000},
        {"part": "PMP-03", "market": "KR-220V", "temp": 88.9, "score": 2, "cost": 19000},
        {"part": "NTC-02", "market": "KR-220V", "temp": 92.7, "score": 4, "cost": 6500},
        {"part": "VLV-04", "market": "KR-220V", "temp": 96.2, "score": 3, "cost": 9500},
    ]

    approved_temps = [r["temp"] for r in records if r["score"] >= 3 and r["temp"] <= 95.5]
    rating_by_part = {r["part"]: r["score"] for r in records}
    watch_parts = {r["part"] for r in records if r["score"] < 3 or r["temp"] > 95.5}
    matrix_pairs = [(m, p) for m in ("KR-220V", "JP-100V") for p in ("HTR-01", "PMP-03")]

    print(approved_temps, rating_by_part, watch_parts, len(matrix_pairs))
    ```

- **확인 결과:**
    - 기준 충족 온도(`[93.1, 92.7]`)와 감시 대상 부품(`{"PMP-03", "VLV-04"}`), 다국가 매트릭스 조합 4건이 간결하게 추출되는지 확인
