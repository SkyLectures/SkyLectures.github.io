---
layout: page
lang: kr
permalink: /kr/materials/d01-02-08_conditional-statements_basic
title: "조건문"
description: >-
    if·elif·else로 조건을 평가해 임계치 판정, 예외 차단, 상태별 실행 경로를 나누는 핵심 분기 구문인 조건문에 대하여 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **조건문(Conditional Statement)이란?**
    - 주어진 불리언(참/거짓) 조건을 평가해 **실행할 코드 블록을 분기하는 제어문**임
    - 순차 실행 흐름 위에서 `if` / `elif` / `else`로 경로를 나누어, 상태별 판정과 예외 차단을 결정함

- **특징**
    - **콜론(`:`)과 들여쓰기 블록:**
        - `if`, `elif`, `else` 헤더 끝의 `:`은 블록 시작을 알림
        - 동일한 들여쓰기 폭(PEP 8 기준 공백 4칸)이 한 블록을 구성함

    - **단락 평가(Short-Circuit Evaluation):**
        - `and`/`or` 조합 조건은 결과가 확정되는 순간 뒤쪽 식을 평가하지 않음
        - `if-elif-else` 체인은 위에서부터 처음 참이 된 분기만 실행함

    - **대입(`=`)과 동등 비교(`==`) 분리:**
        - `=`: 이름 바인딩(할당)
        - `==`: 값 동등성 비교
        - 범위 검사: `min_v <= v <= max_v`처럼 연쇄 비교로 작성 가능함

    - **조건부 표현식(삼항 연산자):**
        - `value_if_true if cond else value_if_false` 형태로 한 줄 값 선택이 가능함

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-08_conditional-statements-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

## 2. 주요 활용 분야

- **시험 합불 및 등급 판정:**
    - 배터리 전압·온도 임계치 초과 여부에 따른 `PASS` / `WARN` / `FAIL` 분류

- **입력·스키마 가드레일:**
    - `None`, 빈 문자열, 범위 이탈 값의 조기 차단 및 기본값 대체

- **라우팅·제어 분기:**
    - 센서 상태나 모드 플래그에 따른 후속 파이프라인 선택

- **경보 에스컬레이션:**
    - 연속 이상 횟수나 누적 지표에 따른 단계별 알림 제어

<br>

## 3. R&D 시나리오 데이터셋 구성

- 무선 핸디 진공청소기 **V-Mini 2026**의 배치 검증 레코드와 안전 임계치를 조건문 실습 기준으로 구성함

```python
voltage_min_v = 18.0
temp_warn_c = 70.0
temp_limit_c = 80.0

batch_samples = [
    {"batch": "B01", "voltage_v": 25.2, "temp_c": 41.5, "sensor_ok": True},
    {"batch": "B02", "voltage_v": 21.8, "temp_c": 73.4, "sensor_ok": True},
    {"batch": "B03", "voltage_v": 17.5, "temp_c": 82.3, "sensor_ok": True},
    {"batch": "B04", "voltage_v": 24.6, "temp_c": 54.2, "sensor_ok": False},
]
```

<br>

## 4. 조건문 사용법과 주요 기능 예제

### 4.1 기본 분기(`if` / `else`)와 블록 구조

- 조건이 참일 때와 거짓일 때 각각 다른 블록을 실행하는 이지선다 분기
- 콜론(`:`) 뒤의 들여쓰기 블록이 끝나는 지점에서 제어 흐름이 다시 합류
- `=`(할당)와 `==`(비교)를 혼동하지 않아야 함

- **실습 코드**

    ```python
    sample = batch_samples[0]

    if sample["temp_c"] <= temp_limit_c:
        print(f"{sample['batch']}: 온도 기준 충족 ({sample['temp_c']}C)")
    else:
        print(f"{sample['batch']}: 온도 한계 초과 ({sample['temp_c']}C)")
    ```


### 4.2 다중 분기(`if` / `elif` / `else`)와 중첩 `if` 비교

- **다중분기:**
    - 여러 상호 배타적 구간을 순서대로 검사하는 구조

- **중첩 `if`**
    - 한 분기 내부에서 세부 조건을 한 번 더 나누는 구조

- 두 방식이 같은 결과를 낼 수 있으나, 단계가 깊어질수록 `elif`나 조기 반환(guard)을 쓰면 들여쓰기 깊이를 줄여 가독성을 유지할 수 있음

- **실습 코드**

    ```python
    def classify_thermal(temp_c: float) -> str:
        if temp_c > temp_limit_c:
            return "FAIL"
        elif temp_c >= temp_warn_c:
            return "WARN"
        else:
            return "PASS"

    for rec in batch_samples:
        status = classify_thermal(rec["temp_c"])
        print(f"{rec['batch']} -> {status}")
    ```


### 4.3 연쇄 비교와 논리 단락 평가(`and` / `or` / `not`)

- **연쇄 비교**
    - 여러 경계 조건을 한 번에 서술하는 비교 방식
    
- **논리 단락 평가**
    - 불필요한 뒤쪽 평가를 생략하는 단락 논리 연산
    - `sensor_ok and (voltage_v >= voltage_min_v)`에서 앞 조건이 거짓이면 뒤 식을 실행하지 않음<br>
        🡪 `None`·빈 컨테이너·유효성 플래그를 앞세우면 방어 코드가 간결해짐

- **실습 코드**

    ```python
    for rec in batch_samples:
        in_voltage_band = voltage_min_v <= rec["voltage_v"] <= 26.0
        is_ready = rec["sensor_ok"] and in_voltage_band
        print(f"{rec['batch']}: 센서/전압 유효={is_ready}")
    ```


### 4.4 조건부 표현식(인라인 `if-else`)

- 분기 결과로 **값 자체**를 선택해 변수에 바인딩하는 표현식
- 문장(statement)이 아니라 식(expression)이므로 `else`를 생략할 수 없음
- 다중 중첩 대신 단순 태그·라벨 치환에만 쓰는 것이 적절함

- **실습 코드**

    ```python
    rec = batch_samples[2]
    action = "SHUTDOWN" if rec["temp_c"] > temp_limit_c else "CONTINUE"
    print(f"{rec['batch']} 조치: {action}")
    ```


### 4.5 진리값(Truthy/Falsy) 함정과 명시적 비교

- 빈 컨테이너·`0`·`None`이 거짓으로 평가되는 규칙과, `0.0`·`False`를 정상 값과 구분하는 검증 패턴
- `if value:`는 `None`과 `0`/`0.0`/빈 리스트를 구분하지 못하므로, 수치 측정값은 `is not None`이나 명시적 임계치 비교를 우선함

- **실습 코드**

    ```python
    measured_delta = 0.0  # 0.0도 유효한 측정값일 수 있음

    # 잘못된 예: 0.0이 falsy로 취급되어 누락 판정됨
    if not measured_delta:
        print("암묵적 검사: 측정값 없음으로 오인")

    # 권장: None 여부와 임계치를 분리해 검사
    if measured_delta is None:
        print("명시적 검사: 결측")
    else:
        print(f"명시적 검사: 유효값 {measured_delta}")
    ```


### 4.6 경계값 순서 오류 방지(`elif` 순서)

- 겹치는 구간 조건에서 평가 순서가 결과에 미치는 영향을 확인하는 실습
- `if temp_c >= 70.0:`을 먼저 두면 `82.3C`도 `WARN`에서 멈춤 🡪 **가장 엄격한(또는 좁은) 임계치부터** 검사해야 함

- **실습 코드**

    ```python
    temps_to_check = [41.5, 73.4, 82.3]

    # 잘못된 순서 예시(참고): WARN이 FAIL을 가림
    wrong_labels = []
    for t in temps_to_check:
        if t >= temp_warn_c:
            wrong_labels.append("WARN")
        elif t > temp_limit_c:
            wrong_labels.append("FAIL")
        else:
            wrong_labels.append("PASS")
    print("순서 오류 결과:", wrong_labels)
    ```

<br>

## 5. 챕터별 통합 실습

- **목적:**
    - 누수·인증 상태·추출 온도·유량·수질 경도가 복합될 때
    - 안전·인증 결함(`CRITICAL`)이 일반 검토(`REVIEW`)보다 우선 판정되는지 확인

- **실습 코드:**

    ```python
    brew_temp_c = 94.4
    flow_ml_s = 3.9
    hardness_ppm = 42.5
    kc_passed = True
    leak_detected = False

    if leak_detected or not kc_passed or brew_temp_c > 96.5:
        decision = "CRITICAL"
    elif not (90.0 <= brew_temp_c <= 95.0) or flow_ml_s < 3.6 or hardness_ppm > 120.0:
        decision = "REVIEW"
    else:
        decision = "PASS"

    release_action = "출하 보류" if decision != "PASS" else "양산 승인"
    print(decision, "->", release_action)
    ```

- **확인 결과:**
    - KC 인증 통과·무누수 상태에서 온도/유량/경도가 기준 내일 때 `PASS`가 나오는지 확인
    - 하나라도 벗어나면 `REVIEW`/`CRITICAL`로 출하 보류가 유도되는지 확인