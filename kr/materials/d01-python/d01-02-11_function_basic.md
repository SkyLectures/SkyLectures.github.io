---
layout: page
lang: kr
permalink: /kr/materials/d01-02-11_function_basic
title: "함수"
description: >-
    자주 쓰는 계산이나 검사를 한 이름으로 묶어 만들고, 인자를 넘겨 결과를 돌려받는 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **함수(Function)란?**
    - 반복되는 계산이나 검증 로직을 하나의 이름으로 묶어 재사용할 수 있게 만든 실행 단위
    - 입력(매개변수)을 받아 처리 블록을 실행하고 결과(기본값 `None`)를 돌려줌<br><br>

- **함수의 구현 방식**
    - 일반 함수: `def`로 이름을 붙여 정의한 뒤 호출해 쓰는 방식
    - 람다 함수(익명 함수): 이름이 없는 짧은 표현식 함수로, 정렬 기준(`key=`)이나 일회성 계산에 활용<br><br>

- **함수를 쓰는 이유**
    - 같은 로직을 여러 곳에서 복사하지 않고 한 곳에서 수정·관리할 수 있음
    - 코드의 역할을 나누어 읽기와 테스트를 쉽게 만듦<br><br>

- **특징**
    - **일급 객체:**
        - 변수에 담거나 다른 함수의 인자·반환값으로 전달할 수 있음

    - **인자와 기본값:**
        - 위치 인자, 기본값 인자, `*` 뒤 키워드 전용 인자(`kw-only`), 타입 힌트(`->`)를 쓸 수 있음

    - **스코프 탐색(LEGB):**
        - 변수를 **Local 🡪 Enclosing 🡪 Global 🡪 Built-in** 순서로 찾음

    - **반환 규약:**
        - `return`이 없으면 `None`을 반환하고, 여러 값을 쉼표로 반환하면 튜플로 묶임

<br>

## 2. 주요 활용 분야

- **배치 판정·보정 모듈화:**
    - V-Mini 2026 전압·온도 임계치 판정 및 단위 변환 함수 분리

- **입력 검증:**
    - 잘못된 값이나 범위 이탈을 함수 초입에서 걸러냄

- **정렬·콜백 전달:**
    - `sorted(..., key=...)`처럼 기준 함수를 넘겨 데이터 가공

- **기본 문서화:**
    - 독스트링(`"""..."""`)과 `help()`로 함수 사용법 확인

<br>

## 3. R&D 시나리오 데이터셋 구성

- 무선 핸디 진공청소기 **V-Mini 2026**의 배치별 검증 레코드와 안전 임계치를 함수 실습 기준으로 구성함

```python
BATCH_RECORDS = [
    {"batch": "B01", "voltage_v": 25.2, "temp_c": 41.5},
    {"batch": "B02", "voltage_v": 21.8, "temp_c": 73.4},
    {"batch": "B03", "voltage_v": 17.5, "temp_c": 82.3},
    {"batch": "B04", "voltage_v": 24.6, "temp_c": 54.2},
]
TEMP_LIMIT_C = 80.0
```

<br>

## 4. 함수 사용법과 주요 기능 예제

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-11_function-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

### 4.1 함수 정의, 호출, 기본 검증

- **함수 정의(Definition):**
     `def` 키워드로 함수 이름, 매개변수, 실행 본문을 묶어 등록하는 단계

- **함수 호출(Call):**
    - 함수 이름 뒤에 `()`를 붙여 인자를 넘기고 실행 결과를 받는 동작

- **입력 검증:**
    - 계산 전에 `isinstance()`나 범위 검사로 잘못된 값을 미리 막는 습관

- **가변 기본값 주의:**
    - `def f(buf=[])` 대신 `None`을 받고 함수 안에서 새 리스트를 만듦

- **실습 코드**

    ```python
    def add_ints(x: int, y: int) -> int:
        """두 정수의 합을 반환한다."""
        if not isinstance(x, int) or not isinstance(y, int):
            raise TypeError("x와 y는 정수여야 합니다.")
        return x + y

    print("독스트링:", add_ints.__doc__)
    print("합계:", add_ints(10, 20))
    ```

### 4.2 반환값과 키워드 전용 인자

- **반환값(`return`):**
    - 함수가 끝난 뒤 호출자에게 돌려주는 값이며, 생략 시 `None`, 여러 개면 튜플로 반환됨

- **키워드 전용 인자:**
    - 단독 `*` 뒤에 두어 반드시 `이름=값` 형태로 넘기게 하는 매개변수

- **순서 실수 예방:**
    - 분자·분모나 기준값처럼 의미가 다른 인자의 위치가 바뀌는 실수를 줄임

- **실습 코드**

    ```python
    def evaluate_ratio(numerator: float, *, denominator: float = 100.0) -> tuple[float, bool]:
        if denominator == 0:
            raise ZeroDivisionError("denominator는 0일 수 없습니다.")
        ratio = numerator / denominator
        return ratio, ratio <= 1.0

    val, ok = evaluate_ratio(75.0, denominator=100.0)
    print("비율/통과:", val, ok)
    ```

### 4.3 스코프(LEGB), `global`, `nonlocal`

- **스코프(Scope):**
    - 이름이 유효하게 참조되는 범위

- **LEGB 규칙:**
    - **Local(함수 내부) → Enclosing(바깥 함수) → Global(모듈 최상위) → Built-in(내장)** 순서로 탐색

- **`global`:**
    - 함수 안에서 모듈 전역 변수의 값을 새로 대입(`=`)할 때 선언

- **`nonlocal`:**
    - 중첩 함수 안에서 감싼 외부 함수의 변수를 새로 대입할 때 선언

- **실무 기준:**
    - 전역 변수를 직접 바꾸기보다 인자로 받고 `return`으로 돌려주는 편이 이해하고 테스트하기 쉬움

- **실습 코드**

    ```python
    def make_accumulator(start: int = 0):
        total = start

        def add_delta(delta: int) -> int:
            nonlocal total
            total += delta
            return total

        return add_delta

    acc = make_accumulator(10)
    print("누적 1:", acc(5))
    print("누적 2:", acc(-3))
    ```

### 4.4 람다 함수와 루프 변수 캡처 주의

- **람다 함수:**
    - `lambda 매개변수: 표현식` 형태의 짧은 익명 함수

- **루프 캡처 주의:**
    - 반복문 안에서 만든 `lambda`가 루프 변수를 그대로 참조하면, 실행 시점에 마지막 값만 읽히는 문제가 생길 수 있음

- **해결 방법:**
    - 기본값 인자(`factor=f`)로 그 회차의 값을 고정해 둠

- **실습 코드**

    ```python
    scale_funcs = [lambda v, factor=f: round(v * factor, 2) for f in (0.9, 1.0, 1.1)]
    print("보정 배율 적용:", [fn(20.0) for fn in scale_funcs])
    ```

### 4.5 내장 함수와 기본 정보 확인

- **내장 함수:**
    - `import` 없이 바로 쓰는 집계·변환·정렬 함수 모음

- **기본 정보 확인:**
    - `__doc__`이나 `help()`로 함수 설명과 매개변수 구성을 빠르게 확인

- **주요 내장 함수 1줄 요약**

    | 함수       | 1줄 설명                                     |
    | :--------- | :------------------------------------------- |
    | `sum()`    | 이터러블의 숫자 합계를 계산함                |
    | `round()`  | 숫자를 지정한 소수 자릿수로 반올림함         |
    | `divmod()` | 나눗셈의 `(몫, 나머지)` 튜플을 함께 반환함   |
    | `any()`    | 요소 중 하나라도 참이면 `True`를 반환함      |
    | `all()`    | 모든 요소가 참이면 `True`를 반환함           |
    | `sorted()` | 원본을 바꾸지 않고 정렬된 새 리스트를 반환함 |

- **실습 코드**

    ```python
    temps = [r["temp_c"] for r in BATCH_RECORDS]
    quotient, remainder = divmod(int(sum(temps)), len(temps))
    any_overheat = any(t > TEMP_LIMIT_C for t in temps)
    sorted_by_temp = sorted(BATCH_RECORDS, key=lambda item: item["temp_c"])

    print("몫/나머지:", quotient, remainder)
    print("과열 존재:", any_overheat)
    print("온도순 배치:", [r["batch"] for r in sorted_by_temp])
    ```
