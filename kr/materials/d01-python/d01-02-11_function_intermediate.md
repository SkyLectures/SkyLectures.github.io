---
layout: page
lang: kr
permalink: /kr/materials/d01-02-11_function_intermediate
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
    - 반복되는 연산과 검증 로직을 하나의 기능으로 묶어서 재사용 가능한 단위로 구조화 및 캡슐화하고,<br>
        모듈 내의 하나로 처리할 수 있는 기능으로 정의하여 활용하는 방법
    - 입력 계약·스코프·반환값을 명확히 관리하게 만드는 파이썬의 핵심 실행 객체    
        - 입력(매개변수)을 받아 처리 블록을 실행하고 결과(기본값 `None`)를 반환함
        - 반복되는 로직을 재사용할 수 있도록 해서 , 또는 그 단위
    - 파이썬에서 `def`로 정의된 함수와 `lambda`로 만든 익명 함수는 모두 `function` 클래스의 인스턴스로 생성됨
    - 호출 시 `__call__` 메서드가 자동적으로 실행됨<br><br>

- **함수의 구현 방식**
    - 일반 함수: 정의문을 통해 정의한 후에 사용할 수 있는 방식
    - 람다 표현식(람다 함수, 익명 함수): 정의한 후에 바로 실행이 가능한 방식<br><br>

- **함수를 정의하는 이유**
    - 함수를 먼저 정의해야 프로그램을 로딩할 때 함수가 실행될 수 있는 구조를 파이썬 내부적으로 생성해 놓을 수 있음<br><br>

- **특징**
    - **일급 객체 및 네임스페이스 등록:**
        - 모듈 로딩 시
            - 함수명이 전역 네임스페이스(`globals()`)의 키로 등록됨
            - 객체 속성(`__dict__`, `__annotations__`, `__defaults__`, `__kwdefaults__`)을 가짐

    - **호출 규약과 키워드 전용 인자:**
        - 위치 인자·기본값·`*` 이후 키워드 전용 인자(`kw-only`)·반환 타입 힌트(`->`)를 명시할 수 있음

    - **LEGB 스코프 탐색:**
        - 변수 조회는 **Local 🡪 Enclosing(내부/클로저) 🡪 Global 🡪 Built-in** 순서로 진행됨

    - **반환 규약:**
        - 명시적 `return`이 없으면 `None`을 돌려줌
        - 여러 값은 튜플 패킹으로 반환됨

<br>

## 2. 주요 활용 분야

- **배치 판정·보정 모듈화:**
    - V-Mini 2026 전압·온도 임계치 판정 및 단위 변환 함수 분리

- **입력 계약 검증(Guard):**
    - `isinstance`·범위 검사로 잘못된 타입이나 결측값을 조기 차단

- **콜백·전략 주입:**
    - 정렬 키(`key=`), 연산 디스패치 테이블, 팩토리/클로저 기반 상태 캡슐화

- **자기 점검 및 문서화:**
    - `__doc__`, `inspect.signature()`, `dis.dis()`를 통한 시그니처·바이트코드 확인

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


### 4.1 함수 정의, 호출, 타입 가드

- **함수 정의(Definition):**
    - 함수의 실제 동작(본문)을 작성해 메모리에 함수 객체(function 인스턴스)를 만들고 이름에 연결하는 단계
    - `def` 키워드로 함수의 이름, 매개변수, 실행할 본문을 묶어 함수 객체를 생성하고 현재 네임스페이스에 등록하는 작업

- **함수 호출(Call):**
    - 정의된 함수 이름 뒤에 괄호 `()`를 붙여 인자(argument)를 전달하고 본문을 실행해 반환값을 얻는 작업

- **타입 가드(Type Guard):**
    - 함수 내부에서 `isinstance()` 등으로 전달된 인자의 자료형을 확인하여
    - 런타임 중에 의도하지 않은 타입이 들어왔을 때 예외(`TypeError` 등)를 발생시켜 조기에 차단하는 안전장치
    - 파이썬 함수는 기본적으로 어떤 자료형이든 받을 수 있도록 제너릭(Generic)한 방식으로 동작함
    - 숫자 계산처럼 자료형을 엄격히 제한해야 하는 R&D 검증 함수에서는 타입 가드를 명시하는 편이 안전함
        - `isinstance` 검증과 `TypeError`/`ValueError`를 명시
        - `bool`은 `int`의 하위 클래스이므로 정수 검증 시 별도 제외 필요

- **가변 기본값 금지:**
    - `def f(buf=[])` 대신 `None`을 받고 내부에서 새 리스트를 생성할 것을 권장함

- **실습 코드**

    ```python
    def add_ints(x: int, y: int) -> int:
        """두 정수의 합을 반환한다."""
        if isinstance(x, bool) or not isinstance(x, int):
            raise TypeError("x는 bool이 아닌 int여야 합니다.")
        if isinstance(y, bool) or not isinstance(y, int):
            raise TypeError("y는 bool이 아닌 int여야 합니다.")
        return x + y

    print("함수 객체:", add_ints, callable(add_ints))
    print("독스트링:", add_ints.__doc__)
    print("합계:", add_ints(10, 20))
    ```

<br>

### 4.2 호출 연산자(`__call__`), 반환값, 키워드 전용 인자

- **호출 연산자(`__call__`):**
    - 객체 뒤에 괄호 `()`를 붙여 실행할 때, 파이썬이 내부적으로 `__call__` 메서드를 찾아 인자와 바인딩해 호출하는 규칙
    - 함수도 `function` 클래스의 인스턴스이므로 `fn(a, b)`는 `fn.__call__(a, b)`로 이어짐
    - 커스텀 클래스도 `__call__`을 정의하면 함수처럼 호출할 수 있음

- **반환값(`return`):**
    - 함수 실행이 끝난 뒤 호출자에게 돌려주는 결과 값
    - 명시적 `return`이 없으면 `None`이 반환됨
    - `return a, b`처럼 쉼표로 나열한 다중 결과는 튜플로 묶여 전달됨

- **키워드 전용 인자(Keyword-Only Parameter):**
    - 매개변수 목록에서 단독 `*` 뒤에 선언해, 위치가 아니라 반드시 `이름=값` 형태로만 전달하도록 강제하는 인자
    - `evaluate_ratio(numerator, *, denominator=100.0)`처럼 `*`를 두면 의미가 다른 인자(분자·분모, 기준값·옵션)의 순서가 뒤바뀌는 실수를 문법 수준에서 차단할 수 있음

- **실습 코드**

    ```python
    def evaluate_ratio(numerator: float, *, denominator: float = 100.0) -> tuple[float, bool]:
        if denominator == 0:
            raise ZeroDivisionError("denominator는 0일 수 없습니다.")
        ratio = numerator / denominator
        return ratio, ratio <= 1.0

    val, ok = evaluate_ratio(75.0, denominator=100.0)
    print("비율/통과:", val, ok)
    print("__call__ 동일성:", evaluate_ratio.__call__(50.0, denominator=100.0))
    ```

<br>

### 4.3 스코프(LEGB), `global`, `nonlocal`

- **스코프(Scope):**
    - 코드에서 변수·함수 같은 이름(식별자)이 유효하게 참조·바인딩되는 영역

- **식별자 탐색(LEGB) 규칙:**
    - 파이썬이 이름을 찾을 때 적용하는 검색 우선순위
    - (L-E-G-B)과 바깥 영역 바인딩을 재할당하기 위한 선언 키워드
        - L (Local): 현재 실행 중인 함수 내부(매개변수 포함)
        - E (Enclosing): 현재 함수를 감싸고 있는 바깥 함수(중첩 함수·클로저)의 영역
        - G (Global): 현재 모듈(파일) 최상위 네임스페이스
        - B (Built-in): len, print, sum 등 파이썬 기본 내장 영역

    - 모듈 전역 재할당은 `global`, 감싼 외부 함수 변수 갱신은 `nonlocal`을 사용
        - **global:**
            - 함수 내부에서 모듈 전역 변수를 재할당(x = ...)할 것임을 선언하는 키워드
            - 함수 내부에서 `x = ...`처럼 대입하면 기본적으로 지역 변수로 취급됨
            - 실무에서는 전역 변수를 직접 갱신하기보다 인자·반환값으로 상태를 흘리는 편이 테스트하기 쉬움

        - **nonlocal:**
            - 중첩 함수 내부에서 전역이 아닌 바깥 함수(E 영역)의 변수를 재할당할 것임을 선언하는 키워드

    - **읽기 vs 재할당:**
        - 함수 안에서 바깥 변수를 읽기만 할 때는 LEGB가 자동으로 동작해 키워드가 필요 없음
        - 하지만 함수 본문에 x = ... 같은 재할당 문장이 하나라도 있으면 컴파일 단계에서 x를 지역 변수로 간주함
        - 바깥 바인딩을 바꾸려면 global이나 nonlocal을 명시해야 함
        - 명시 없이 읽고 쓰면 UnboundLocalError 발생

    - **내부 가변 객체 수정 예외:**
        - global/nonlocal 없이도 items.append(v)처럼 참조 대상 객체 자체를 제자리 변경할 수는 있으나,
        - 상태 추적이 어려워지므로 명시적 설계가 필요함

    - **실무 기준:**
        - 전역 상태를 global로 직접 덮어쓰면 호출 순서에 따라 결과가 흔들리고 테스트 격리가 어려워짐
        - **상태 격리:**
            - `global` 남용을 피하고
            - `nonlocal`/클로저나 명시적 반환값으로 제어
            - 동적 `exec`/`eval`은 지양

        - 상태가 필요하면
            - 인자와 반환값으로 흘리거나,
            - 카운터·설정 캡슐화가 꼭 필요할 때만 nonlocal(클로저) 또는 클래스/데이터클래스를 사용함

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

<br>

### 4.4 람다 함수와 지연 바인딩 함정 회피

- **람다 함수**
    - 이름이 없는 단일 표현식 함수(`lambda`)
    - 루프 내 람다에서는 기본값 인자로 현재 값을 고정하는 패턴임
    - `lambda`도 `function` 인스턴스이지만, 컴프리헨션/루프 안에서 `[lambda: x for x in ...]`처럼 쓰면 루프 종료 후 마지막 `x`를 참조하는 **늦은 바인딩(late binding)** 버그가 발생함
    
- **람다 캡처:**
    - 루프 안에서 lambda가 외부 루프 변수를 참조할 때
        - 값이 생성 시점이 아니라 호출 시점에 조회(지연 바인딩, Late Binding)되어,
        - 모든 함수가 루프의 마지막 값을 공유하게 되는 문제를 피하기 위한 규칙        
    - 루프 내 `lambda`는 기본값 바인딩(`factor=f`) 또는 `functools.partial` 사용

    - 문제 발생의 이유
        - for f in (0.9, 1.0, 1.1):로 만든 람다 본문이 f를 이름(참조)으로 캡처하면,
        - f는 람다 생성 당시의 0.9가 아니라 실행될 때 스코프에 남아 있는 마지막 값(1.1)을 읽게 됨

        ```python
        # 의도와 다른 예: 호출 시점에 마지막 f(1.1)만 참조
        bad_funcs = [lambda v: round(v * f, 2) for f in (0.9, 1.0, 1.1)]
        print([fn(20.0) for fn in bad_funcs])   # [22.0, 22.0, 22.0]
        ```

        - 해결 방법
            - 기본값 바인딩(factor=f):
                - 함수 정의 시점에 기본값 표현식이 평가되어 각 함수 객체의 __defaults__에 그 회차의 값이 고정됨
            - functools.partial:
                - 원본 함수와 인자를 명시적으로 묶은 새 호출 가능 객체를 즉시 생성하므로,
                - 루프 변수 공유를 구조적으로 차단하고 가독성도 높임

            ```python
            from functools import partial

            good_lambda = [lambda v, factor=f: round(v * factor, 2) for f in (0.9, 1.0, 1.1)]
            good_partial = [partial(lambda factor, v: round(v * factor, 2), f) for f in (0.9, 1.0, 1.1)]

            print([fn(20.0) for fn in good_lambda])   # [18.0, 20.0, 22.0]
            print([fn(20.0) for fn in good_partial])  # [18.0, 20.0, 22.0]
            ```

- **실습 코드**

    ```python
    # 잘못된 예(참고): late_funcs = [lambda: r["batch"] for r in BATCH_RECORDS]
    scale_funcs = [lambda v, factor=f: round(v * factor, 2) for f in (0.9, 1.0, 1.1)]
    print("보정 배율 적용:", [fn(20.0) for fn in scale_funcs])
    ```

<br>

### 4.5 내장 함수와 메타데이터 조회

- **내장 함수(Built-in Functions)**
    - 파이썬 인터프리터가 import 없이 바로 쓸 수 있도록 기본 제공하는 집계·변환·정렬 유틸리티 함수들
    - 반복문으로 매번 구현할 필요 없는 연산은 내장 함수를 쓰면 가독성과 성능이 좋아짐

- **메타데이터 조회(Metadata Inspection):**
    - 함수 객체의 시그니처, 독스트링, 매개변수 규칙, 바이트코드 같은 내부 정보를 실행 중에 읽어 오는 점검 기능
        - inspect, __annotations__, __doc__ 등
    - 빈 시퀀스에서 all([])은 True, any([])는 False를 반환하므로 빈 배치 검증 시 주의해야 함
    - eval/exec는 신뢰할 수 없는 문자열 실행 위험 때문에 실무 파이프라인에서 배제함
    - 함수 계약 확인에는 inspect.signature()를 활용함 
    
- **주요 내장 함수 1줄 요약**

    | 함수       | 1줄 설명                                                                                              |
    | :--------- | :---------------------------------------------------------------------------------------------------- |
    | `sum()`    | 이터러블의 수치 요소 합계를 계산하며(선택적 `start` 초기값 지원), 집계용으로 쓰임                     |
    | `round()`  | 부동소수점·수치를 지정한 소수 자릿수(기본 0)로 반올림함(은행가 반올림/라운드 투 이븐 규칙)            |
    | `divmod()` | 두 수의 나눗셈에서 `(몫, 나머지)` 튜플을 한 번에 계산함                                               |
    | `any()`    | 이터러블 안에 참(truthy)인 요소가 **하나라도** 있으면 `True`, 비었거나 모두 거짓이면 `False`를 반환함 |
    | `all()`    | 이터러블의 **모든** 요소가 참이거나 비어 있으면 `True`, 하나라도 거짓이면 `False`를 반환함            |
    | `sorted()` | 원본을 유지한 채 정렬 기준(`key`, `reverse`)에 따라 **새 리스트**를 반환함                            |

- **실습 코드**

    ```python
    import inspect

    temps = [r["temp_c"] for r in BATCH_RECORDS]
    quotient, remainder = divmod(sum(temps).__int__(), len(temps))
    any_overheat = any(t > TEMP_LIMIT_C for t in temps)
    sorted_by_temp = sorted(BATCH_RECORDS, key=lambda item: item["temp_c"])

    print("몫/나머지:", quotient, remainder)
    print("과열 존재:", any_overheat)
    print("온도순 배치:", [r["batch"] for r in sorted_by_temp])
    print("시그니처:", inspect.signature(evaluate_ratio))
    ```

<br>

## 5. 챕터별 통합 실습

- **목적:**
    - 목표 온도·허용 편차·대상 시장을 키워드 전용 인자로 강제해 호출 실수를 막고,
    - 편차 크기 순으로 시험 회차를 정렬할 수 있는지 확인

- **실습 코드:**

    ```python
    def score_brew_run(
        temp_c: float,
        flow_ml_s: float,
        *,
        market: str = "KR-220V",
        target_temp_c: float = 93.0,
        tolerance_c: float = 2.5,
    ) -> tuple[str, str, float]:
        """시장별 기준 온도 대비 편차를 계산해 (시장, 등급, 편차)를 반환한다."""
        delta = round(temp_c - target_temp_c, 2)
        if abs(delta) > tolerance_c or flow_ml_s < 3.5:
            grade = "FAIL"
        elif abs(delta) > 1.0:
            grade = "WARN"
        else:
            grade = "PASS"
        return market, grade, delta

    candidates = [(93.1, 4.1), (89.1, 3.8), (94.3, 3.4)]
    scored = [score_brew_run(t, f, market="KR-220V") for t, f in candidates]
    by_delta = sorted(scored, key=lambda x: abs(x[2]), reverse=True)
    print("원본 판정:", scored)
    print("편차순 정렬:", by_delta)
    ```

- **확인 결과:**
    - 편차가 가장 큰 회차(`-3.9°C`, `FAIL`)가 최상단에 정렬되어 엔지니어링 리뷰 우선순위가 명확해지는지 확인