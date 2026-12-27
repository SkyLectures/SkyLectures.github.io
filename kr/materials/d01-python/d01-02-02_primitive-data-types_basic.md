---
layout: page
lang: kr
permalink: /kr/materials/d01-02-02_primitive-data-types_basic
title: "파이썬 기본 자료형"
description: >-
    파이썬이 제공하는 기본 자료형(단일 값 중심 내장 타입)의 특징과 불변성, 실무 주의점을 핵심 예제 중심으로 빠르게 정리합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


> 파이썬에서 **기본 자료형**은 여러 요소를 묶는 컨테이너(list, tuple, dict, set)와 달리, <span style="color: #C33">**하나의 값 단위로 다루는 내장 타입**</span>을 말함
{: .yellow-quote}

<br>

## 1. 핵심 기본 자료형

### 1.1 자료형 별 정의

- **int**
    - 부호가 있는 임의 정밀도(arbitrary-precision) 정수를 나타내는 내장 수치 타입
    - 핵심 기본형(시스템 관점에서는 힙 기반 정수 객체)
    - 정의의 초점: 수학적 수 표현

- **float**
    - IEEE 754 배정밀도(64비트) 부동소수점 규칙으로 근사 표현되는 실수 타입
    - 핵심 기본형(이진 근사 수치형)
    - 정의의 초점: 수학적 수 표현

- **bool**
    - 참(True)과 거짓(False) 두 값만 가지는 논리 타입(int의 서브클래스)
    - 핵심 기본형(논리형·정수 파생형)
    - 정의의 초점: 진릿값 판정

- **str**
    - 유니코드 코드 포인트(문자)로 구성된 불변 문자 시퀀스 타입
    - 기본형 묶음 내 예외(시퀀스/컨테이너 성격 겸함)
    - 정의의 초점: 순서가 있는 요소 열(시퀀스)

- **NoneType**
    - 값의 부재·미지정을 표현하기 위해 None 단 하나만 존재하는 싱글톤 타입
    - 기본형 묶음 내 예외(센티넬/널 타입)
    - 정의의 초점: 결측·미지정 표시

- **complex**
    - 실수부와 허수부를 각각 부동소수점으로 보관하는 복소수 타입
    - 보조 수치형(복합 스칼라)
    - 정의의 초점: 수학적 수 표현

- **bytes**
    - 0~255 범위의 정수(바이트)로 이루어진 불변 원시 바이트 시퀀스 타입
    - 저수준 시퀀스형(스칼라 아님)
    - 정의의 초점: 순서가 있는 요소 열(시퀀스)

- **bytearray**
    - bytes와 동일한 범위의 값을 담되 제자리 수정이 가능한 가변 바이트 시퀀스 타입
    - 저수준 가변 시퀀스형(스칼라 아님)
    - 정의의 초점: 순서가 있는 요소 열(시퀀스)<br><br>

    > **보조 스칼라 타입:**<br>
    > 복소수 `complex` (`2 + 3j`)와 원시 바이트 시퀀스 `bytes` (`b"data"`)도 내장 스칼라/저수준 타입에 속하지만,<br>
    > 기본에서는 위 5가지를 먼저 잡는 편이 직관적
    {: .gray-quote}

<br>

### 1.2 자료형 별 비교 요약

| 구분             | 타입     | 리터럴 예시    | 가변성 | 주요 특징                                              |
| ---------------- | -------- | -------------- | ------ | :----------------------------------------------------- |
| 정수             | int      | 42, -10, 1_000 | 불변   | 임의 정밀도(오버플로 없음), 2·8·16진 리터럴 지원       |
| 부동소수점       | float    | 3.14, 1e-3     | 불변   | IEEE 754 배정밀도 기반, 2진 근사로 인한 오차 가능      |
| 논리             | bool     | True, False    | 불변   | int의 서브클래스(True == 1, False == 0)                |
| 문자열           | str      | "안녕", 'abc'  | 불변   | 유니코드 코드 포인트 시퀀스(컨테이너 성격도 일부 겸함) |
| 널(Null)/없음    | NoneType | None           | 불변   | 값의 부재·미지정을 나타내는 싱글톤 객체                |

<br>

### 1.3 불변(immutable)이란?

- <span style="color: #383">한 번 만들어진 객체의 내부 상태(값·내용)를 그 자리에서 바꿀 수 없는 성질</span>
- 입문자가 헷갈리는 이유는 x = 10 뒤에 x = 20을 쓰면 값이 바뀐 것처럼 보이기 때문
- <span style="color: #C33">**실제로는 객체가 바뀐 것이 아니라 변수(x)가 가리키는 대상(참조)이 새 객체로 교체된 것**</span>

- 비유에 의한 이해
    - 이름표와 물건: 변수는 물건 자체가 아니라 이름표(포스트잇)
    - 불변(int, float, bool, str, None):
        - 콘크리트 블록처럼 속을 깎아 고칠 수 없으므로,
        - 다른 값이 필요하면 새 블록을 만들고 이름표를 옮겨 붙임
    - 가변(참고용 list, dict):
        - 화이트보드처럼 지우고 덧쓸 수 있어,
        - 같은 이름표를 공유하는 다른 곳에서도 변화가 보임
        - 리스트 같은 컨테이너 자료형은 여러 자료형들이 모여 있어서 각각을 빼거나 넣거나 하기때문에 리스트 자체는 가변임


<br>

## 2. 타입별 예제

### 2.1 정수 (int)

- 언더스코어(`_`)로 자릿수 구분이 가능함
- 나눗셈 연산자(`/`, `//`)에 따라 반환 타입이 달라짐

    ```python
    sample_count = 1_200
    offset = -5
    hex_mask = 0xFF

    print(type(sample_count))       # <class 'int'>
    print(sample_count // 10)       # 120 (정수 나눗셈 -> int)
    print(sample_count / 10)        # 120.0 (실수 나눗셈 -> float)
    print(hex_mask, bin(hex_mask))  # 255 0b11111111
    ```

<br>

### 2.2 부동소수점 (float)

- 과학적 표기법(`e`, `E`)을 지원함
    - 과학적 표기법 또는 지수 표기법
    - e 또는 E는 “10의 거듭제곱을 곱한다”는 뜻의 축약 기호
    - 기본 형태: 
        - aEb 또는 aeb $\rightarrow$ $a \times 10^b$
            - 1.5e-2 $= 1.5 \times 10^{-2} = 0.015$
            - 3.0E6 $= 3.0 \times 10^{6} = 3000000.0$
    - 파이썬에서의 특징:
        - 대·소문자 구분 없이 동작
        - 항상 float 타입을 만듦
            - (type(1e3) $\rightarrow$ <class 'float'>)
            - 자연로그 밑 $e$($\approx 2.71828$)와는 무관함
    - 출력 포맷 팁:
        - print()가 자동으로(임의로) 지수 표기를 섞어 낼 수 있음<br>
            🡪 고정 소수점이나 자릿수 통제가 필요하면 f"{val:.4f}"처럼 포맷 지정자를 명시하는 편이 안전함

- 금융·정밀 측정처럼 2진 부동소수점 오차가 치명적인 경우에는 `decimal.Decimal`을 별도로 사용

    ```python
    voltage = 3.3
    scale = 1.5e-2
    approx_sum = 0.1 + 0.2

    print(type(voltage))            # <class 'float'>
    print(scale)                    # 0.015
    print(approx_sum)               # 0.30000000000000004
    print(round(approx_sum, 2))     # 0.3
    ```

<br>

### 2.3 논리 (bool)

- 조건식·비교 연산의 결과 타입
- `isinstance(True, int)`가 `True`로 평가됨
- 산술 연산에 섞어 쓰는 것보다 명시적 분기나 `int()` 변환을 권장함

    ```python
    is_valid = True
    is_empty = False

    print(type(is_valid))           # <class 'bool'>
    print(isinstance(True, int))    # True
    print(int(is_valid), int(is_empty))  # 1 0
    ```

<br>

### 2.4 문자열 (str)

- 한 번 생성된 문자열은 제자리 수정이 불가능
- 치환·분할·포맷팅은 새 문자열을 반환함

    ```python
    model_name = "V-Mini 2026"
    multiline = """라인 1
    라인 2"""

    print(type(model_name))         # <class 'str'>
    print(model_name.lower())       # v-mini 2026
    print(f"모델: {model_name}")    # 모델: V-Mini 2026
    ```

<br>

### 2.5 NoneType (None)

- 초기값 미확정
- 반환값 없음
- 선택적 파라미터 기본값에 사용함
- 동일성 검사는 `==` 대신 `is` / `is not`을 사용

    ```python
    cached_result = None

    print(type(cached_result))      # <class 'NoneType'>
    print(cached_result is None)    # True
    ```

<br>

> - **실무에서 자주 헷갈리는 포인트**
>   - **타입 확인과 검사:** 디버깅 출력은 `type(x)`, 상속 관계를 포함한 안전한 검사는 `isinstance(x, int)`를 사용함
>   - **명시적 형변환:** `int("42")`는 가능하지만 `int("3.14")`는 `ValueError`를 발생시킵니다. 외부 입력은 검증 후 변환해야 함
>   - **불변성과 재바인딩:** `x = 10` 뒤 `x = 20`은 기존 `int` 객체의 변경이 아니라 이름 `x`가 새 객체를 참조하도록 재바인딩되는 것
{: .yellow-quote}

<br>

## 3. 챕터별 통합 실습

- **목적:**
    - 정격 전력·원가·수질 경도·평점·결측 마커가 섞인 R&D 필드에서 수치 연산 가능 여부 확인
    - `bool`/`None` 경계를 안전하게 구분할 수 있는지 확인

- **실습 코드:**

    ```python
    unit_cost_krw = 148000          # int
    water_hardness_ppm = 42.5       # float
    rated_power_joule_s = 1.45e3    # float (지수 표기)
    certified_kc = True             # bool
    review_score = 4                # int
    firmware_patch = None           # NoneType

    normalized_score = float(review_score)
    is_pure_float_hardness = isinstance(water_hardness_ppm, float) and not isinstance(certified_kc, int)
    print(unit_cost_krw, water_hardness_ppm, rated_power_joule_s, normalized_score, is_pure_float_hardness, firmware_patch)
    ```

- **확인 결과:**
    - `certified_kc`가 `bool`이어도 `not isinstance(..., int)` 조건으로 정수형과 분리됨을 확인
    - 지수 표기(`1.45e3`)와 `None`이 안전하게 다뤄지는지 확인