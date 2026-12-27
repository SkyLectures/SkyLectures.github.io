---
layout: page
lang: kr
permalink: /kr/materials/d01-02-12_module_basic
title: "모듈"
description: >-
    관련 함수와 변수를 파일 단위로 나누어 불러오고, 이름 충돌 없이 재사용하는 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **모듈(Module)이란?**
    - 파이썬 코드(`.py` 파일)를 하나의 재사용 단위로 묶어 둔 것임
    - 한 파일에 모든 코드를 몰아넣지 않고, 역할별로 나누어 관리하기 위해 사용함

- **특징**
    - **재사용성:**
        - 같은 검사·변환 로직을 여러 스크립트에서 복사 없이 호출할 수 있음

    - **이름 공간 분리:**
        - 파일마다 별도의 이름 공간을 가지므로 다른 파일의 같은 이름 변수·함수와 충돌을 줄일 수 있음

    - **표준 라이브러리 활용:**
        - `math`, `statistics`, `pathlib`처럼 파이썬이 기본 제공하는 모듈을 바로 가져다 쓸 수 있음

<br>

## 2. 주요 활용 분야

- **기준치·상수 관리:**
    - 전압 하한, 온도 경고/한계값 같은 설정을 한 파일에 모아 일관되게 참조

- **검증 로직 분리:**
    - 배치 온도 판정, 단위 변환 함수를 별도 모듈로 떼어내 테스트와 수정이 쉬워짐

- **리포트·실행 스크립트 구성:**
    - 진입점 파일(`main.py`)에서는 흐름만 읽히도록 조립

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-12_module-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

## 3. R&D 시나리오 파일 구성

- 무선 핸디 진공청소기 **V-Mini 2026** 배치 검증 실습을 위해 아래와 같이 파일을 나눔

```text
vmini_2026/
├── limits.py       # 안전 기준치·샘플 로그 상수
├── checks.py       # 온도·전압 판정 함수
└── main.py         # 모듈을 불러와 검증 결과를 출력하는 실행 파일
```

<br>

## 4. 모듈 사용법과 실습 코드

### 4.1 기준치 모듈 만들기(`limits.py`)

- 여러 파일이 함께 쓸 상수와 기본 데이터를 모아 둔 모듈
- 임계치를 한 곳에서 관리하면 기준이 바뀔 때 `limits.py`만 수정하면 되므로 실수가 줄어듦

- **실습 코드**

    ```python
    # limits.py
    VOLTAGE_MIN_V = 18.0
    TEMP_WARN_C = 70.0
    TEMP_LIMIT_C = 80.0

    BATCH_LOGS = [
        {"batch": "B01", "voltage_v": 25.2, "temp_c": 41.5},
        {"batch": "B02", "voltage_v": 21.8, "temp_c": 73.4},
        {"batch": "B03", "voltage_v": 17.5, "temp_c": 82.3},
        {"batch": "B04", "voltage_v": 24.6, "temp_c": 54.2},
    ]
    ```

### 4.2 판정 함수 모듈 만들기(`checks.py`)

- 입력값을 받아 합불·경고 상태를 돌려주는 함수들을 담은 모듈
- 모듈 내부에서 필요한 기준치를 가져오거나 인자로 받아, 계산 책임을 실행 파일과 분리함

- **실습 코드**

    ```python
    # checks.py
    from limits import TEMP_LIMIT_C, TEMP_WARN_C, VOLTAGE_MIN_V

    def classify_batch(voltage_v: float, temp_c: float) -> str:
        if temp_c > TEMP_LIMIT_C or voltage_v < VOLTAGE_MIN_V:
            return "FAIL"
        if temp_c >= TEMP_WARN_C:
            return "WARN"
        return "PASS"
    ```

### 4.3 `import`와 `from ... import ...`로 불러오기(`main.py`)

- 다른 모듈의 전체 이름 공간(`import`) 또는 특정 항목(`from ... import ...`)을 현재 파일로 가져오는 구문
- 어떤 모듈에서 온 기능인지 출처를 분명히 남기려면 `import checks`나 별칭(`as`)을 쓰는 습관이 안전함
- `from checks import *`는 어떤 이름이 어디서 왔는지 흐리므로 피함
- **파일명 충돌 회피:**
    - `math.py`, `random.py`처럼 표준 라이브러리와 같은 이름으로 모듈 파일을 만들지 않음

- **실습 코드**

    ```python
    # main.py
    import checks
    from limits import BATCH_LOGS

    def main() -> None:
        for rec in BATCH_LOGS:
            status = checks.classify_batch(rec["voltage_v"], rec["temp_c"])
            print(f"{rec['batch']}: {status} (전압 {rec['voltage_v']}V, 온도 {rec['temp_c']}C)")

    if __name__ == "__main__":
        main()
    ```

### 4.4 `if __name__ == "__main__":` 가드 이해하기

- 파일이 직접 실행될 때만 동작할 코드를 감싸는 관용구
- 다른 파일에서 `import`할 때 그 파일의 최상위 실행 코드가 원치 않게 돌지 않도록 막아 줌
- 두 모듈이 서로를 최상위에서 `import`하지 않도록 구조를 단순화함
    - 아래 참고 그림처럼 `module_a.py`와 `module_b.py`가 서로를 직접 물고 있으면 import 순서 오류가 날 수 있음

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-12_module-02.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

## 5. 모듈·클래스·패키지의 구분

- 모듈·클래스·패키지는 모두 "코드를 묶는 단위"이지만, **묶는 크기와 목적**이 다름
    -  **클래스(데이터+동작 설계도) → 모듈(`.py` 파일) → 패키지(폴더 단위 묶음)** 순으로 커짐

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-12_module-03.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

- **한눈에 보는 비교**

    | 구분   | 물리적·문법적 형태        | 담는 내용                 | 주된 역할                            | V-Mini 2026 예시                            |
    | :----- | :------------------------ | :------------------------ | :----------------------------------- | :------------------------------------------ |
    | 클래스 | 코드 안의 설계도(`class`) | 상태(속성) + 동작(메서드) | 같은 규칙을 가진 객체(인스턴스) 생성 | BatteryPack (전압·온도 상태와 판정 메서드)  |
    | 모듈   | 단일 `.py` 파일           | 함수, 클래스, 상수 모음   | 파일 단위 재사용과 이름 공간 분리    | checks.py (classify_batch 함수들)           |
    | 패키지 | 폴더(하위 폴더·모듈 포함) | 여러 모듈과 하위 패키지   | 관련 모듈들을 계층적으로 배포·관리   | vmini_2026/ (limits.py, checks.py, sensors) |

<br>

- **각 단위의 핵심 차이**
    - **클래스(Class):**
        - 파일 안에 들어가는 **설계도**
        - `BatteryPack("B01", 25.2, 41.5)`처럼 찍어 낸 인스턴스마다 각자의 데이터를 가짐

    - **모듈(Module):**
        - 파일 하나(`.py`)가 곧 모듈
        - 한 파일에 클래스 여러 개와 함수를 둘 수 있음
        - `import checks`처럼 불러옴

    - **패키지(Package):**
        - 관련 모듈들을 **폴더로 묶은 단위**
        - 점(`.`) 표기법으로 `from vmini_2026.checks import classify_batch`처럼 경로를 나눠 부를 수 있음

<br>

- **실무에서 헷갈리기 쉬운 포인트**
    - **클래스 없이도 모듈은 가능:**
        - 작은 실습이나 스크립트는 클래스 없이 함수만 모아 둔 모듈(`checks.py`)로도 충분함

    - **폴더가 곧 패키지:**
        - 파이썬 3에서는 폴더 구조만으로도 패키지로 인식되지만,
        - 패키지 초기화나 공개 API를 명시하고 싶을 때 `__init__.py`를 둠

    - **라이브러리와의 관계:**
        - 외부에 배포·설치하는 패키지 묶음(예: `numpy`, `pandas`)을 실무에서 넓게 라이브러리·프레임워크라고 부르기도 함

        ```text
        vmini_2026/              # 패키지 (폴더)
        ├── __init__.py
        ├── limits.py            # 모듈 (상수·샘플 데이터)
        ├── checks.py            # 모듈 (판정 함수 + BatteryPack 클래스)
        └── sensors/             # 하위 패키지
            └── thermal.py       # 모듈 (온도 보정 함수)
        ```

<br>

## 6. 챕터별 통합 실습

- **목적:**
    - 제품 사양·판정 함수를 독립 모듈 단위로 분리했을 때, 직접 실행 시 자가 점검이 수행되고 외부 임포트 시 부작용이 없는지 확인

- **실습 코드:**

    ```python
    # aerobrew_spec_check.py (독립 모듈 예시)
    PRODUCT_SPEC = {
        "model": "AeroBrew Pro 2026",
        "fw": "FW-1.4.2",
        "target_temp_c": 93.0,
    }

    def check_voltage_band(voltage_v: float, market: str = "KR-220V") -> bool:
        if market == "KR-220V":
            return 198.0 <= voltage_v <= 242.0
        return False

    def main() -> None:
        print("모듈 검증:", PRODUCT_SPEC, "| 220V 적합:", check_voltage_band(221.4))

    if __name__ == "__main__":
        main()
    ```

- **확인 결과:**
    - `PRODUCT_SPEC`과 `check_voltage_band`가 재사용 가능하게 노출되는지 확인
    - 단독 실행 시에만 `main()` 로그가 출력되는지 확인