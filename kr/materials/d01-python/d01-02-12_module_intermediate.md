---
layout: page
lang: kr
permalink: /kr/materials/d01-02-12_module_intermediate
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


**모듈**은 관련 함수와 변수를 파일 단위로 나누어 불러오고, 이름 충돌 없이 재사용하는 방법을 학습합니다.

입문자~초급자 눈높이에 맞춰 메타클래스·`importlib`·바이트코드 조작 같은 내부/고급 주제는 덜어내고, **V-Mini 2026** 배터리·온도 검증 시나리오로 바로 따라 할 수 있게 구성했습니다.

---

## 1. 정의와 핵심 특징

* **모듈(Module)이란?**
* 파이썬 코드(`.py` 파일)를 하나의 재사용 단위로 묶어 둔 것임
* 한 파일에 모든 코드를 몰아넣지 않고, 역할별로 나누어 관리하기 위해 사용함


* **특징**
* **재사용성:** 같은 검사·변환 로직을 여러 스크립트에서 복사 없이 호출할 수 있음
* **이름 공간 분리:** 파일마다 별도의 이름 공간을 가지므로 다른 파일의 같은 이름 변수·함수와 충돌을 줄일 수 있음
* **표준 라이브러리 활용:** `math`, `statistics`, `pathlib`처럼 파이썬이 기본 제공하는 모듈을 바로 가져다 쓸 수 있음


<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-12_module-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>


---

## 2. 주요 활용 분야

* **기준치·상수 관리:** 전압 하한, 온도 경고/한계값 같은 설정을 한 파일에 모아 일관되게 참조
* **검증 로직 분리:** 배치 온도 판정, 단위 변환 함수를 별도 모듈로 떼어내 테스트와 수정이 쉬워짐
* **리포트·실행 스크립트 구성:** 진입점 파일(`main.py`)에서는 흐름만 읽히도록 조립

---

## 3. R&D 시나리오 파일 구성

무선 핸디 진공청소기 **V-Mini 2026** 배치 검증 실습을 위해 아래와 같이 파일을 나눕니다.

```text
vmini_2026/
├── limits.py       # 안전 기준치·샘플 로그 상수
├── checks.py       # 온도·전압 판정 함수
└── main.py         # 모듈을 불러와 검증 결과를 출력하는 실행 파일

```

---

## 4. 모듈 사용법과 실습 코드

### 4.1 기준치 모듈 만들기(`limits.py`)

* **정의:** 여러 파일이 함께 쓸 상수와 기본 데이터를 모아 둔 모듈
* **이론:** 임계치를 한 곳에서 관리하면 기준이 바뀔 때 `limits.py`만 수정하면 되므로 실수가 줄어듦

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

* **정의:** 입력값을 받아 합불·경고 상태를 돌려주는 함수들을 담은 모듈
* **이론:** 모듈 내부에서 필요한 기준치를 가져오거나 인자로 받아, 계산 책임을 실행 파일과 분리함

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

* **정의:** 다른 모듈의 전체 이름 공간(`import`) 또는 특정 항목(`from ... import ...`)을 현재 파일로 가져오는 구문
* **이론:** 어떤 모듈에서 온 기능인지 출처를 분명히 남기려면 `import checks`나 별칭(`as`)을 쓰는 습관이 안전함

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

* **정의:** 파일이 직접 실행될 때만 동작할 코드를 감싸는 관용구
* **이론:** 다른 파일에서 `import`할 때 그 파일의 최상위 실행 코드가 원치 않게 돌지 않도록 막아 줌

---

## 5. 실무 주의점 (요약)

* **순환 참조 주의:** 두 모듈이 서로를 최상위에서 `import`하지 않도록 구조를 단순화함(아래 참고 그림처럼 `module_a.py`와 `module_b.py`가 서로를 직접 물고 있으면 import 순서 오류가 날 수 있음)
* **와일드카드 임포트 자제:** `from checks import *`는 어떤 이름이 어디서 왔는지 흐리므로 피함
* **파일명 충돌 회피:** `math.py`, `random.py`처럼 표준 라이브러리와 같은 이름으로 모듈 파일을 만들지 않음







**모듈**은 관련 함수와 변수를 파일 단위로 나누어 불러오고, 이름 충돌 없이 재사용하는 방법을 학습합니다.

입문자~초급자 눈높이에 맞춰 메타클래스·`importlib`·바이트코드 조작 같은 내부/고급 주제는 덜어내고, **V-Mini 2026** 배터리·온도 검증 시나리오로 바로 따라 할 수 있게 구성했습니다.

---

## 1. 정의와 핵심 특징

* **모듈(Module)이란?**
* 파이썬 코드(`.py` 파일)를 하나의 재사용 단위로 묶어 둔 것임
* 한 파일에 모든 코드를 몰아넣지 않고, 역할별로 나누어 관리하기 위해 사용함


* **특징**
* **재사용성:** 같은 검사·변환 로직을 여러 스크립트에서 복사 없이 호출할 수 있음
* **이름 공간 분리:** 파일마다 별도의 이름 공간을 가지므로 다른 파일의 같은 이름 변수·함수와 충돌을 줄일 수 있음
* **표준 라이브러리 활용:** `math`, `statistics`, `pathlib`처럼 파이썬이 기본 제공하는 모듈을 바로 가져다 쓸 수 있음



---

## 2. 주요 활용 분야

* **기준치·상수 관리:** 전압 하한, 온도 경고/한계값 같은 설정을 한 파일에 모아 일관되게 참조
* **검증 로직 분리:** 배치 온도 판정, 단위 변환 함수를 별도 모듈로 떼어내 테스트와 수정이 쉬워짐
* **리포트·실행 스크립트 구성:** 진입점 파일(`main.py`)에서는 흐름만 읽히도록 조립

---

## 3. R&D 시나리오 파일 구성

무선 핸디 진공청소기 **V-Mini 2026** 배치 검증 실습을 위해 아래와 같이 파일을 나눕니다.

```text
vmini_2026/
├── limits.py       # 안전 기준치·샘플 로그 상수
├── checks.py       # 온도·전압 판정 함수
└── main.py         # 모듈을 불러와 검증 결과를 출력하는 실행 파일

```

---

## 4. 모듈 사용법과 실습 코드

### 4.1 기준치 모듈 만들기(`limits.py`)

* **정의:** 여러 파일이 함께 쓸 상수와 기본 데이터를 모아 둔 모듈
* **이론:** 임계치를 한 곳에서 관리하면 기준이 바뀔 때 `limits.py`만 수정하면 되므로 실수가 줄어듦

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

* **정의:** 입력값을 받아 합불·경고 상태를 돌려주는 함수들을 담은 모듈
* **이론:** 모듈 내부에서 필요한 기준치를 가져오거나 인자로 받아, 계산 책임을 실행 파일과 분리함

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

* **정의:** 다른 모듈의 전체 이름 공간(`import`) 또는 특정 항목(`from ... import ...`)을 현재 파일로 가져오는 구문
* **이론:** 어떤 모듈에서 온 기능인지 출처를 분명히 남기려면 `import checks`나 별칭(`as`)을 쓰는 습관이 안전함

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

* **정의:** 파일이 직접 실행될 때만 동작할 코드를 감싸는 관용구
* **이론:** 다른 파일에서 `import`할 때 그 파일의 최상위 실행 코드가 원치 않게 돌지 않도록 막아 줌

---

## 5. 실무 주의점 (요약)

* **순환 참조 주의:** 두 모듈이 서로를 최상위에서 `import`하지 않도록 구조를 단순화함(아래 참고 그림처럼 `module_a.py`와 `module_b.py`가 서로를 직접 물고 있으면 import 순서 오류가 날 수 있음)
* **와일드카드 임포트 자제:** `from checks import *`는 어떤 이름이 어디서 왔는지 흐리므로 피함
* **파일명 충돌 회피:** `math.py`, `random.py`처럼 표준 라이브러리와 같은 이름으로 모듈 파일을 만들지 않음