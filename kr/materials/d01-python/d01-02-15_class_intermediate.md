---
layout: page
lang: kr
permalink: /kr/materials/d01-02-15_class_intermediate
title: "클래스"
description: >-
    캡슐화(@property), 생성·클래스·정적 메서드, 매직(던더) 메서드, 데이터클래스(dataclass), 추상 클래스(ABC)를 활용해 견고한 객체지향 설계를 구현하는 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **객체지향 설계란?**
    - **불변식(Invariant) 보호, 인터페이스 강제, 파이썬다운 프로토콜 구현**을 통해 확장 가능하고 안전한 도메인 모델을 만드는 단계

- **특징**
    - **캡슐화와 검증(`@property`):**
        - 내부 속성을 직접 노출하지 않고, 읽기/쓰기 시점에 값의 범위·상태를 자동으로 검증함

    - **메서드 역할 분리:**
        - 인스턴스 상태 접근(`self`), 클래스 단위 생성/설정(`cls`, `@classmethod`), 순수 유틸리티(`@staticmethod`)를 명확히 구분함

    - **데이터 모델 프로토콜:**
        - `__repr__`, `__eq__`, `__lt__` 등 매직 메서드로 출력·비교·정렬 동작을 파이썬 내장 연산과 자연스럽게 연동함

    - **계약 기반 확장:**
        - `ABC`(추상 기본 클래스)로 하위 클래스가 반드시 구현해야 할 메서드를 강제하고, `@dataclass`로 보일러플레이트 코드를 줄임

<br>

## 2. 주요 활용 분야

- **도메인 모델 보호:**
    - 전압·온도 임계치를 객체 내부에서 검증해 비정상 상태(`voltage_v < 0` 등)가 시스템에 퍼지는 것을 원천 차단

- **다양한 데이터 소스 파싱:**
    - CSV 행, 딕셔너리, 원시 문자열 등 여러 입력 형식에서 `@classmethod` 팩토리 메서드로 일관된 객체를 생성

- **규격별 판정기 교체(다형성):**
    - 일반 팩·고온용 팩·급속충전 팩 등 서로 다른 검증 규칙을 동일한 인터페이스(`evaluate()`)로 처리

<br>

## 3. R&D 시나리오 데이터셋 구성

- 무선 핸디 진공청소기 **V-Mini 2026**의 배치 레코드와 원시 문자열 로그를 중급 클래스 실습 기준으로 사용함

    ```python
    INITIAL_PACKS = [
        {"batch_id": "B01", "voltage_v": 25.2, "temp_c": 41.5},
        {"batch_id": "B02", "voltage_v": 21.8, "temp_c": 73.4},
        {"batch_id": "B03", "voltage_v": 17.5, "temp_c": 82.3},
        {"batch_id": "B04", "voltage_v": 24.6, "temp_c": 54.2},
    ]

    RAW_CSV_LINE = "B05,24.8,61.2"
    ```

<br>

## 4. 클래스 사용법과 실습 코드


<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-15_class-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>


### 4.1 캡슐화와 `@property`로 불변식 보호

- 내부 속성을 비공개 관례(`_name`)로 감추고, `@property` 데코레이터로 속성처럼 읽고 쓰면서 검증 로직을 끼워 넣는 기법
- 일반 속성은 외부에서 `pack.voltage_v = -5.0`처럼 잘못 대입해도 막을 수 없지만, setter를 두면 생성 시점과 갱신 시점 모두 동일한 규칙을 적용할 수 있음

- **과도한 `@property` 남용 지양:**
    - 검증이나 계산 로직이 없는 단순 필드는 일반 속성이나 `@dataclass`를 쓰는 편이 간결함

- **실습 코드**

    ```python
    class SafeBatteryPack:
        def __init__(self, batch_id: str, voltage_v: float, temp_c: float) -> None:
            self.batch_id = batch_id
            self.voltage_v = voltage_v  # setter를 거쳐 초기값도 검증됨
            self.temp_c = temp_c

        @property
        def voltage_v(self) -> float:
            return self._voltage_v

        @voltage_v.setter
        def voltage_v(self, value: float) -> None:
            if value < 0:
                raise ValueError(f"전압은 음수일 수 없습니다: {value}V")
            self._voltage_v = float(value)

        @property
        def is_overheated(self) -> bool:
            """읽기 전용 계산 속성"""
            return self.temp_c > 80.0

    pack = SafeBatteryPack("B01", 25.2, 41.5)
    print("과열 여부:", pack.is_overheated)
    # pack.voltage_v = -1.0  # ValueError 발생
    ```

### 4.2 `@classmethod`와 `@staticmethod`의 역할 분리

- `@classmethod`는 클래스 자체(`cls`)를 받아 대체 생성자(팩토리)나 클래스 설정을 다룰 때 사용
- `@staticmethod`는 인스턴스·클래스 상태 없이 독립된 보조 함수를 클래스 이름 공간에 묶을 때 사용
- 팩토리 메서드를 두면 호출부가 매번 CSV 파싱 로직을 반복하지 않아도 됨
- 상속받은 자식 클래스에서 호출해도 해당 자식 클래스(`cls`)의 인스턴스를 생성해 줌

- **실습 코드**

    ```python
    class BatteryPack:
        MODEL_NAME = "V-Mini 2026"

        def __init__(self, batch_id: str, voltage_v: float, temp_c: float) -> None:
            self.batch_id = batch_id
            self.voltage_v = voltage_v
            self.temp_c = temp_c

        @classmethod
        def from_csv_line(cls, line: str) -> "BatteryPack":
            batch_id, v_str, t_str = line.strip().split(",")
            return cls(batch_id, float(v_str), float(t_str))

        @staticmethod
        def celsius_to_fahrenheit(temp_c: float) -> float:
            return round(temp_c * 9 / 5 + 32, 1)

    pack_csv = BatteryPack.from_csv_line(RAW_CSV_LINE)
    print(pack_csv.batch_id, "화씨:", BatteryPack.celsius_to_fahrenheit(pack_csv.temp_c))
    ```

### 4.3 매직 메서드(`__repr__`, `__eq__`, `__lt__`)와 비교·정렬

- 파이썬 내장 연산(`repr()`, `==`, `<`, `sorted()`)이 사용자 정의 객체를 어떻게 다룰지 지정하는 특수 메서드
- `__str__`이 사용자 안내용이라면 `__repr__`은 개발자 디버깅용(객체 재생성·식별이 가능한 표현)임
- `__eq__`와 `__lt__`를 정의하면 별도 `key=` 없이도 객체를 비교·정렬할 수 있음
- **비교 메서드 `NotImplemented` 반환:**
    - `__eq__`/`__lt__`에서 다른 타입이 들어올 때 `False` 대신 `NotImplemented`를 반환해야 파이썬이 역연산을 올바르게 시도함

- **실습 코드**

    ```python
    from functools import total_ordering

    @total_ordering
    class ComparablePack:
        def __init__(self, batch_id: str, voltage_v: float, temp_c: float) -> None:
            self.batch_id = batch_id
            self.voltage_v = voltage_v
            self.temp_c = temp_c

        def __repr__(self) -> str:
            return (
                f"ComparablePack(batch_id={self.batch_id!r}, "
                f"voltage_v={self.voltage_v}, temp_c={self.temp_c})"
            )

        def __eq__(self, other: object) -> bool:
            if not isinstance(other, ComparablePack):
                return NotImplemented
            return (self.temp_c, self.batch_id) == (other.temp_c, other.batch_id)

        def __lt__(self, other: object) -> bool:
            if not isinstance(other, ComparablePack):
                return NotImplemented
            return self.temp_c < other.temp_c

    packs = [ComparablePack(**item) for item in INITIAL_PACKS]
    for p in sorted(packs):
        print(p)
    ```

### 4.4 데이터 중심 클래스 간결화

- `@dataclass`
    - 속성 타입 어노테이션만 선언하면 `__init__`, `__repr__`, `__eq__`를 자동 생성해 주는 표준 라이브러리 데코레이터
    - `frozen=True` 옵션을 주면 불변(immutable) 객체가 되어 실수로 필드가 변경되는 것을 막고, 딕셔너리 키나 `set` 원소로도 안전하게 쓸 수 있음

- **실습 코드**

    ```python
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class PackReading:
        batch_id: str
        voltage_v: float
        temp_c: float

        def status(self) -> str:
            if self.temp_c > 80.0 or self.voltage_v < 18.0:
                return "FAIL"
            if self.temp_c >= 70.0:
                return "WARN"
            return "PASS"

    reading = PackReading("B02", 21.8, 73.4)
    print(reading, "->", reading.status())
    ```

### 4.5 추상 기본 클래스와 인터페이스 강제

- **추상 기본 클래스(`ABC`)**
    - `abc.ABC`와 `@abstractmethod`를 사용해 자식 클래스가 반드시 구현해야 할 메서드 규약을 정의하는 기법
    - 공통 판정 인터페이스만 선언해 두면, 호출부는 구체적인 팩 종류(일반형·고온형)를 몰라도 동일한 `evaluate()` 호출로 다형성을 활용할 수 있음

- **상속보다 조합 우선:**
    - 모든 기능을 상속 계층으로 깊게 엮기보다, `BaseInspector`처럼 작은 인터페이스를 주입(조합)해 결합도를 낮추는 설계가 유지보수에 유리함

- **실습 코드**

    ```python
    from abc import ABC, abstractmethod

    class BaseInspector(ABC):
        @abstractmethod
        def evaluate(self, voltage_v: float, temp_c: float) -> str:
            """합불 상태 문자열을 반환해야 함"""

    class StandardInspector(BaseInspector):
        def evaluate(self, voltage_v: float, temp_c: float) -> str:
            if temp_c > 80.0 or voltage_v < 18.0:
                return "FAIL"
            return "WARN" if temp_c >= 70.0 else "PASS"

    class HighTempInspector(BaseInspector):
        def __init__(self, max_temp_c: float = 85.0) -> None:
            self.max_temp_c = max_temp_c

        def evaluate(self, voltage_v: float, temp_c: float) -> str:
            if temp_c > self.max_temp_c or voltage_v < 18.0:
                return "FAIL"
            return "WARN" if temp_c >= 75.0 else "PASS"

    inspectors: list[BaseInspector] = [StandardInspector(), HighTempInspector()]
    for ins in inspectors:
        print(ins.__class__.__name__, "->", ins.evaluate(24.0, 82.0))
    ```