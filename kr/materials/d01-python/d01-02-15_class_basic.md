---
layout: page
lang: kr
permalink: /kr/materials/d01-02-15_class_basic
title: "클래스"
description: >-
    데이터(속성)와 동작(메서드)을 하나로 묶어 객체(인스턴스)를 만들고 다루는 기초를 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **클래스(Class)란?**
    - 상태(데이터)와 행위(메서드)를 하나의 타입으로 묶어 둔 **설계도**
    - 설계도 자체를 실체화해 만든 개별 객체를 인스턴스(Instance)라고 부름

- **특징**
    - **상태와 동작의 결합:**
        - 배치 ID, 전압, 온도 같은 값과 합불 판정·보정 메서드를 함께 관리함

    - **인스턴스별 독립 상태:**
        - `self`를 통해 객체마다 서로 다른 측정값을 안전하게 보관함

    - **공통 규칙 공유:**
        - 클래스 변수나 메서드로 모델명·임계치 같은 공통 기준을 한곳에서 유지함

<br>

## 2. 주요 활용 분야

- **시험 대상 모델링:**
    - V-Mini 2026 배터리 팩·센서 채널을 객체로 표현해 상태 이력과 판정 결과를 함께 다룸

- **입력 검증 및 규칙 강제:**
    - 생성자(`__init__`)에서 잘못된 전압·온도 입력을 걸러 일관된 객체만 유지함

- **공통 확장(상속):**
    - 기본 시험기/팩 클래스에서 파생된 특수 모델 클래스를 만들어 중복 코드를 줄임

<br>

## 3. R&D 시나리오 데이터셋 구성

- 무선 핸디 진공청소기 **V-Mini 2026**의 배치별 검증 데이터를 클래스 실습 기준으로 구성함

```python
INITIAL_PACKS = [
    {"batch_id": "B01", "voltage_v": 25.2, "temp_c": 41.5},
    {"batch_id": "B02", "voltage_v": 21.8, "temp_c": 73.4},
    {"batch_id": "B03", "voltage_v": 17.5, "temp_c": 82.3},
    {"batch_id": "B04", "voltage_v": 24.6, "temp_c": 54.2},
]
```

<br>

## 4. 클래스 사용법과 실습 코드


<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-15_class-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>


### 4.1 클래스 정의, 생성자(`__init__`), 인스턴스 속성

- `class`로 설계도를 만들고, `__init__`에서 각 인스턴스가 가질 초기 속성(`self.속성명`)을 설정하는 구조
- `self`는 호출한 인스턴스 자신을 가리킴
- `__init__`에 대입한 값은 객체마다 독립된 네임스페이스에 저장됨

- **단순 데이터 묶음 구분:**
    - 메서드가 거의 없는 단순 레코드라면 딕셔너리·데이터클래스(`dataclass`) 쪽이 더 간결할 수 있음

- **실습 코드**

    ```python
    class BatteryPack:
        model_name = "V-Mini 2026"  # 클래스 속성(공통 기준)

        def __init__(self, batch_id: str, voltage_v: float, temp_c: float) -> None:
            if voltage_v < 0:
                raise ValueError("전압은 음수일 수 없습니다.")
            self.batch_id = batch_id
            self.voltage_v = voltage_v
            self.temp_c = temp_c

    pack_a = BatteryPack("B01", 25.2, 41.5)
    pack_b = BatteryPack("B02", 21.8, 73.4)
    print(pack_a.model_name, pack_a.batch_id, pack_b.batch_id)
    ```

### 4.2 인스턴스 메서드와 출력 표현(`__str__`)

- **인스턴스 메서드:**
    - 인스턴스 상태를 읽어 판정·갱신하는 메서드
    - 상태 변경 로직을 외부 딕셔너리 조작 대신 메서드로 감싸면 판정 기준이 한곳에 모여 유지보수가 쉬워짐
    
- **출력 표현이란?**
    - `print()`로 찍을 때 읽히는 문자열 표현(`__str__`)을 정의하는 기능
    
- **실습 코드**

    ```python
    class BatteryPack:
        model_name = "V-Mini 2026"

        def __init__(self, batch_id: str, voltage_v: float, temp_c: float) -> None:
            self.batch_id = batch_id
            self.voltage_v = voltage_v
            self.temp_c = temp_c

        def evaluate(self) -> str:
            if self.temp_c > 80.0 or self.voltage_v < 18.0:
                return "FAIL"
            if self.temp_c >= 70.0:
                return "WARN"
            return "PASS"

        def update_reading(self, voltage_v: float, temp_c: float) -> None:
            self.voltage_v = voltage_v
            self.temp_c = temp_c

        def __str__(self) -> str:
            return f"[{self.model_name} {self.batch_id}] {self.voltage_v:.1f}V, {self.temp_c:.1f}C ({self.evaluate()})"

    packs = [BatteryPack(**item) for item in INITIAL_PACKS]
    packs[2].update_reading(19.2, 68.0)
    for p in packs:
        print(p)
    ```

### 4.3 클래스 속성 vs 인스턴스 속성 구분

- **클래스 속성:**
    - 모든 인스턴스가 공유하는 속성

- **인스턴스 속성:**
    - 개별 객체만 가지는 속성

- **가변 클래스 속성 금지:**
    - 클래스 속성에 리스트·딕셔너리 같은 가변 객체를 두면 인스턴스 간 데이터가 섞일 수 있음
    - 이력·버퍼 같은 가변 상태는 클래스 바디가 아니라 반드시 `__init__` 내부에서 인스턴스별로 생성함

- **실습 코드**

    ```python
    class TestSession:
        def __init__(self, batch_id: str) -> None:
            self.batch_id = batch_id
            self.logs: list[str] = []  # 인스턴스별 독립 리스트

        def record(self, msg: str) -> None:
            self.logs.append(msg)

    s1 = TestSession("B01")
    s2 = TestSession("B02")
    s1.record("방전 시작")
    print("B01 로그:", s1.logs)
    print("B02 로그:", s2.logs)
    ```

### 4.4 기초 상속(`super()`)

- 기존 클래스의 속성과 메서드를 물려받아 새 클래스를 만들고, `super().__init__()`으로 부모 초기화를 재사용하는 구조
- 모든 세부 모델마다 코드를 복붙하기보다 공통 검증을 부모에 두고, 모델별 추가 기준만 자식에서 재정의(`override`)함
- **초기화 위임:**
    - 상속 시 `super().__init__()`을 호출해 부모 속성이 누락되지 않게 함

- **실습 코드**

    ```python
    class HighTempPack(BatteryPack):
        def __init__(self, batch_id: str, voltage_v: float, temp_c: float, max_temp_c: float = 85.0) -> None:
            super().__init__(batch_id, voltage_v, temp_c)
            self.max_temp_c = max_temp_c

        def evaluate(self) -> str:
            if self.temp_c > self.max_temp_c or self.voltage_v < 18.0:
                return "FAIL"
            if self.temp_c >= 75.0:
                return "WARN"
            return "PASS"

    special = HighTempPack("B05", 24.0, 82.0)
    print(special)
    ```

<br>

## 5. 챕터별 통합 실습

- **목적:**
    - 시리얼 단위 시제품 객체가 제품 스펙, BOM, 환경 조건, 측정 이력, 이슈, 리뷰 평점을 한곳에서 일관되게 관리하고 요약하는지 확인

- **실습 코드:**

    ```python
    class AeroBrewPrototype:
        def __init__(self, serial: str, market: str, fw: str, unit_cost_krw: int, bom: list[str]) -> None:
            self.serial = serial
            self.market = market
            self.fw = fw
            self.unit_cost_krw = unit_cost_krw
            self.bom = list(bom)
            self.temps_c: list[float] = []
            self.issues: list[str] = []
            self.reviews: list[tuple[int, str]] = []

        def record_brew(self, temp_c: float, hardness_ppm: float = 42.5) -> None:
            self.temps_c.append(temp_c)
            if temp_c > 95.5:
                self.issues.append(f"ISS-HOT({temp_c}°C)")
            if hardness_ppm > 120.0:
                self.issues.append(f"ISS-SCALE({hardness_ppm}ppm)")

        def add_review(self, score: int, comment: str) -> None:
            self.reviews.append((score, comment))

        def avg_rating(self) -> float:
            return round(sum(s for s, _ in self.reviews) / len(self.reviews), 2) if self.reviews else 0.0

        def __str__(self) -> str:
            return (
                f"[AeroBrew Pro 2026 | {self.serial} | {self.market} | {self.fw} | {self.unit_cost_krw:,}원] "
                f"측정 {len(self.temps_c)}건, 이슈 {len(self.issues)}건, 평균평점 {self.avg_rating()}"
            )

    proto = AeroBrewPrototype("ABP-2026-014", "KR-220V", "FW-1.4.2", 148000, ["HTR-01", "NTC-02", "PMP-03"])
    proto.record_brew(93.2, hardness_ppm=42.5)
    proto.record_brew(96.1, hardness_ppm=42.5)
    proto.add_review(5, "예열 빠르고 맛 균일")
    proto.add_review(3, "고온 이슈 1회 발생")
    print(proto)
    ```

- **확인 결과:**
    - 단일 `__str__` 출력만으로 제품명·시리얼·시장·펌웨어·원가·과열 이슈·평균 평점을 한눈에 파악할 수 있는지 확인