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


## 1. 정의와 핵심 특징

- **모듈(Module)이란?**
    - 단일 `.py` 파일을 넘어 **공개 API 경계(`__all__`), 임포트 탐색 경로(`sys.path`·`importlib`), 초기화 순서 제어**까지 고려해 설계하는 재사용 단위임
    - 단순 코드 분리를 넘어, 하위 모듈의 내부 구현을 감추고 의존성 방향을 단방향으로 유지하기 위해 사용함

- **특징**
    - **명시적 공개 표면:**
        - `__all__`과 선행 언더스코어 관례(`_helper`)로 외부에 노출할 심볼을 통제함

    - **이름 공간과 로딩 캐시:**
        - `sys.modules`에 모듈 객체가 캐시되므로 한 프로세스 내 반복 임포트 비용이 낮고 상태 공유를 의식해야 함

    - **탐색 경로와 격리:**
        - `PYTHONPATH`/가상환경/패키지 루트에 따라 해석 순서가 달라지므로 `python -m` 실행과 상대·절대 임포트 규칙을 분리함

<br>

## 2. 주요 활용 분야

- **도메인 설정·스키마 고정:**
    - 임계치·상태 코드·기본 스키마를 한 모듈에 두고, 변이 가능한 컬렉션은 복사/불변 구조로 보호

- **검증·변환 파이프라인 모듈화:**
    - 파싱, 임계치 판정, 단위 보정을 독립 모듈로 나누어 단위 테스트와 교체를 쉽게 함

- **진입점·패키지 오케스트레이션:**
    - `main.py`는 조립만 담당하고, 패키지 `__init__.py`로 사용자에게 필요한 진입점만 선별 노출

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-12_module-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

## 3. R&D 시나리오 파일 구성

- 무선 핸디 진공청소기 **V-Mini 2026** 배치 검증을 패키지 계층으로 확장해, 설정·판정·센서 보정·공개 API를 분리함

    ```text
    vmini_2026/
    ├── __init__.py         # 공개 API(__all__) 및 패키지 버전 노출
    ├── limits.py           # 안전 기준치·불변 튜플·샘플 로그
    ├── checks.py           # 판정 함수·예외 경계·내부 헬퍼
    └── sensors/
        ├── __init__.py
        └── thermal.py      # 온도 보정 및 이상치 필터링
    ```

## 4. 모듈 사용법과 실습 코드

### 4.1 기준치 모듈과 불변성 유지(`limits.py`)

- 모듈 수준 상수는 `Final`과 `tuple`로 의도를 드러내고, 실수로 덮어쓰기 쉬운 기준 목록은 불변 형태로 둡니다.
- 테스트나 호출부가 샘플 데이터를 직접 mutate해 다른 모듈에 영향을 주는 부작용을 줄입니다.

- **실습 코드**

    ```python
    # limits.py
    from typing import Final

    VOLTAGE_MIN_V: Final[float] = 18.0
    TEMP_WARN_C: Final[float] = 70.0
    TEMP_LIMIT_C: Final[float] = 80.0
    VALID_STATUSES: Final[tuple[str, ...]] = ("PASS", "WARN", "FAIL")

    SAMPLE_BATCH_LOGS: Final[tuple[dict[str, float | str], ...]] = (
        {"batch": "B01", "voltage_v": 25.2, "temp_c": 41.5},
        {"batch": "B02", "voltage_v": 21.8, "temp_c": 73.4},
        {"batch": "B03", "voltage_v": 17.5, "temp_c": 82.3},
        {"batch": "B04", "voltage_v": 24.6, "temp_c": 54.2},
    )
    ```


### 4.2 공개 API 제어와 내부 헬퍼 분리

- `__all__`을 지정해 `from vmini_2026.checks import *`나 문서화·리팩터링 시 공개 대상을 명확히 합니다.
- 검증 보조 함수는 `_` 접두사로 숨기고, 패키지 내부에서는 명시적 상대 임포트(`.limits`)를 사용합니다.

- **실습 코드**

    ```python
    # checks.py
    from .limits import TEMP_LIMIT_C, TEMP_WARN_C, VOLTAGE_MIN_V

    __all__ = ["classify_batch", "summarize_statuses"]

    def _is_valid_reading(voltage_v: float, temp_c: float) -> bool:
        return voltage_v >= 0.0 and temp_c > -273.15

    def classify_batch(voltage_v: float, temp_c: float) -> str:
        if not _is_valid_reading(voltage_v, temp_c):
            raise ValueError(f"비정상 센서 값: voltage={voltage_v}, temp={temp_c}")
        if temp_c > TEMP_LIMIT_C or voltage_v < VOLTAGE_MIN_V:
            return "FAIL"
        if temp_c >= TEMP_WARN_C:
            return "WARN"
        return "PASS"

    def summarize_statuses(records: list[dict[str, float | str]]) -> dict[str, int]:
        counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for rec in records:
            status = classify_batch(float(rec["voltage_v"]), float(rec["temp_c"]))
            counts[status] += 1
        return counts
    ```


### 4.3 패키지 실행, 임포트 훅·재로딩 제어

- 스크립트 직접 실행(`python main.py`) 대신 패키지 루트 기준 `python -m`을 쓰면 `sys.path[0]` 혼란과 상대 임포트 오류를 피할 수 있음
- 설정 파일이나 플러그인 모듈을 런타임에 갱신해야 할 때만 `importlib.reload()`를 제한적으로 사용함
- 표준 라이브러리 이름 충돌(`math.py`, `random.py`)은 물론, 프로젝트 내 `logging.py`/`json.py` 같은 그림자(shadowing) 파일도 피할 것

- **실습 코드**

    ```python
    # main.py (패키지 외부 진입점 예시)
    import importlib
    from vmini_2026 import checks, limits
    from vmini_2026.sensors.thermal import compensate_temp_c

    def main() -> None:
        importlib.reload(limits)  # 개발 중 기준치 변경 반영 시에만 사용
        rows = [
            {
                "batch": rec["batch"],
                "voltage_v": rec["voltage_v"],
                "temp_c": compensate_temp_c(float(rec["temp_c"]), offset_c=0.5),
            }
            for rec in limits.SAMPLE_BATCH_LOGS
        ]
        summary = checks.summarize_statuses(rows)
        print("배치 집계:", summary)

    if __name__ == "__main__":
        main()
    ```


### 4.4 순환 참조 차단과 지연 임포트

- 최상위 import 그래프는 DAG(비순환 방향 그래프)를 유지하는 것이 원칙
- 불가피하게 타입 힌트만 교차해야 할 때는 `TYPE_CHECKING` 블록을 사용
    - 런타임 순환이 생기면 공통 모듈 분리 또는 함수 내부 지연 임포트로 끊어줌

- **실습 코드**

    ```python
    # sensors/thermal.py
    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        from ..checks import classify_batch  # 순환 방지용 타입 힌트 전용

    def compensate_temp_c(raw_temp_c: float, offset_c: float = 0.0) -> float:
        return round(raw_temp_c + offset_c, 2)
    ```


<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-12_module-02.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

## 5. 모듈·클래스·패키지의 구분

- **단위 간 결합도**와 패키지 경계(`__init__.py`)를 기준으로 역할을 나눔
- **클래스(상태 불변식 캡슐화) → 모듈(공개 API·헬퍼 경계) → 패키지(하위 도메인·배포 단위)**


<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-12_module-03.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>


- **한눈에 보는 비교**

    | 구분   | 물리적·문법적 형태        | 담는 내용                 | 설계 포인트                          | V-Mini 2026 예시                            |
    | :----- | :------------------------ | :------------------------ | :----------------------------------- | :------------------------------------------ |
    | 클래스 | 코드 안의 설계도(`class`) | 상태(속성) + 동작(메서드) | 검증·불변식 보호와 다형성 인터페이스 | BatteryPack (전압·온도 상태와 판정 메서드)  |
    | 모듈   | 단일 `.py` 파일           | 함수, 클래스, 상수 모음   | `__all__`, `_` 내부 분리, 캐시 주의  | checks.py (classify_batch 함수들)           |
    | 패키지 | 폴더(하위 폴더·모듈 포함) | 여러 모듈과 하위 패키지   | `python -m` 실행, 상대 임포트 계층   | vmini_2026/ (limits.py, sensors/thermal.py) |

<br>

- **실무에서 헷갈리기 쉬운 포인트**
    - **`__init__.py`의 역할:**
        - 하위 모듈을 무작정 전부 re-export하면 순환 참조가 늘어나므로, **자주 쓰는 핵심 심볼만 선별**해 노출함

    - **상대 임포트 vs 절대 임포트:**
        - 패키지 내부는 `from .limits import ...`, 외부 호출부는 `from vmini_2026.checks import ...`로 통일함

    - **동적 상태 공유 주의:**
        - 모듈 전역에 가변 객체(`dict`, `list`)를 두고 여러 스레드·테스트에서 동시에 수정하면 테스트 간 오염이 발생함

<br>

```text
vmini_2026/                  # 패키지 루트
├── __init__.py              # __all__ = ["classify_batch", "summarize_statuses"]
├── limits.py                # Final 상수·불변 튜플
├── checks.py                # 공개 판정 API + _is_valid_reading
└── sensors/
    ├── __init__.py
    └── thermal.py           # TYPE_CHECKING 활용 및 보정 함수
```