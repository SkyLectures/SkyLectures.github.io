---
layout: page
lang: kr
permalink: /kr/materials/d01-02-14_exception_intermediate
title: "예외 처리"
description: >-
    커스텀 예외 계층 설계, 예외 체이닝(raise ... from ...), 예외 그룹(ExceptionGroup / except*), 컨텍스트 매니저와 logging을 활용한 추적 가능한 실패 경계 구축 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **예외 처리 설계란?**
    - 단순히 프로그램 중단을 막는 수준을 넘어
    - **도메인 의미가 담긴 예외 타입을 설계하고, 원인 맥락(traceback)을 보존하며, 복구·재시도·격리 경계를 명확히 분리**하는 기법

- **특징**
    - **커스텀 예외 계층:**
        - `Exception`을 상속한 프로젝트 공통 기본 예외 아래 세부 오류 타입을 두어, 호출자가 필요한 수준에서만 선택적으로 포착함

    - **예외 체이닝(`from`):**
        - 저수준 오류(파싱·네트워크 등)를 도메인 예외로 변환할 때 원래 원인을 함께 남겨 디버깅 정보를 잃지 않음

    - **예외 그룹과 `except*`:**
        - 여러 배치를 한꺼번에 검증할 때 발생한 다수의 오류를 하나로 묶어 보고하고 타입별로 분리 처리함

    - **자원·오류 기록 자동화:**
        - `logging.exception()`으로 스택 트레이스를 남기고,
        - 컨텍스트 매니저(`contextlib.contextmanager`)로 예외 발생 시에도 상태 복구·정리를 보장함

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-14_exception-01.jpg">
    <span style="width: 900px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

## 2. 주요 활용 분야

- **배치 파이프라인 오류 격리:**
    - 수백 개 배치 중 일부가 파싱 실패하거나 과열 오류를 내도 전체 검증을 중단시키지 않고 오류 유형별로 집계

- **계층 간 오류 번역:**
    - 파일 I/O·형 변환 같은 하위 계층 오류를 도메인 예외(`SensorParseError`, `SafetyLimitError`)로 바꿔 상위 호출부의 분기를 단순화

- **사후 장애 분석(RCA):**
    - `raise ... from exc`와 `logging`을 결합해 "어느 배치의 어떤 원시 값 때문에 어떤 단계에서 실패했는지"를 로그에 온전히 남김

<br>

## 3. R&D 시나리오 데이터셋 구성

- 무선 핸디 진공청소기 **V-Mini 2026**의 배치 로그에 결측·문자열 오류·안전 임계치 위반이 함께 섞여 있는 상황을 기준으로 함

    ```python
    RAW_BATCH_ROWS = [
        {"batch": "B01", "voltage_raw": "25.2", "temp_raw": "41.5"},
        {"batch": "B02", "voltage_raw": "N/A",  "temp_raw": "73.4"},
        {"batch": "B03", "voltage_raw": "17.5", "temp_raw": "82.3"},
        {"batch": "B04", "voltage_raw": "24.6", "temp_raw": "ERR"},
    ]
    ```

<br>

## 4. 예외 처리 사용법과 실습 코드

### 4.1 커스텀 예외 계층 설계

- 도메인 공통 부모 예외(`VMiniError`)를 두고, 파싱 오류·안전 기준 위반 같은 하위 예외를 상속으로 세분화하는 구조
- 호출자는 세부 예외(`SensorParseError`)만 골라 복구할 수도 있고,
- 상위 계층에서는 `except VMiniError:` 한 줄로 V-Mini 도메인 예외 전체를 일괄 포착할 수도 있음

- **흐름 제어용 예외 남용 지양:**
    - `if`문으로 싸게 판별할 수 있는 정상 분기까지 예외로 처리하면 가독성과 성능이 모두 떨어짐
    - 실제 비정상·계약 위반 상황에 집중함

- **실습 코드**

    ```python
    class VMiniError(Exception):
        """V-Mini 2026 검증 도메인의 공통 기본 예외"""

    class SensorParseError(VMiniError):
        """원시 센서 문자열을 수치로 변환하지 못했을 때 발생"""

    class SafetyLimitError(VMiniError):
        """전압·온도 안전 임계치를 벗어났을 때 발생"""
        def __init__(self, batch: str, message: str) -> None:
            super().__init__(f"[{batch}] {message}")
            self.batch = batch
    ```

### 4.2 예외 체이닝(`raise ... from exc` / `from None`)

- 예외를 다른 타입으로 바꿔 다시 던질 때
    - 원래 예외(`__cause__`)를 명시적으로 연결하거나(`from exc`)
    - 불필요한 내부 오류 흔적을 숨기는(`from None`) 문법
- `except ValueError as exc:` 블록 안에서 `raise SensorParseError(...) from exc`를 쓰면,
    - 최종 오류 메시지는 도메인 친화적으로 바뀌면서도 원본 트레이스백을 함께 확인할 수 있음

- **예외 체이닝 누락 주의:**
    - 저수준 오류를 커스텀 예외로 바꿀 때 `from exc`를 빼면 원인 추적이 끊기므로 기본 습관으로 유지함

- **실습 코드**

    ```python
    def parse_reading(row: dict[str, str]) -> tuple[str, float, float]:
        batch = row["batch"]
        try:
            voltage_v = float(row["voltage_raw"])
            temp_c = float(row["temp_raw"])
        except ValueError as exc:
            raise SensorParseError(
                f"[{batch}] 센서 수치 변환 실패: {row}"
            ) from exc
        return batch, voltage_v, temp_c

    try:
        parse_reading(RAW_BATCH_ROWS[1])
    except SensorParseError as err:
        print("도메인 예외:", err)
        print("원본 원인(__cause__):", repr(err.__cause__))
    ```

### 4.3 다중 오류 수집(`ExceptionGroup`과 `except*`, Python 3.11+)

- 여러 작업을 처리하며 발생한 복수 예외를 `ExceptionGroup`으로 묶어 한 번에 발생시키고, `except*` 구문으로 타입별 부분 처리를 수행하는 기능
- 배치 검증에서 첫 번째 오류만 만나고 멈추면 나머지 배치의 불량 내역을 놓치기 쉬움
- 오류를 모아 그룹으로 올리면 파싱 오류와 안전 기준 위반을 분리해 한 번에 보고할 수 있음

- **실습 코드**

    ```python
    def validate_batch_rows(rows: list[dict[str, str]]) -> list[str]:
        passed: list[str] = []
        errors: list[Exception] = []

        for row in rows:
            try:
                batch, voltage_v, temp_c = parse_reading(row)
                if voltage_v < 18.0 or temp_c > 80.0:
                    raise SafetyLimitError(
                        batch, f"임계치 이탈 (전압 {voltage_v}V, 온도 {temp_c}C)"
                    )
            except VMiniError as exc:
                errors.append(exc)
            else:
                passed.append(batch)

        if errors:
            raise ExceptionGroup("배치 검증 중 다수 오류 발생", errors)
        return passed

    try:
        ok_batches = validate_batch_rows(RAW_BATCH_ROWS)
        print("통과:", ok_batches)
    except* SensorParseError as eg:
        print(f"파싱 오류 {len(eg.exceptions)}건:", [str(e) for e in eg.exceptions])
    except* SafetyLimitError as eg:
        print(f"안전 기준 위반 {len(eg.exceptions)}건:", [str(e) for e in eg.exceptions])
    ```

### 4.4 `logging`과 재발생(`raise`), `contextlib.suppress` 활용

- 예외를 잡았을 때 `print()` 대신 `logging`으로 원인을 기록한 뒤 그대로 다시 올리거나(`raise`),
- 무시해도 안전한 특정 예외만 `suppress()`로 명시적으로 건너뛰는 패턴
- `raise` 단독 호출은 현재 예외와 원래 스택 트레이스를 손상 없이 상위 호출자로 전달함
- `print()`는 운영 로그 수준 제어·파일 저장·시각 기록이 어렵기 때문에 `logging`을 기본으로 사용할 것을 권장함

- **재발생 시 `raise err` 대신 `raise`:**
    - `except` 블록에서 `raise err`를 쓰면 트레이스백 기준점이 바뀔 수 있음
    - 원본 호출 스택을 유지하려면 단독 `raise`를 사용함

- **실습 코드**

    ```python
    import logging
    from contextlib import suppress
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    def run_inspection(row: dict[str, str]) -> None:
        try:
            parse_reading(row)
        except SensorParseError:
            logging.exception("배치 %s 파싱 중 오류 기록", row["batch"])
            raise  # 처리 책임이 있는 상위 계층으로 원본 트레이스백 유지한 채 전달

    # 임시 파일이 없어도 문제없는 정리 작업은 suppress로 의도를 명확히 표현
    temp_lock = Path("vmini_temp.lock")
    with suppress(FileNotFoundError):
        temp_lock.unlink()
    ```

### 4.5 컨텍스트 매니저로 상태 복구·정리 보장

- `with` 블록 진입/종료 시점의 정리 동작을 `@contextmanager`와 `try ... finally`로 재사용 가능하게 캡슐화하는 패턴
- 여러 함수마다 동일한 `try ... finally` 정리 코드를 반복하는 대신 컨텍스트 매니저로 묶어 두면,
- 예외가 발생해도 자원 해제·상태 복구가 누락되지 않음

- **실습 코드**

    ```python
    from contextlib import contextmanager
    from typing import Iterator

    @contextmanager
    def test_session(batch_id: str) -> Iterator[None]:
        print(f"[{batch_id}] 테스트 세션 시작")
        try:
            yield
        except VMiniError as exc:
            print(f"[{batch_id}] 오류로 인한 중단 기록: {exc}")
            raise
        finally:
            print(f"[{batch_id}] 세션 자원 정리 완료")

    with test_session("B01"):
        print("  정상 검증 수행")
    ```
