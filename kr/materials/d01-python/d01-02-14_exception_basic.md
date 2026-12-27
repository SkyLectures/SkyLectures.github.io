---
layout: page
lang: kr
permalink: /kr/materials/d01-02-14_exception_basic
title: "예외 처리"
description: >-
    실행 중 만나는 오류를 try-except로 잡아 프로그램이 멈추지 않고 안내·복구하며, 필요한 마무리 동작까지 안전하게 수행하는 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **예외 처리(Exception Handling)란?**
    - 문법적으로는 멀쩡하지만 실행 도중 발생하는 비정상 상황(0으로 나누기, 잘못된 형 변환, 키/파일 누락 등)을 감지해 흐름을 제어하는 장치임
    - 모든 오류를 `if`문으로 미리 막기 어려운 외부 입력·파일·통신 환경에서 **프로그램 전체 중단을 막고 원인을 남기기 위해** 사용함

- **특징**
    - **역할 분리:**
        - 정상 실행 로직(`try`), 오류 대응(`except`), 정상 완료 시 후속 처리(`else`), 성공/실패 무관 정리(`finally`)를 구분함

    - **구체적 포착:**
        - 광범위한 예외를 한 번에 잡기보다 예상되는 오류 타입(`ValueError`, `ZeroDivisionError` 등)을 지정해 처리함

    - **명시적 발생(`raise`):**
        - 잘못된 입력이나 계약 위반을 조기에 드러내 조용한 오판을 방지함

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-14_exception-01.jpg">
    <span style="width: 900px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>


## 2. 주요 활용 분야

- **계측 로그 파싱:**
    - 문자열 센서 값(`"N/A"`, `""`, `"ERR"`)을 숫자로 바꿀 때 일부 행만 건너뛰고 전체 배치를 살림

- **연산 안전장치:**
    - 0으로 나누기나 결측 데이터로 인한 평균·비율 계산 중단 방지

- **자원 정리 보장:**
    - 파일·장치 핸들 닫기나 상태 플래그 복구를 예외 발생 여부와 무관하게 수행

<br>

## 3. R&D 시나리오 데이터셋 구성

- 무선 핸디 진공청소기 **V-Mini 2026**의 원시 배치 레코드에는 결측·문자열 오류가 섞여 있다고 가정함

```python
RAW_BATCH_ROWS = [
    {"batch": "B01", "voltage_raw": "25.2", "temp_raw": "41.5", "samples": 10},
    {"batch": "B02", "voltage_raw": "N/A",  "temp_raw": "73.4", "samples": 10},
    {"batch": "B03", "voltage_raw": "17.5", "temp_raw": "82.3", "samples": 0},
    {"batch": "B04", "voltage_raw": "24.6", "temp_raw": "54.2", "samples": 8},
]
```

<br>

## 4. 예외 처리 사용법과 실습 코드

### 4.1 기본 try / except 와 구체적 예외 지정

- 오류가 날 수 있는 코드를 `try`에 두고, 지정한 예외 타입만 골라 처리하는 기본 구문
- 먼저 `ValueError`·`KeyError`처럼 대상 타입을 좁혀 잡도록 함
- **빈 `except:` 금지:**
    - 어떤 예외가 났는지 모른 채 `except:`로 덮어쓰면 오타(`NameError`)나 논리 버그까지 숨게 됨
    - 버그 은폐를 막기 위해 구체적 예외 타입(`ValueError`, `ZeroDivisionError` 등)을 명시함

- **실습 코드:**

    ```python
    def parse_float(value: str, field_name: str) -> float:
        try:
            return float(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{field_name} 변환 실패({value!r}): {exc}")

    for row in RAW_BATCH_ROWS:
        try:
            v = parse_float(row["voltage_raw"], "voltage_v")
            print(f"{row['batch']}: 전압 {v:.1f}V")
        except ValueError as err:
            print(f"{row['batch']}: 건너뜀 -> {err}")
    ```

### 4.2 다중 except 분기(예외 타입별 대응)

- 발생하는 오류 종류에 따라 복구 메시지나 기본값 정책을 다르게 주는 구조
- 여러 `except` 블록이 있을 때는 위에서부터 먼저 일치하는 블록 하나만 실행됨
- 구체적인 예외를 먼저 두고 상위 예외를 뒤에 두도록 함

- **실습 코드:**

    ```python
    def calc_avg_voltage(total_v: float, samples: int) -> float:
        try:
            return total_v / samples
        except ZeroDivisionError:
            print("샘플 수가 0이라 평균을 0.0으로 처리합니다.")
            return 0.0
        except TypeError:
            print("숫자 형식이 맞지 않아 평균을 0.0으로 처리합니다.")
            return 0.0

    print("B03 평균:", calc_avg_voltage(175.0, RAW_BATCH_ROWS[2]["samples"]))
    ```

### 4.3 else와 finally 블록 활용

- **블록의 종류**
    - `else`: 예외가 없을 때만 실행되는 후속 블록
    - `finally`: 예외 발생 여부와 관계없이 항상 실행되는 정리 블록

- **범위 최소화:**
    - `try` 블록은 예외가 날 수 있는 최소 구간에만 두고, 정상 후속 로직은 `else`로 분리함
    - `try` 안에 너무 많은 코드를 넣지 않고, 파싱이 성공했을 때만 후속 검증을 `else`에 두면 원인 추적이 쉬워짐

- **실습 코드:**

    ```python
    valid_count = 0

    for row in RAW_BATCH_ROWS:
        try:
            voltage_v = float(row["voltage_raw"])
            temp_c = float(row["temp_raw"])
        except ValueError:
            status = "PARSE_ERROR"
        else:
            status = "FAIL" if (voltage_v < 18.0 or temp_c > 80.0) else "PASS"
            valid_count += 1
        finally:
            pass  # 파일·세션 등 자원 해제 위치(예: handle.close())

        print(f"{row['batch']}: {status}")

    print("정상 파싱 건수:", valid_count)
    ```

### 4.4 `raise`로 잘못된 값 조기 차단

- 문법·타입 오류가 아니더라도 도메인 규칙에 어긋날 때 **의도적으로 예외를 발생시키는 구문**
- 음수 전압이나 비정상 샘플 수처럼 "계속 진행하면 잘못된 리포트가 나오는 상태"는 조기에 `ValueError`를 올려 호출자가 인지하게 함

- **무음 실패 경계:**
    - 로그를 남기지 않고 무시하면 원인 파악이 어려움
    - 건너뛸 때는 반드시 사유를 기록하거나 `raise`로 알림

- **실습 코드:**

    ```python
    def validate_voltage(voltage_v: float) -> None:
        if voltage_v < 0:
            raise ValueError(f"전압은 음수일 수 없습니다: {voltage_v}V")

    validate_voltage(25.2)
    ```


## 5. 실무 주의점 (요약)

- (4.1~4.2절)
(4.3절)
(4.1, 4.4절)

<br>

## 6. 챕터별 통합 실습

- **목적:**
    - 리뷰·센서 로그에 키 누락이나 `"N/A"` 값이 섞여 있을 때 전체 배치를 멈추지 않고 불량 건을 격리하면서 원인 예외를 남기는지 확인

- **실습 코드:**

    ```python
    class BrewLogError(ValueError):
        """AeroBrew 로그 파싱 예외"""

    def parse_trial_record(rec: dict[str, object]) -> tuple[str, str, float, int]:
        try:
            model = str(rec["model"])
            part = str(rec["part_code"])
            temp_c = float(rec["brew_temp_c"])  # type: ignore[arg-type]
            score = int(rec["review_score"])     # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError) as exc:
            raise BrewLogError(f"레코드 파싱 실패: {rec}") from exc
        return model, part, temp_c, score

    samples = [
        {"model": "AeroBrew Pro 2026", "part_code": "HTR-01", "brew_temp_c": 93.1, "review_score": 5},
        {"model": "AeroBrew Pro 2026", "part_code": "PMP-03", "brew_temp_c": "N/A", "review_score": 2},
    ]

    accepted, quarantined = [], []
    for item in samples:
        try:
            parsed = parse_trial_record(item)
        except BrewLogError as err:
            quarantined.append(str(err))
        else:
            accepted.append(parsed)
        finally:
            pass

    print("정상:", len(accepted), "| 격리:", quarantined)
    ```

- **확인 결과:**
    - `"N/A"`가 포함된 레코드가 격리 목록으로 분리되고 정상 1건만 반영되어 후속 집계 오염이 차단되는지 확인