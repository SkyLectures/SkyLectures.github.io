---
layout: page
lang: kr
permalink: /kr/materials/d01-02-16_integrated-practicum
title: "파이썬 기초 통합 실습"
description: >-
    파이썬 기초 통합 실습
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


# Track A

> - **시나리오명:**
>   - <span style="color: #C33">**차세대 스마트 소형 가전(무선 핸디 진공청소기 'V-Mini 2026') R&D 검증 데이터 분석**</span>
> - **배경:**
>   - R&D 팀이 양산 직전 시제품(Rev.A / Rev.B) 10개 로트에 대해 **배터리 방전 시간, 흡입력(Pa), 소음(dB), 모터 온도(℃), 합격 여부**를 수집함
> - **학습자 역할:**
>   - 제품 개발·품질 검증 지원 담당
> - **실습 목표:**
>   1. 기초자료형·리스트·튜플·딕셔너리·집합으로 **규격 상수, 시료 목록, 시험 항목 메타데이터, 불량 코드 중복 제거**를 처리
>   2. NumPy로 **배열 연산·이상치/규격 마스킹·통계 요약**을 수행
>   3. Pandas로 **로트별·리비전별 집계, 결측치 점검, 최종 출시 판정표**를 생성
{: .yellow-quote}

- **데이터 규모:**
    - 결정적 난수(`seed=2026`)로 생성하는 **1,200건**의 배치 검증 로그
        - 결측·문자열 오류·임계치 이탈·중복/비정상 태그 포함
- **구성 방식:**
    - 한 파일에 몰아넣지 않고 모듈·파일 단위로 나누되,
    - 앞 파트의 산출물이 다음 파트로 이어지도록 설계

<br>

## 전체 파일 배치 구조

```text
vmini_2026_lab/
├── config.py          # Part 1: 상수·기준치·튜플/집합 정의 (변수, 기본 자료형, 튜플, 집합)
├── generator.py       # Part 2: 1,200건 로그 생성 및 문자열 정제 (문자열, 리스트, 반복문, 컴프리헨션)
├── validators.py      # Part 3: 파싱·판정·집계 함수 (함수, 조건문, 예외 처리)
├── models.py          # Part 4: 배터리 팩 도메인 모델 (클래스, 속성/메서드)
├── io_pipeline.py     # Part 5: CSV/요약 파일 입출력 (파일 다루기, pathlib, with)
└── main.py            # Part 6: 통합 실행 진입점 (모듈 조립, 최종 집계)
```

<br>

## 1. 기준치·상수·컬렉션 정의

- 값의 처리와 변수, 기본 자료형(`float`, `int`, `bool`, `str`), 불변 기준(`tuple`), 중복 없는 태그 집합(`set`)을 한곳에 고정함

    ```python
    # config.py
    from typing import Final

    MODEL_NAME: Final[str] = "V-Mini 2026"
    RANDOM_SEED: Final[int] = 2026
    TARGET_RECORD_COUNT: Final[int] = 1200

    VOLTAGE_MIN_V: Final[float] = 18.0
    TEMP_WARN_C: Final[float] = 70.0
    TEMP_LIMIT_C: Final[float] = 80.0

    # 변경되면 안 되는 기준 튜플
    STATUS_ORDER: tuple[str, ...] = ("PASS", "WARN", "FAIL", "ERROR")
    VALID_MODES: tuple[str, ...] = ("ECO", "STD", "TURBO")

    # 결측/오류 판별용 집합
    INVALID_TOKENS: set[str] = {"", "NA", "N/A", "ERR", "NULL", "NONE"}
    CRITICAL_FLAGS: set[str] = {"OVERHEAT", "UNDER_VOLT", "SENSOR_FAULT"}
    ```

- **핵심 요약:**
    - 변하지 않는 기준값은 `tuple`·`Final` 상수로 두고,
    - 소속 검사가 잦은 토큰/플래그는 `set`으로 분리해 이후 모든 모듈의 기준을 단일화함

<br>

## 2. 로그 생성 및 문자열·리스트·컴프리헨션

- `random.Random(RANDOM_SEED)`로 재현 가능한 1,200건의 원시 레코드 생성
- 문자열 정규화(`strip`, `upper`, `replace`)와 리스트 컴프리헨션으로 기본 필터링을 수행함

    ```python
    # generator.py
    import random
    from config import INVALID_TOKENS, RANDOM_SEED, TARGET_RECORD_COUNT, VALID_MODES

    def generate_raw_records(count: int = TARGET_RECORD_COUNT, seed: int = RANDOM_SEED) -> list[dict[str, str]]:
        rng = random.Random(seed)
        records: list[dict[str, str]] = []

        for idx in range(1, count + 1):
            batch_id = f"B{(idx - 1) // 10 + 1:03d}"   # 120개 배치 x 10건 = 1,200건
            serial = f" vm-2026-{idx:04d} "
            mode = VALID_MODES[idx % len(VALID_MODES)]

            # 약 92% 정상 수치, 나머지는 결측/오류 문자열 주입
            roll = rng.random()
            if roll < 0.03:
                voltage_raw = rng.choice(["N/A", "ERR", ""])
            elif roll < 0.09:
                voltage_raw = f"{rng.uniform(15.5, 17.9):.2f}"
            else:
                voltage_raw = f"{rng.uniform(18.5, 25.6):.2f}"

            roll_t = rng.random()
            if roll_t < 0.03:
                temp_raw = rng.choice(["NULL", "ERR", "N/A"])
            elif roll_t < 0.14:
                temp_raw = f"{rng.uniform(70.0, 79.9):.1f}"
            elif roll_t < 0.20:
                temp_raw = f"{rng.uniform(80.5, 91.0):.1f}"
            else:
                temp_raw = f"{rng.uniform(35.0, 69.5):.1f}"

            records.append({
                "seq": str(idx),
                "batch_id": batch_id,
                "serial": serial,
                "mode": mode,
                "voltage_raw": voltage_raw,
                "temp_raw": temp_raw,
            })

        return records

    def normalize_record_strings(records: list[dict[str, str]]) -> list[dict[str, str]]:
        normalized: list[dict[str, str]] = []
        for rec in records:
            cleaned = {
                "seq": rec["seq"].strip(),
                "batch_id": rec["batch_id"].strip().upper(),
                "serial": rec["serial"].strip().upper(),
                "mode": rec["mode"].strip().upper(),
                "voltage_raw": rec["voltage_raw"].strip().upper(),
                "temp_raw": rec["temp_raw"].strip().upper(),
            }
            normalized.append(cleaned)
        return normalized

    def filter_turbo_serials(records: list[dict[str, str]]) -> list[str]:
        return [
            r["serial"]
            for r in records
            if r["mode"] == "TURBO" and r["voltage_raw"] not in INVALID_TOKENS
        ]
    ```

- **핵심 요약:**
    - 시드 고정 난수로 테스트 재현성을 확보
    - 문자열 정리(`strip`/`upper`)와 리스트 컴프리헨션으로 후속 파싱 대상의 형식을 균일하게 맞춤

<br>

## 3. 파싱·조건 판정·예외 처리 함수

- 문자열 수치를 안전하게 변환
- `try-except`로 결측·오류를 격리
- `if-elif-else` 조건문과 딕셔너리 집계를 수행함

    ```python
    # validators.py
    from config import INVALID_TOKENS, TEMP_LIMIT_C, TEMP_WARN_C, VOLTAGE_MIN_V

    class SensorParseError(ValueError):
        """센서 원시 값을 부동소수점으로 변환할 수 없을 때 발생"""

    def parse_sensor_value(raw: str, field_name: str) -> float:
        token = raw.strip().upper()
        if token in INVALID_TOKENS:
            raise SensorParseError(f"{field_name} 결측/오류 토큰: {raw!r}")
        try:
            value = float(token)
        except ValueError as exc:
            raise SensorParseError(f"{field_name} 변환 실패: {raw!r}") from exc
        return value

    def classify_reading(voltage_v: float, temp_c: float) -> tuple[str, list[str]]:
        flags: list[str] = []
        if voltage_v < VOLTAGE_MIN_V:
            flags.append("UNDER_VOLT")
        if temp_c > TEMP_LIMIT_C:
            flags.append("OVERHEAT")

        if flags:
            return "FAIL", flags
        if temp_c >= TEMP_WARN_C:
            return "WARN", ["TEMP_WARN"]
        return "PASS", []

    def parse_and_classify_all(records: list[dict[str, str]]) -> tuple[list[dict[str, object]], dict[str, int]]:
        results: list[dict[str, object]] = []
        counts: dict[str, int] = {"PASS": 0, "WARN": 0, "FAIL": 0, "ERROR": 0}

        for rec in records:
            try:
                voltage_v = parse_sensor_value(rec["voltage_raw"], "voltage_v")
                temp_c = parse_sensor_value(rec["temp_raw"], "temp_c")
                status, flags = classify_reading(voltage_v, temp_c)
                error_msg = ""
            except SensorParseError as exc:
                voltage_v = 0.0
                temp_c = 0.0
                status = "ERROR"
                flags = ["SENSOR_FAULT"]
                error_msg = str(exc)

            counts[status] += 1
            results.append({
                "seq": int(rec["seq"]),
                "batch_id": rec["batch_id"],
                "serial": rec["serial"],
                "mode": rec["mode"],
                "voltage_v": round(voltage_v, 2),
                "temp_c": round(temp_c, 1),
                "status": status,
                "flags": "|".join(flags),
                "error_msg": error_msg,
            })

        return results, counts
    ```

- **핵심 요약:**
    - 구체적 예외(`SensorParseError`)로 불량 행을 격리해 1,200건 전체가 중단되지 않게 함
    - `classify_reading`이 `(상태, 플래그)` 튜플을 반환하도록 책임을 분리함

<br>

## 4. 배터리 팩 도메인 모델

- 정제된 레코드를 객체로 감싸 인스턴스 속성·메서드·`__str__` 제공
- 집계 헬퍼 제공

    ```python
    # models.py
    from dataclasses import dataclass
    from config import MODEL_NAME

    @dataclass
    class BatteryReading:
        seq: int
        batch_id: str
        serial: str
        mode: str
        voltage_v: float
        temp_c: float
        status: str
        flags: str
        error_msg: str = ""

        @classmethod
        def from_dict(cls, row: dict[str, object]) -> "BatteryReading":
            return cls(
                seq=int(row["seq"]),
                batch_id=str(row["batch_id"]),
                serial=str(row["serial"]),
                mode=str(row["mode"]),
                voltage_v=float(row["voltage_v"]),
                temp_c=float(row["temp_c"]),
                status=str(row["status"]),
                flags=str(row["flags"]),
                error_msg=str(row["error_msg"]),
            )

        def to_csv_row(self) -> dict[str, object]:
            return {
                "seq": self.seq,
                "batch_id": self.batch_id,
                "serial": self.serial,
                "mode": self.mode,
                "voltage_v": self.voltage_v,
                "temp_c": self.temp_c,
                "status": self.status,
                "flags": self.flags,
                "error_msg": self.error_msg,
            }

        def __str__(self) -> str:
            return f"[{MODEL_NAME} #{self.seq:04d} {self.batch_id}] {self.status} ({self.voltage_v}V, {self.temp_c}C)"
    ```

- **핵심 요약:**
    - 딕셔너리 키 오타를 줄이기 위해 `BatteryReading` 데이터클래스로 스키마를 고정
    - `from_dict`/`to_csv_row`로 입출력 경계 변환을 한 곳에 모음

<br>

## 5. CSV 저장 및 요약 리포트 입출력

- `pathlib.Path`와 `with` 컨텍스트 매니저로 정제된 1,200건 CSV와 요약 리포트(`summary.txt`)를 안전하게 기록함

    ```python
    # io_pipeline.py
    import csv
    from pathlib import Path
    from config import MODEL_NAME, STATUS_ORDER
    from models import BatteryReading

    FIELDNAMES = [
        "seq",
        "batch_id",
        "serial",
        "mode",
        "voltage_v",
        "temp_c",
        "status",
        "flags",
        "error_msg",
    ]

    def save_readings_csv(path: Path, readings: list[BatteryReading]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            for item in readings:
                writer.writerow(item.to_csv_row())

    def save_summary_report(path: Path, counts: dict[str, int], total: int, turbo_count: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"{MODEL_NAME} 검증 요약 리포트",
            "=" * 36,
            f"총 레코드 수: {total}",
            f"TURBO 유효 시리얼 수: {turbo_count}",
            "-" * 36,
        ]
        for status in STATUS_ORDER:
            cnt = counts.get(status, 0)
            ratio = (cnt / total * 100.0) if total else 0.0
            lines.append(f"{status:<6}: {cnt:4d}건 ({ratio:5.1f}%)")

        with path.open("w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    ```

- **핵심 요약:**
    - `mkdir(parents=True, exist_ok=True)`, `encoding="utf-8"`, `newline=""`, `with` 블록을 조합해 경로 누락·인코딩 깨짐·개행 충돌을 예방

<br>

## 6. 통합 실행 진입점

- 앞선 모듈을 순서대로 연결해 1,200건 생성 → 정제 → 판정 → 객체화 → 파일 저장까지 한 번에 검증함

    ```python
    # main.py
    from pathlib import Path
    from config import TARGET_RECORD_COUNT
    from generator import filter_turbo_serials, generate_raw_records, normalize_record_strings
    from io_pipeline import save_readings_csv, save_summary_report
    from models import BatteryReading
    from validators import parse_and_classify_all

    def main() -> None:
        raw_records = generate_raw_records(count=TARGET_RECORD_COUNT)
        clean_records = normalize_record_strings(raw_records)
        turbo_serials = filter_turbo_serials(clean_records)

        classified_rows, counts = parse_and_classify_all(clean_records)
        readings = [BatteryReading.from_dict(row) for row in classified_rows]

        out_dir = Path("artifacts")
        csv_path = out_dir / "vmini_2026_batches.csv"
        report_path = out_dir / "summary.txt"

        save_readings_csv(csv_path, readings)
        save_summary_report(report_path, counts, total=len(readings), turbo_count=len(turbo_serials))

        print("샘플 출력:", readings[0])
        print("집계 결과:", counts)
        print("저장 완료:", csv_path, report_path)

    if __name__ == "__main__":
        main()
    ```

- **핵심 요약:**
    - `main.py`는 계산 세부사항을 숨기고 파이프라인 순서만 드러냄
    - `if __name__ == "__main__":` 가드로 재사용성을 지킴

> **V-Mini 2026** 통합 파이프라인에 배치별 평균 전압·최고 온도·상태 집계(`summarize_by_batch`)를 추가함<br>
> `ERROR` 행은 수치 평균 계산에서 제외해 왜곡을 막음

<br>

## 7. 배치별 집계 모델·함수

- `models.py` 확장
- `BatteryReading` 리스트를 받아 `batch_id` 기준으로 건수, 정상(`PASS`/`WARN`/`FAIL`) 전압 평균, 최고 온도, 상태별 카운트를 묶어 냄

    ```python
    # models.py (기존 BatteryReading 아래에 추가)
    from collections import defaultdict
    from dataclasses import dataclass
    from config import MODEL_NAME

    @dataclass
    class BatchSummary:
        batch_id: str
        total_count: int
        valid_count: int
        error_count: int
        avg_voltage_v: float
        max_temp_c: float
        pass_count: int
        warn_count: int
        fail_count: int

    def summarize_by_batch(readings: list[BatteryReading]) -> list[BatchSummary]:
        grouped: dict[str, list[BatteryReading]] = defaultdict(list)
        for item in readings:
            grouped[item.batch_id].append(item)

        summaries: list[BatchSummary] = []
        for batch_id in sorted(grouped.keys()):
            items = grouped[batch_id]
            valid_items = [r for r in items if r.status != "ERROR"]
            error_count = len(items) - len(valid_items)

            avg_voltage = (
                round(sum(r.voltage_v for r in valid_items) / len(valid_items), 2)
                if valid_items
                else 0.0
            )
            max_temp = max((r.temp_c for r in valid_items), default=0.0)

            summaries.append(
                BatchSummary(
                    batch_id=batch_id,
                    total_count=len(items),
                    valid_count=len(valid_items),
                    error_count=error_count,
                    avg_voltage_v=avg_voltage,
                    max_temp_c=max_temp,
                    pass_count=sum(1 for r in items if r.status == "PASS"),
                    warn_count=sum(1 for r in items if r.status == "WARN"),
                    fail_count=sum(1 for r in items if r.status == "FAIL"),
                )
            )

        return summaries
    ```

- **핵심 요약:**
    - 결측·파싱 실패(`ERROR`)를 평균/최대 온도 계산에서 분리해 `0.0V`로 인한 왜곡을 차단
    - `defaultdict`와 컴프리헨션으로 배치 단위 집계를 간결하게 처리함

<br>

## 8. 배치 요약 CSV 저장

- `io_pipeline.py` 확장
- 배치별 집계 결과를 별도 CSV(`batch_summary.csv`)로 내보내 후속 엑셀/판다스/DuckDB 등의 검토에 바로 쓸 수 있게 함

    ```python
    # io_pipeline.py (기존 함수 아래에 추가)
    from models import BatchSummary

    SUMMARY_FIELDNAMES = [
        "batch_id",
        "total_count",
        "valid_count",
        "error_count",
        "avg_voltage_v",
        "max_temp_c",
        "pass_count",
        "warn_count",
        "fail_count",
    ]

    def save_batch_summary_csv(path: Path, summaries: list[BatchSummary]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
            writer.writeheader()
            for s in summaries:
                writer.writerow({
                    "batch_id": s.batch_id,
                    "total_count": s.total_count,
                    "valid_count": s.valid_count,
                    "error_count": s.error_count,
                    "avg_voltage_v": s.avg_voltage_v,
                    "max_temp_c": s.max_temp_c,
                    "pass_count": s.pass_count,
                    "warn_count": s.warn_count,
                    "fail_count": s.fail_count,
                })
    ```

- **핵심 요약:**
    - 원시 레코드 로그와 배치 집계 리포트를 분리 저장함
    - 재검증 시 원본 이력을 훼손하지 않고 요약 지표만 갱신할 수 있음

<br>

## 9. 실행 흐름 반영

- `main.py` 확장
- `main()` 끝에 `summarize_by_batch()` 호출과 `batch_summary.csv` 저장, 최고 온도 기준 상위 3개 배치 출력을 붙임

    ```python
    # main.py (save_summary_report 호출 직후에 추가)
    from io_pipeline import save_batch_summary_csv
    from models import summarize_by_batch

        batch_summaries = summarize_by_batch(readings)
        batch_csv_path = out_dir / "batch_summary.csv"
        save_batch_summary_csv(batch_csv_path, batch_summaries)

        top_hot = sorted(batch_summaries, key=lambda s: s.max_temp_c, reverse=True)[:3]
        print("최고 온도 상위 3개 배치:", [(s.batch_id, s.max_temp_c, s.fail_count) for s in top_hot])
        print("배치 요약 저장 완료:", batch_csv_path)
    ```

- **핵심 요약:**
    - `sorted(..., key=..., reverse=True)[:3]`로 이상 징후 배치를 즉시 선별함
    - 집계 규칙을 `models.py`에 남겨 `main.py`는 오케스트레이션만 담당함

<div class="insert-image" style="text-align: center; width: 1000px;">
    <br><img style="width: 713px;" src="/assets/images/sites/aida_bar_01.png"><br>
</div>

# Track B

> - **시나리오명:**
>   - <span style="color: #C33">**AeroBrew Pro 2026** (스마트 드립 커피머신 R&D)</span><br><br>
> - **배경:**
>   - AeroBrew Pro 2026은 국내 220V 가정용 시장(KR-220V, 펌웨어 FW-1.4.2, 목표 원가 148,000원)을 겨냥해 개발 중인 스마트 드립 커피머신임
>   - 시제품 단계에서는 목표 추출 온도(93.0°C)와 추출 속도 면에서 긍정적인 평가를 받았음
>   - 양산 이관 직전 시험에서 열 계통(HTR-01)의 온도 편차, 유압 계통(PMP-03, VLV-04)의 소음·누수 의심, 수질 경도 차이, 결측·오류 로그 혼입이 보고됨
>   - 우리는 제품 마스터·규격, BOM, 시험 환경, 측정값, 이슈 기록, 베타 리뷰를 한 흐름으로 연결해 출하 승인 전 데이터 기반 품질 게이트를 점검해야 함<br><br>
> - **학습자 역할:** AeroBrew Pro 2026 R&D 품질·데이터 엔지니어
>   - 설계 기준(정격 전압·전력, 목표 온도, 원가 상한)과 현장·시험실 데이터의 정합성 검증
>   - 결측·문자열 오류·단위 불일치가 포함된 로그를 격리해 집계 왜곡과 오판정 차단
>   - 부품·환경·이슈·리뷰 신호를 종합해 PASS / REVIEW / CRITICAL 판정 및 출하 보류 근거 정리<br><br>
> - **실습 목표:**
>   - **도메인 문맥 연결:** 단순 문법 예제를 넘어 제품 스펙·원가·인증·환경 메타데이터가 품질 판정에 미치는 영향을 이해함
>   - **데이터 무결성 확보:** 문자열 정규화, 타입 가드, 예외 격리, CSV/JSON 왕복 저장으로 원본 손실과 결측 오염을 방지함
>   - **단계별 역량 내재화:** 16개 챕터의 통합 실습을 통해 변수·자료형·컬렉션·제어문·함수·모듈·파일·예외·클래스를 실무 파이프라인 단위로 조합함
>   - **의사결정 산출물 도출:** 재현 가능한 판정 로그와 요약 지표를 만들어 설계 개선 및 양산 승인 회의의 근거로 활용함<br><br>
> - **데이터셋 구성**
>
>   | 데이터 영역    | 컬럼/필드명                                                            | 타입              | 설명 및 R&D 맥락                                                                |
>   | :------------- | :--------------------------------------------------------------------- | :---------------- | :------------------------------------------------------------------------------ |
>   | 제품 마스터    | product_id, model_name, category,<br>target_market, fw_version            | str               | 제품 식별자, 모델명(AeroBrew Pro 2026),<br>품목군(스마트 드립 커피머신),<br>대상 전압권(KR-220V), 펌웨어 버전(FW-1.4.2) |
>   | 설계 기준/원가 | rated_voltage_v, rated_power_w,<br>target_temp_c, unit_cost_krw, supplier | float/int/str     | 정격 전압·전력, 목표 추출 온도(93.0°C),<br>단가(원), 공급사 코드                   |
>   | 부품 목록(BOM) | part_code, part_name, subsystem,<br>qty_per_unit                          | str/int           | 부품 코드(HTR-01 등), 부품명,<br>계통(THERMAL, HYDRAULIC, CONTROL), 대당 소요 수량 |
>   | 시험 환경      | ambient_temp_c, humidity_pct,<br>water_hardness_ppm, test_rig             | float/str         | 시험실 온도·습도, 급수 경도, 지그 ID                                            |
>   | 시험 측정값    | run_id, serial, brew_temp_c,<br>flow_ml_s, power_w, brew_time_s           | str/float         | 회차, 시리얼, 추출 온도, 유량, 소비 전력, 추출 시간                             |
>   | 이슈 기록      | issue_id, severity, status, root_cause_area                            | str               | 결함 ID(ISS-01~), 심각도(LOW/MED/HIGH/CRIT),<br>처리 상태, 원인 영역               |
>   | 제품 리뷰      | review_score, review_comment, tags,<br>verified_buyer                     | int/str/list/bool | 평점(1~5), 코멘트, 태그, 실사용 여부                                            |
{: .yellow-quote}

- **데이터 규모:**
    - 결정적 난수(`seed=2026`)로 생성하는 **1,200건**의 배치 검증 로그
        - 결측·문자열 오류·임계치 이탈·중복/비정상 태그 포함
- **구성 방식:**
    - 한 파일에 몰아넣지 않고 모듈·파일 단위로 나누되,
    - 앞 파트의 산출물이 다음 파트로 이어지도록 설계

<br>

## 전체 파일 배치 구조

```text
rd_labs/
└── aerobrew_2026_lab/       # 트랙 B 단독 실행 모듈
    ├── config.py
    ├── generator.py
    ├── validators.py
    ├── models.py
    ├── io_pipeline.py
    └── main.py
```

<br>

## 1. 제품 마스터·BOM·기준치 정의

- 트랙 B 전체가 공유할 제품 정체성(`AeroBrew Pro 2026`, `KR-220V`, `FW-1.4.2`, 목표 원가 `148,000원`), BOM 카탈로그, 온도·유량·수질 경도 기준치, 결측 토큰 집합을 한곳에 고정함

    ```python
    # config.py
    from typing import Final

    PRODUCT_MASTER: dict[str, object] = {
        "product_id": "ABP-2026",
        "model_name": "AeroBrew Pro 2026",
        "category": "스마트 드립 커피머신",
        "target_market": "KR-220V",
        "fw_version": "FW-1.4.2",
        "unit_cost_krw": 148000,
        "target_temp_c": 93.0,
        "temp_tolerance_c": 2.5,
        "flow_min_ml_s": 3.5,
        "hardness_max_ppm": 120.0,
    }

    BOM_CATALOG: tuple[tuple[str, str, str, int], ...] = (
        ("HTR-01", "히터 코일", "THERMAL", 34000),
        ("NTC-02", "NTC 온도 센서", "THERMAL", 6500),
        ("PMP-03", "유량 펌프", "HYDRAULIC", 19000),
        ("VLV-04", "솔레노이드 밸브", "HYDRAULIC", 9500),
        ("PCB-05", "제어 보드", "CONTROL", 28000),
    )

    RANDOM_SEED: Final[int] = 2026
    RECORD_COUNT: Final[int] = 1200
    INVALID_TOKENS: set[str] = {"", "NA", "N/A", "ERR", "NULL", "NONE"}
    GRADE_ORDER: tuple[str, ...] = ("PASS", "REVIEW", "CRITICAL", "ERROR")
    ```

- **핵심 요약:**
    - 제품 스펙·원가·임계치를 `dict`/`tuple`/`set`으로 단일화해 이후 모듈에서 기준값이 어긋나지 않도록 함

<br>

## 2. 시험·리뷰 데이터 생성

- 재현 가능한 난수(`seed=2026`)로 BOM 부품별 1,200건의 추출 온도·유량·수질 경도·리뷰 평점·이슈 ID를 생성해 검증 입력을 준비함

    ```python
    # generator.py
    import random
    from config import BOM_CATALOG, PRODUCT_MASTER, RANDOM_SEED, RECORD_COUNT

    def generate_trials(
        count: int = RECORD_COUNT,
        seed: int = RANDOM_SEED,
    ) -> list[dict[str, object]]:
        rng = random.Random(seed)
        part_codes = [item[0] for item in BOM_CATALOG]
        rows: list[dict[str, object]] = []

        for seq in range(1, count + 1):
            part_code = part_codes[seq % len(part_codes)]
            r_temp = rng.random()
            r_score = rng.random()

            brew_temp: float | str = (
                rng.choice(["N/A", "ERR"])
                if r_temp < 0.03
                else round(rng.uniform(88.0, 97.2), 1)
            )
            flow_ml_s = round(rng.uniform(3.1, 4.5), 2)
            hardness_ppm = round(rng.uniform(35.0, 135.0), 1)
            score = 2 if r_score < 0.12 else rng.choice([3, 4, 5])

            if isinstance(brew_temp, str):
                issue_id = "ISS-04"
            elif brew_temp > 95.5:
                issue_id = "ISS-01"
            elif flow_ml_s < 3.5:
                issue_id = "ISS-02"
            else:
                issue_id = "NONE"

            rows.append({
                "seq": seq,
                "model_name": PRODUCT_MASTER["model_name"],
                "target_market": PRODUCT_MASTER["target_market"],
                "fw_version": PRODUCT_MASTER["fw_version"],
                "part_code": part_code,
                "brew_temp_c": brew_temp,
                "flow_ml_s": flow_ml_s,
                "hardness_ppm": hardness_ppm,
                "review_score": score,
                "issue_id": issue_id,
            })

        return rows
    ```

- **핵심 요약:**
    - 결측(`N/A`, `ERR`), 과열·저유량·경도 초과, 저평점 리뷰가 섞인 1,200건의 시뮬레이션 레코드를 생성함

<br>

## 3. 파싱·출하 게이트 판정·로그 이슈 추출

- 원시 온도를 안전하게 실수로 변환하고
- 기준치 대비 `PASS`/`REVIEW`/`CRITICAL`/`ERROR`를 판정한 뒤,
- 외부 `rig_01.log`에서 `ISS-xx` 이슈 코드를 중복 없이 추출함

    ```python
    # validators.py
    import re
    from pathlib import Path
    from config import INVALID_TOKENS, PRODUCT_MASTER

    class BrewParseError(ValueError):
        """센서 온도 값을 수치로 변환하지 못했을 때 발생"""

    def parse_temp(raw: object) -> float:
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        token = str(raw).strip().upper()
        if token in INVALID_TOKENS:
            raise BrewParseError(f"온도 결측/오류: {raw!r}")
        try:
            return float(token)
        except ValueError as exc:
            raise BrewParseError(f"온도 변환 실패: {raw!r}") from exc

    def evaluate_row(row: dict[str, object]) -> tuple[str, float | None, str]:
        target = float(PRODUCT_MASTER["target_temp_c"])
        tol = float(PRODUCT_MASTER["temp_tolerance_c"])
        flow_min = float(PRODUCT_MASTER["flow_min_ml_s"])
        hard_max = float(PRODUCT_MASTER["hardness_max_ppm"])

        try:
            temp_c = parse_temp(row["brew_temp_c"])
        except BrewParseError as exc:
            return "ERROR", None, str(exc)

        flow = float(row["flow_ml_s"])          # type: ignore[arg-type]
        hardness = float(row["hardness_ppm"])  # type: ignore[arg-type]
        score = int(row["review_score"])       # type: ignore[arg-type]

        if abs(temp_c - target) > tol or temp_c > 96.0:
            return "CRITICAL", temp_c, "TEMP_OUT_OF_SPEC"
        if flow < flow_min or hardness > hard_max or score <= 2:
            return "REVIEW", temp_c, "QUALITY_WATCH"
        return "PASS", temp_c, ""

    def extract_issue_codes_from_log(log_path: Path) -> list[str]:
        if not log_path.exists():
            return []
        found: list[str] = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if "MSG=" not in line:
                continue
            msg = line.split("MSG=", 1)[1]
            for code in re.findall(r"\bISS-\d+\b", msg):
                if code not in found:
                    found.append(code)
        return found
    ```

- **핵심 요약:**
    - 커스텀 예외로 결측 행을 격리함
    - 다중 품질 조건과 정규식 기반 로그 이슈 수집 로직을 분리함

<br>

## 4. 시험 레코드 모델

- 검증이 끝난 딕셔너리 행을 고정 스키마의 `BrewTrialRecord` 데이터클래스로 감싸 후속 CSV/JSON 직렬화 경계를 명확히 함

    ```python
    # models.py
    from dataclasses import dataclass

    @dataclass
    class BrewTrialRecord:
        seq: int
        part_code: str
        grade: str
        brew_temp_c: float | None
        flow_ml_s: float
        hardness_ppm: float
        review_score: int
        issue_id: str
        note: str
    ```

- **핵심 요약:**
    - 필드명과 타입을 `BrewTrialRecord`로 고정해 저장 단계에서의 키 오타를 예방함

<br>

## 5. CSV·JSON 산출물 저장

- 1,200건 판정 결과를 UTF-8 CSV(`aerobrew_trials.csv`)로 내보냄
- 제품 마스터·BOM 수·등급 집계·로그 이슈 코드를 담은 스냅샷 JSON(`aerobrew_snapshot.json`)을 생성함

    ```python
    # io_pipeline.py
    import csv
    import json
    from dataclasses import asdict
    from pathlib import Path
    from config import BOM_CATALOG, GRADE_ORDER, PRODUCT_MASTER
    from models import BrewTrialRecord

    def save_aerobrew_outputs(
        out_dir: Path,
        records: list[BrewTrialRecord],
        log_issues: list[str],
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "aerobrew_trials.csv"
        json_path = out_dir / "aerobrew_snapshot.json"

        rows = [asdict(r) for r in records]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        snapshot = {
            "product": PRODUCT_MASTER,
            "bom_count": len(BOM_CATALOG),
            "log_issue_codes": log_issues,
            "trial_count": len(records),
            "grades": {
                g: sum(1 for r in records if r.grade == g)
                for g in GRADE_ORDER
            },
        }
        json_path.write_text(
            json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    ```

- **핵심 요약:**
    - `newline=""` CSV 기록과 `ensure_ascii=False` JSON 스냅샷 저장을 한 함수로 묶어 산출물 포맷을 일관되게 유지함

<br>

## 6. 단독 실행 진입점

- `aerobrew_2026_lab/` 폴더 안에서 바로 실행해 생성 → 판정 → 로그 이슈 추출 → CSV/JSON 저장까지 수행
- 로그 파일 탐색 경로를 스크립트 위치 기준으로 안전하게 해석함

    ```python
    # main.py
    from pathlib import Path
    from config import GRADE_ORDER, RECORD_COUNT
    from generator import generate_trials
    from io_pipeline import save_aerobrew_outputs
    from models import BrewTrialRecord
    from validators import evaluate_row, extract_issue_codes_from_log

    def resolve_rig_log_path() -> Path:
        candidates = [
            Path.cwd() / "AeroBrew" / "FW-1.4.2" / "rig_01.log",
            Path(__file__).resolve().parent.parent / "AeroBrew" / "FW-1.4.2" / "rig_01.log",
        ]
        for path in candidates:
            if path.exists():
                return path
        return candidates[0]

    def main() -> None:
        raw_rows = generate_trials(RECORD_COUNT)
        records = [
            BrewTrialRecord(
                seq=int(r["seq"]),                  # type: ignore[arg-type]
                part_code=str(r["part_code"]),
                grade=(res := evaluate_row(r))[0],
                brew_temp_c=res[1],
                flow_ml_s=float(r["flow_ml_s"]),    # type: ignore[arg-type]
                hardness_ppm=float(r["hardness_ppm"]),  # type: ignore[arg-type]
                review_score=int(r["review_score"]),    # type: ignore[arg-type]
                issue_id=str(r["issue_id"]),
                note=res[2],
            )
            for r in raw_rows
        ]

        log_path = resolve_rig_log_path()
        log_issues = extract_issue_codes_from_log(log_path)

        out_dir = Path(__file__).resolve().parent / "artifacts"
        save_aerobrew_outputs(out_dir, records, log_issues)

        grades = {g: sum(1 for x in records if x.grade == g) for g in GRADE_ORDER}
        print("[AeroBrew Pro 2026] 완료:", grades, "| 로그 이슈:", log_issues)

    if __name__ == "__main__":
        main()
    ```

- **핵심 요약:**
    - `python main.py`(폴더 이동 후)로 독립 실행
    - 산출물은 `aerobrew_2026_lab/artifacts/`에 격리 저장