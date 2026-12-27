---
layout: page
lang: kr
permalink: /kr/materials/d01-02-17_json-file-handling
title: "JSON 파일 다루기"
description: >-
    JSON 파일의 구조화된 설정·로그·시험 데이터를 파이썬 객체와 주고받으며, 직렬화·역직렬화·스키마 검증·안전한 저장 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **JSON(JavaScript Object Notation)이란?**
    - 키-값 쌍과 배열을 기반으로 한 경량 텍스트 데이터 교환 포맷으로, 설정 파일·REST API 응답·로그 스냅샷에 널리 쓰임
    - 파이썬의 `dict`, `list`, `str`, `int`/`float`, `bool`, `None`(`null`)과 자연스럽게 대응함

- **특징**
    - **언어 중립성:**
        - 파이썬 외 다른 언어·도구·웹 서비스와 동일한 스키마로 데이터를 주고받음

    - **계층 표현력:**
        - 메타데이터(`schema_version`, `model`), 기준치(`thresholds`), 레코드 배열(`records`)을 한 문서에 담을 수 있음

    - **타입 경계 주의:**
        - `tuple`은 `list`로, `set`은 JSON 미지원(변환 필요), `dict` 키는 문자열로 직렬화됨
        - `NaN`/`Infinity`는 표준 JSON 엄격성 관점에서 피해야 함

<br>

## 2. 주요 활용 분야

- **시험 규격·임계치 관리:**
    - V-Mini 2026 모델별 전압 하한, 경고·과열 온도, 모드별 샘플 수 기준을 버전 관리

- **배치 검증 결과 교환:**
    - 1,200건 규모의 검증 레코드와 요약 통계를 단일 JSON 아티팩트로 저장해 후속 분석 도구로 전달

- **오류 격리 및 재처리 큐:**
    - 파싱 실패·결측 레코드를 원본 사유와 함께 별도 JSON으로 남겨 재검증 입력으로 활용

<br>

## 3. R&D 시나리오 파일 구성

- 독립 실습용 디렉터리(`vmini_json_lab/`)를 기준으로 샘플 JSON 생성기, 읽기·검증·가공, 저장 스크립트를 분리힘

    ```text
    vmini_json_lab/
    ├── data/
    │   └── vmini_2026_telemetry.json   # 메타데이터 + 기준치 + 1,200건 로그(실습 생성)
    ├── out/
    │   ├── filtered_alerts.json        # FAIL/WARN/ERROR 추출 결과
    │   ├── batch_rollup.json           # 배치별 집계 결과
    │   └── quarantine_errors.json      # 결측·파싱 오류 격리 목록
    └── json_lab.py                     # 독립 실행 실습 코드
    ```

<br>

## 4. JSON 사용법과 실습 코드

### 4.1 dumps / loads 와 dump / load

- **역할 차이**
    - `dumps`/`loads`: 메모리 문자열 변환
    - `dump`/`load`: 파일 스트림 직접 입출력

- 한글·단위 기호(`°C`, `V`)가 깨지지 않도록 저장 시 `ensure_ascii=False` 지정
- 가독성을 위해 `indent=2` 지정
- 읽기 시에는 항상 `encoding="utf-8"`을 명시함

- **실습 코드**

    ```python
    import json
    from pathlib import Path

    sample_payload = {
        "model": "V-Mini 2026",
        "unit_temp": "°C",
        "active": True,
        "notes": None,
    }

    raw_text = json.dumps(sample_payload, ensure_ascii=False, indent=2)
    restored = json.loads(raw_text)
    print("문자열 왕복:", restored["model"], restored["active"], restored["notes"])
    ```


### 4.2 파이썬-JSON 타입 매핑과 함정

- 직렬화·역직렬화 과정에서 타입이 바뀌거나 손실되는 규칙
    - `tuple`은 `list`로 바뀌어 순서·불변성 정보가 사라짐
    - `set`은 `TypeError`를 유발하므로 저장 전에 `sorted(list(...))`로 변환해야 함
    - `allow_nan=False`를 쓰면 비표준 `NaN`/`Infinity` 유입을 조기에 차단할 수 있음
- **원자적 저장과 인코딩 고정:**
    - `ensure_ascii=False`, `allow_nan=False`, 임시 파일 교체(`os.replace`)를 함께 사용해 한글 깨짐과 부분 기록을 방지함

- **실습 코드**

    ```python
    def to_json_safe_flags(flags: set[str]) -> list[str]:
        return sorted(flags)

    def strict_dumps(obj: object) -> str:
        return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    ```

### 4.3 JSON 데이터셋 생성 및 구조 검증

- 실무 수준의 중첩 JSON 문서를 생성하고, 최상위 키·타입·레코드 수를 검사하는 방어적 로딩 패턴


- **스키마 선검증:**
    - `json.load()` 직후 필수 키·컨테이너 타입을 확인해 손상된 설정 파일로 인한 연쇄 장애를 차단함
    - `json.load()`가 성공했더라도 기대한 스키마(`dict`, `thresholds`, `records` 리스트)가 아니면 후속 처리에서 `KeyError`/`TypeError`가 발생함<br>
        🡪 진입부에서 구조를 먼저 검증함

- **실습 코드**

    ```python
    import random
    from datetime import datetime, timezone

    def build_telemetry_dataset(record_count: int = 1200, seed: int = 2026) -> dict[str, object]:
        rng = random.Random(seed)
        modes = ("ECO", "STD", "TURBO")
        records: list[dict[str, object]] = []

        for seq in range(1, record_count + 1):
            batch_id = f"B{(seq - 1) // 10 + 1:03d}"
            mode = modes[seq % len(modes)]

            r_v = rng.random()
            if r_v < 0.03:
                voltage_v: float | str | None = rng.choice(["N/A", "ERR", None])
            elif r_v < 0.09:
                voltage_v = round(rng.uniform(15.8, 17.9), 2)
            else:
                voltage_v = round(rng.uniform(18.5, 25.6), 2)

            r_t = rng.random()
            if r_t < 0.03:
                temp_c: float | str | None = rng.choice(["NULL", "ERR", None])
            elif r_t < 0.14:
                temp_c = round(rng.uniform(70.0, 79.9), 1)
            elif r_t < 0.20:
                temp_c = round(rng.uniform(80.5, 91.5), 1)
            else:
                temp_c = round(rng.uniform(36.0, 69.5), 1)

            records.append({
                "seq": seq,
                "batch_id": batch_id,
                "serial": f"VM-2026-{seq:04d}",
                "mode": mode,
                "voltage_v": voltage_v,
                "temp_c": temp_c,
                "timestamp_utc": f"2026-12-27T{(seq % 24):02d}:{(seq % 60):02d}:00Z",
            })

        return {
            "schema_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "device": {"model": "V-Mini 2026", "pack_type": "Li-ion 6S"},
            "thresholds": {
                "voltage_min_v": 18.0,
                "temp_warn_c": 70.0,
                "temp_limit_c": 80.0,
            },
            "records": records,
        }

    def validate_dataset_schema(payload: object) -> dict[str, object]:
        if not isinstance(payload, dict):
            raise ValueError("최상위 JSON은 객체(dict)여야 합니다.")
        for key in ("schema_version", "thresholds", "records"):
            if key not in payload:
                raise ValueError(f"필수 키 누락: {key}")
        if not isinstance(payload["thresholds"], dict):
            raise ValueError("thresholds는 객체(dict)여야 합니다.")
        if not isinstance(payload["records"], list):
            raise ValueError("records는 배열(list)여야 합니다.")
        return payload
    ```

### 4.4 독립 실행 실습 파이프라인

- 위 생성·검증 로직을 바탕으로 **1,200건 JSON 저장 🡪 재로딩 🡪 판정·격리·배치 집계 🡪 결과 JSON 3종 저장**까지 한 번에 실행하는 독립 스크립트
- **원본과 격리 분리:**
    - 결측·문자열 오류(`"N/A"`, `None`)를 정상 수치 `0.0`으로 덮어쓰지 말고 `quarantine_errors.json`으로 분리해 평균·최고 온도 왜곡을 막음

- **실습 코드**

    ```python
    # json_lab.py
    import json
    import os
    import tempfile
    from collections import defaultdict
    from pathlib import Path

    def write_json_atomic(path: Path, data: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = strict_dumps(data) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
                f.flush()
            os.replace(tmp_path, path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def load_json_checked(path: Path) -> dict[str, object]:
        try:
            with path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON 문법 오류 ({path}): {exc}") from exc
        return validate_dataset_schema(payload)

    def to_float_or_none(value: object) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            cleaned = value.strip().upper()
            if cleaned in {"", "NA", "N/A", "ERR", "NULL", "NONE"}:
                return None
            try:
                return float(cleaned)
            except ValueError:
                return None
        return None

    def run_json_lab() -> None:
        lab_dir = Path("vmini_json_lab")
        dataset_path = lab_dir / "data" / "vmini_2026_telemetry.json"
        out_dir = lab_dir / "out"

        # 1) 1,200건 JSON 데이터셋 생성 및 저장
        dataset = build_telemetry_dataset(record_count=1200, seed=2026)
        write_json_atomic(dataset_path, dataset)

        # 2) 디스크에서 다시 읽어 스키마 검증
        loaded = load_json_checked(dataset_path)
        thresholds = loaded["thresholds"]  # type: ignore[assignment]
        v_min = float(thresholds["voltage_min_v"])
        t_warn = float(thresholds["temp_warn_c"])
        t_limit = float(thresholds["temp_limit_c"])
        records = loaded["records"]  # type: ignore[assignment]

        alerts: list[dict[str, object]] = []
        quarantine: list[dict[str, object]] = []
        grouped: dict[str, list[tuple[float, float, str]]] = defaultdict(list)

        # 3) 레코드 분류, 격리, 배치별 집계 준비
        for rec in records:
            batch_id = str(rec["batch_id"])
            voltage = to_float_or_none(rec.get("voltage_v"))
            temp = to_float_or_none(rec.get("temp_c"))

            if voltage is None or temp is None:
                quarantine.append({
                    "seq": rec.get("seq"),
                    "batch_id": batch_id,
                    "serial": rec.get("serial"),
                    "raw_voltage_v": rec.get("voltage_v"),
                    "raw_temp_c": rec.get("temp_c"),
                    "reason": "MISSING_OR_INVALID_SENSOR_VALUE",
                })
                continue

            reasons: list[str] = []
            if voltage < v_min:
                reasons.append("UNDER_VOLT")
            if temp > t_limit:
                reasons.append("OVERHEAT")

            if reasons:
                status = "FAIL"
            elif temp >= t_warn:
                status = "WARN"
                reasons.append("TEMP_WARN")
            else:
                status = "PASS"

            grouped[batch_id].append((voltage, temp, status))

            if status != "PASS":
                alerts.append({
                    "seq": rec.get("seq"),
                    "batch_id": batch_id,
                    "serial": rec.get("serial"),
                    "mode": rec.get("mode"),
                    "voltage_v": voltage,
                    "temp_c": temp,
                    "status": status,
                    "flags": to_json_safe_flags(set(reasons)),
                })

        rollup: list[dict[str, object]] = []
        for batch_id in sorted(grouped.keys()):
            items = grouped[batch_id]
            voltages = [x[0] for x in items]
            temps = [x[1] for x in items]
            statuses = [x[2] for x in items]
            rollup.append({
                "batch_id": batch_id,
                "valid_count": len(items),
                "avg_voltage_v": round(sum(voltages) / len(voltages), 2),
                "max_temp_c": max(temps),
                "pass_count": statuses.count("PASS"),
                "warn_count": statuses.count("WARN"),
                "fail_count": statuses.count("FAIL"),
            })

        # 4) 산출물 3종 저장
        write_json_atomic(out_dir / "filtered_alerts.json", {"count": len(alerts), "alerts": alerts})
        write_json_atomic(out_dir / "batch_rollup.json", {"batch_count": len(rollup), "batches": rollup})
        write_json_atomic(out_dir / "quarantine_errors.json", {"count": len(quarantine), "errors": quarantine})

        print(f"원본 로드: {len(records)}건 | 경고/불합격: {len(alerts)}건 | 격리: {len(quarantine)}건 | 배치: {len(rollup)}개")

    if __name__ == "__main__":
        run_json_lab()
    ```

<br>

## 5. 챕터별 통합 실습

- **목적:**
    - 제품 스펙, 환경 조건, BOM, 측정값, 이슈, 리뷰를 담은 중첩 JSON 스냅샷을 저장·검증할 때 결측(`None`)이 섞여도 집계 오류가 나지 않는지 확인

- **실습 코드:**

    ```python
    import json
    from pathlib import Path

    snapshot = {
        "product": {
            "model": "AeroBrew Pro 2026",
            "category": "스마트 드립 커피머신",
            "market": "KR-220V",
            "fw": "FW-1.4.2",
            "unit_cost_krw": 148000,
        },
        "environment": {"ambient_temp_c": 23.5, "humidity_pct": 48.0, "hardness_ppm": 42.5},
        "bom": [{"code": "HTR-01", "qty": 1}, {"code": "PMP-03", "qty": 1}],
        "measurements": [{"run": "R01", "temp_c": 93.1}, {"run": "R02", "temp_c": None}],
        "issues": [{"id": "ISS-02", "severity": "MED", "open": True}],
        "reviews": [{"score": 5, "tags": ["hot-brew", "quiet"]}],
    }

    json_path = Path("aerobrew_artifacts") / "aerobrew_snapshot.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)

    with json_path.open("r", encoding="utf-8") as f:
        restored = json.load(f)

    valid_temps = [m["temp_c"] for m in restored["measurements"] if isinstance(m["temp_c"], (int, float))]
    print("모델:", restored["product"]["model"], "| 유효 온도:", valid_temps, "| 이슈:", len(restored["issues"]))
    ```

- **확인 결과:**
    - `None` 측정값을 제외하고 유효 온도 `[93.1]`만 집계되는지 확인
    - 한글 제품명과 계층 구조가 그대로 보존되는지 확인