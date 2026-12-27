---
layout: page
lang: kr
permalink: /kr/materials/d01-02-13_file-handling_intermediate
title: "파일 다루기"
description: >-
    구조화 포맷('csv', 'json'), 원자적(atomic) 저장과 임시 파일 교체, 인코딩·개행('newline') 제어, 커스텀 컨텍스트 매니저, 대용량 스트리밍 처리를 활용한 안정적인 파일 입출력 파이프라인을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **파일 입출력 설계란?**
    - 단순 `open().read()` 수준을 넘어 **포맷 스키마 유지, 부분 쓰기/손상 방지, 메모리 상한 제어, OS별 개행·인코딩 일관성**을 확보하는 작업임

- **특징**
    - **구조화 직렬화:**
        - `csv.DictReader`/`DictWriter`와 `json`으로 컬럼·타입 경계를 명확히 유지함

    - **원자적 저장(Atomic Write):**
        - 임시 파일에 먼저 기록한 뒤 `os.replace()`로 교체
        - 저장 도중 중단되어도 기존 리포트가 반쯤 깨지는 일을 막음

    - **스트리밍과 청크 처리:**
        - 수십만 행 로그를 메모리에 한 번에 올리지 않고 제너레이터·라인 단위 이터레이션으로 처리함

    - **커스텀 컨텍스트 매니저:**
        - 백업·롤백·임시 디렉터리 정리(`tempfile.TemporaryDirectory`)를 `with` 블록 단위로 캡슐화함

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-13_file-handling-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

## 2. 주요 활용 분야

- **배치 로그 수집·정규화:**
    - V-Mini 2026 원시 CSV를 읽어 스키마 검증 후 정제된 JSON/CSV 산출물로 변환

- **무손실 리포트 갱신:**
    - 기존 요약 리포트나 상태 파일을 덮어쓸 때 정전·예외로 인한 파일 절단을 방지

- **대용량 시험 이력 스캔:**
    - 메모리 제한 환경에서도 필터링·집계·중복 점검을 안정적으로 수행

<br>

## 3. R&D 시나리오 파일 구성

- 무선 핸디 진공청소기 **V-Mini 2026**의 배치 로그를 기준으로 입력·임시·최종 산출물 경로를 분리함

    ```text
    vmini_io_mid/
    ├── raw/
    │   └── batch_logs.csv          # 원시 배치 측정 로그
    └── out/
        ├── normalized_batches.json # 정제 결과(JSON)
        └── summary_report.txt      # 원자적 교체 대상 요약 리포트
    ```

<br>

## 4. 파일 다루기 사용법과 실습 코드

### 4.1 csv.DictReader / DictWriter와 newline=""

- 열 순서가 바뀌어도 컬럼명으로 안전하게 읽고 쓰며, CSV 명세에 맞게 개행 변환을 제어하는 표준 입출력 방식

- **CSV `newline=""` 고정:**
    - 누락 시 플랫폼별 개행 변환과 충돌해 빈 행이 생기거나 따옴표 파싱이 어긋날 수 있음
    - 파이썬 공식 권고대로 CSV를 `open()`할 때는 `newline=""`을 지정해야 OS별 이중 개행 문제를 피할 수 있음

- **실습 코드:**

    ```python
    import csv
    from pathlib import Path

    base_dir = Path("vmini_io_mid")
    raw_csv = base_dir / "raw" / "batch_logs.csv"
    raw_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        {"batch": "B01", "voltage_v": "25.2", "temp_c": "41.5"},
        {"batch": "B02", "voltage_v": "21.8", "temp_c": "73.4"},
        {"batch": "B03", "voltage_v": "17.5", "temp_c": "82.3"},
        {"batch": "B04", "voltage_v": "24.6", "temp_c": "54.2"},
    ]

    with raw_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["batch", "voltage_v", "temp_c"])
        writer.writeheader()
        writer.writerows(rows)

    parsed: list[dict[str, object]] = []
    with raw_csv.open("r", encoding="utf-8", newline="") as f:
        for rec in csv.DictReader(f):
            voltage_v = float(rec["voltage_v"])
            temp_c = float(rec["temp_c"])
            status = "FAIL" if (voltage_v < 18.0 or temp_c > 80.0) else ("WARN" if temp_c >= 70.0 else "PASS")
            parsed.append({"batch": rec["batch"], "voltage_v": voltage_v, "temp_c": temp_c, "status": status})

    print("파싱 건수:", len(parsed))
    ```

### 4.2 원자적 저장(임시 파일 + os.replace)

- 같은 디렉터리에 임시 파일을 생성해 기록·`flush()`한 뒤 `os.replace()`로 대상 경로를 원자적으로 교체하는 패턴
    - **임시 파일은 반드시 같은 디렉터리에 생성:**
        - 다른 드라이브·마운트 지점으로 `os.replace()`를 시도하면 `EXDEV` 오류가 날 수 있으므로 `dir=target.parent`를 유지함
- 대상 파일에 직접 `w`로 쓰면 기록 중 예외가 날 때 기존 데이터가 소실될 수 있음
- 같은 파일시스템 내 `os.replace()`는 기존 파일을 안전하게 대체함


- **실습 코드:**

    ```python
    import json
    import os
    import tempfile

    def write_text_atomic(target: Path, content: str, encoding: str = "utf-8") -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding=encoding, newline="\n") as f:
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    json_path = base_dir / "out" / "normalized_batches.json"
    write_text_atomic(json_path, json.dumps(parsed, ensure_ascii=False, indent=2) + "\n")
    print("JSON 저장 완료:", json_path)
    ```

### 4.3 제너레이터 기반 스트리밍 필터링

- 파일 라인을 한 줄씩 읽으며 조건에 맞는 레코드만 흘려보내는 제너레이터 함수로 메모리 사용량을 일정하게 유지하는 기법
- 리스트에 전부를 누적하지 않고 `yield`로 스트리밍하면, 후속 집계나 파일 기록 단계에서 파이프라인을 조합하기 쉬움

- **실습 코드:**

    ```python
    def iter_critical_batches(csv_path: Path, temp_threshold: float = 70.0):
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for rec in csv.DictReader(f):
                voltage_v = float(rec["voltage_v"])
                temp_c = float(rec["temp_c"])
                if temp_c >= temp_threshold or voltage_v < 18.0:
                    yield rec["batch"], voltage_v, temp_c

    critical = list(iter_critical_batches(raw_csv))
    print("주의/불합격 배치:", critical)
    ```

### 4.4 tempfile.TemporaryDirectory와 백업 롤백 컨텍스트

- 일회성 작업 공간은 `TemporaryDirectory`로 자동 정리하고, 기존 산출물 수정 전 백업본을 두어 실패 시 복구하는 패턴
- 테스트 픽스처나 중간 변환 산출물이 저장소에 남는 것을 막고, 검증 실패 시 이전 리포트 상태를 되돌릴 수 있음

- **실습 코드:**

    ```python
    from contextlib import contextmanager
    import shutil

    @contextmanager
    def backup_on_failure(target: Path):
        backup_path = target.with_suffix(target.suffix + ".bak")
        had_existing = target.exists()
        if had_existing:
            shutil.copy2(target, backup_path)
        try:
            yield target
        except Exception:
            if had_existing and backup_path.exists():
                os.replace(backup_path, target)
            raise
        else:
            backup_path.unlink(missing_ok=True)

    report_path = base_dir / "out" / "summary_report.txt"
    with backup_on_failure(report_path):
        lines = [f"{b}: {v}V, {t}C" for b, v, t in critical]
        write_text_atomic(report_path, "\n".join(lines) + "\n")

    with tempfile.TemporaryDirectory(prefix="vmini_scratch_") as scratch_dir:
        scratch_file = Path(scratch_dir) / "preview.txt"
        scratch_file.write_text("임시 검증 메모\n", encoding="utf-8")
    ```

### 4.5 인코딩 오류 정책과 BOM 대응

- 외부 Excel/Windows 도구에서 넘어온 UTF-8 BOM 파일이나 손상 바이트를 다룰 때 인코딩과 오류 정책을 명시하는 방법
- `utf-8-sig`는 선행 BOM(`\ufeff`)을 자동으로 제거해 첫 컬럼명(`batch`) 오염을 막아줌
- `errors="replace"`는 진단용 로그 미리보기에서만 제한적으로 씀

- **운영 파이프라인에서 `errors="replace"` 남용 금지:**
    - 데이터 손실이 조용히 묻히므로 정식 적재는 `strict`로 검증하고 격리 큐로 분리함

- **실습 코드:**

    ```python
    def read_csv_safely(csv_path: Path) -> list[dict[str, str]]:
        raw_bytes = csv_path.read_bytes()
        encoding = "utf-8-sig" if raw_bytes.startswith(b"\xef\xbb\xbf") else "utf-8"
        text = raw_bytes.decode(encoding, errors="strict")
        return list(csv.DictReader(text.splitlines()))
    ```

> **BOM: Byte Order Mark**<br>
> 텍스트 파일 맨 앞에 붙는 바이트 순서 표식(Byte Order Mark)으로, 유니코드 코드포인트 U+FEFF가 인코딩된 시그니처<br>
> Windows 메모장이나 Excel이 CSV를 UTF-8로 내보낼 때 흔히 BOM(EF BB BF)을 붙임<br>
> 이를 파이썬에서 encoding="utf-8"으로 그냥 읽으면 첫 번째 컬럼명이 "batch"가 아니라 "\ufeffbatch"가 되어 csv.DictReader 조회나 키 매칭이 어긋날 수 있음<br>
> 그래서 읽을 때 utf-8-sig를 쓰거나 앞 3바이트를 판별해 처리함
{: .yellow-quote}
