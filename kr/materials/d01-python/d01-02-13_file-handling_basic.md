---
layout: page
lang: kr
permalink: /kr/materials/d01-02-13_file-handling_basic
title: "파일 다루기"
description: >-
    텍스트·로그 파일을 열고 읽고 쓰며, with 구문으로 인코딩과 닫기를 안전하게 처리하는 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **파일 다루기(File I/O)란?**
    - 프로그램이 끝난 뒤에도 남는 디스크 상의 데이터(로그, CSV, JSON, 설정 등)를 열고 읽고 기록하는 작업임
    - 메모리 안의 변수와 달리 운영체제 자원을 거치므로 **경로·인코딩·모드·종료 시점**을 명확히 지정해야 함

- **특징**
    - **컨텍스트 매니저(`with`):**
        - 블록이 끝나거나 중간에 오류가 나도 파일을 자동으로 닫아 자원 누수와 버퍼 미기록을 막음

    - **경로 추상화(`pathlib.Path`):**
        - 문자열 연결(`+`) 대신 운영체제 구분자 문제를 줄이는 경로 조합과 존재 검사를 제공함

    - **명시적 인코딩(`encoding="utf-8"`):**
        - 환경마다 다른 기본 인코딩 때문에 한글·특수문자가 깨지거나 `UnicodeDecodeError`가 나는 일을 예방함

<div class="insert-image" style="text-align: center; width: 1000px;">
    <img style="width: 1000px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-13_file-handling-01.jpg">
    <span style="width: 950px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>


## 2. 주요 활용 분야

- **시험 로그 저장·누적:**
    - V-Mini 2026 전압·온도 검증 결과를 텍스트·CSV 파일로 남김
- **배치 리포트 생성:**
    - 합격/경고/불합격 집계 결과를 요약 파일로 출력
- **기준값·설정 파일 로드:**
    - 외부 설정 파일을 읽어 코드 수정 없이 임계치나 목록을 갱신

<br>

## 3. R&D 시나리오 파일 구성

- 무선 핸디 진공청소기 **V-Mini 2026** 검증 실습에서는 `pathlib.Path`로 작업 디렉터리와 입출력 파일을 구분함

```text
vmini_io/
├── data/
│   └── batch_logs.csv      # 입력 배치 로그(전압, 온도)
└── reports/
    └── summary.txt         # 판정 결과 요약 파일
```

<br>

## 4. 파일 다루기 사용법과 실습 코드

### 4.1 경로 준비 및 디렉터리 생성

- **pathlib.Path:**
    -  파일·폴더 경로를 객체로 다루고 필요한 상위 폴더를 미리 만드는 방식
- 저장할 폴더가 없으면 쓰기 시 `FileNotFoundError`가 발생하므로 `mkdir(parents=True, exist_ok=True)`로 경로를 먼저 확보함

- **실습 코드**

    ```python
    from pathlib import Path

    base_dir = Path("vmini_io")
    data_dir = base_dir / "data"
    report_dir = base_dir / "reports"

    report_dir.mkdir(parents=True, exist_ok=True)
    log_path = data_dir / "batch_logs.csv"
    summary_path = report_dir / "summary.txt"
    ```

### 4.2 텍스트·로그 쓰기

- **with open()**
    - `w`(새로 쓰기·덮어쓰기)와 `a`(끝에 이어 쓰기) 모드로 파일을 열고 내용을 기록하는 구문
        - `w`는 기존 파일 내용을 지우고 새로 시작함
        - `a`는 기존 로그를 보존한 채 새 행을 덧붙임
    - **`w` 모드 덮어쓰기 주의:**
        - 기존 시험 기록을 남겨야 한다면 `a` 모드나 별도 날짜 파일명을 사용함
    - **인코딩·개행 일관성:**
        - 입문 단계에서는 항상 `encoding="utf-8"`을 함께 적는 습관이 안전함
        - CSV/JSON 같은 구조화 데이터는 이후 `csv`·`json` 모듈로 전환함
    - **존재·닫기 확인:**
        - 항상 `with` 블록을 사용해 닫기를 보장하고, 읽기 전 `exists()`로 경로를 점검함

- **실습 코드**

    ```python
    sample_rows = [
        "batch,voltage_v,temp_c",
        "B01,25.2,41.5",
        "B02,21.8,73.4",
        "B03,17.5,82.3",
        "B04,24.6,54.2",
    ]

    with log_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(sample_rows) + "\n")

    with log_path.open("a", encoding="utf-8") as f:
        f.write("B05,24.9,48.0\n")
    ```

### 4.3 한 줄씩 읽기와 줄바꿈

- **한 줄씩 읽기(for line in f)**
    - 파일 객체를 이터러블처럼 순회하며 메모리 부담 없이 한 줄씩 읽어 처리하는 방식
    - `read()`로 전체를 한 번에 불러오면 큰 로그에서 메모리를 많이 소모함
    - 로그 분석은 `for line in f:`와 `rstrip("\r\n")` 조합이 기본임

- **실습 코드**

    ```python
    alerts = []

    with log_path.open("r", encoding="utf-8") as f:
        header = f.readline().strip()
        for line in f:
            clean = line.strip()
            if not clean:
                continue
            batch, voltage_s, temp_s = clean.split(",")
            voltage_v = float(voltage_s)
            temp_c = float(temp_s)
            if temp_c >= 70.0 or voltage_v < 18.0:
                alerts.append(f"{batch}: 전압={voltage_v}V, 온도={temp_c}C")

    print("헤더:", header)
    print("점검 대상:", alerts)
    ```

### 4.4 검증 요약 파일 저장

- **파일 저장:** 가공된 요약 문자열을 리포트 파일로 내보내는 마무리 단계
    - `writelines` / `write_text` 등의 함수(메서드) 사용
    - `exists()`로 입력 파일 유무를 먼저 확인해 두면 누락된 로그 파일 때문에 실행이 갑자기 끊기는 상황을 줄일 수 있음

- **실습 코드**

    ```python
    if not log_path.exists():
        print("입력 로그 파일이 없습니다:", log_path)
    else:
        lines = ["V-Mini 2026 점검 요약\n", "-" * 24 + "\n"]
        lines.extend(item + "\n" for item in alerts)
        summary_path.write_text("".join(lines), encoding="utf-8")
        print("요약 저장 완료:", summary_path)
    ```

<br>

## 5. 챕터별 통합 실습

- **목적:**
    - 제품 마스터 정보와 시험·이슈·리뷰 로그를 CSV로 저장하고 재로딩할 때 컬럼 스키마, 한글 인코딩, 개행 규칙이 유지되는지 확인

- **실습 코드:**

    ```python
    import csv
    from pathlib import Path

    out_dir = Path("aerobrew_artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "aerobrew_runs.csv"

    fieldnames = ["model", "fw", "part_code", "brew_temp_c", "issue_id", "review_score"]
    rows = [
        {"model": "AeroBrew Pro 2026", "fw": "FW-1.4.2", "part_code": "HTR-01", "brew_temp_c": "93.1", "issue_id": "NONE", "review_score": "5"},
        {"model": "AeroBrew Pro 2026", "fw": "FW-1.4.2", "part_code": "PMP-03", "brew_temp_c": "88.9", "issue_id": "ISS-02", "review_score": "2"},
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        loaded = list(csv.DictReader(f))
    print("CSV 행 수:", len(loaded), "| 첫 행:", loaded[0])
    ```

- **확인 결과:**
    - `aerobrew_runs.csv`에 모델·펌웨어·부품·이슈·리뷰 컬럼이 손실 없이 기록되고 `DictReader`로 원형 복원되는지 확인