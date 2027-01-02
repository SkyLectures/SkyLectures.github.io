---
layout: page
lang: kr
permalink: /kr/materials/d01-03-05_pandas-data-cleaning_basic
title: "데이터 정제 (중복·결측 처리)"
description: >-
    분석 결과를 왜곡하는 중복 측정 행과 결측치(NaN), 표기 불일치를 탐지하고 합리적인 기준에 따라 제거하거나 대체하는 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [pandas]
recommended_posts: []
qna: true
---
* toc
{:toc}


> 실제 R&D 로그에는 네트워크 재전송으로 같은 시험 ID가 두 번 찍히거나, 센서 누락으로 빈 칸(`NaN`)이 생기거나,<br>
> 공백·대소문자 차이로 `"Eco"`와 `"eco "`가 다른 값으로 취급되는 일이 흔함<br>
> 정제 단계에서는 **무작정 지우기보다 왜 비었는지·왜 중복됐는지**를 먼저 확인해야 함
{: .yellow-quote}

<br>

## 1. 핵심 개념

- **중복 데이터 처리:**
    - <span style="color: #393">**duplicated()**</span>는 중복 여부를 먼저 눈으로 확인하고(미리 엿보는 용도)
    - <span style="color: #393">**drop_duplicates()**</span>가 실제로 행을 지움
    - 기본값은 <span style="color: #393">**keep="first"**</span>(첫 기록 유지)이며, 재전송 로그처럼 나중 기록이 최신일 때만 <span style="color: #393">**keep="last"**</span>를 설정

- **결측치 처리 원칙:**
    - 시험 번호(<span style="color: #393">**test_id**</span>, <span style="color: #393">**batch_id**</span>)처럼 행을 식별하는 열이 비어 있으면 분석에 쓸 수 없음
        - <span style="color: #393">**isna().sum()**</span>으로 열별 결측 개수를 세고,
        - <span style="color: #393">**test_id**</span> 같은 핵심 식별자가 비어 있으면 <span style="color: #393">**dropna(subset=["test_id"])**</span>로 행을 지움
    - **결측치 채우기**
        - <span style="color: #393">**fillna(값)**</span>이나 <span style="color: #393">**fillna(df["열"].mean())**</span>으로 직관적으로 채움
        - 이후 모드별 차이가 큰 데이터에서는 <span style="color: #393">**groupby(...).transform("median")**</span>으로 그룹 중앙값을 채움
            - 측정값(<span style="color: #393">**suction_kpa**</span>, <span style="color: #393">**tds_pct**</span>)을 전체 평균으로 한 번에 채우면 모드·로스팅별 차이가 손상됨<br>
                🡪 <span style="color: #393">**groupby(...).transform("median")**</span> 또는 <span style="color: #393">**"mean"**</span>으로 같은 그룹의 대표값을 채우는 편이 자연스러움
        
- **문자열 표준화:**
    - 사람이 직접 입력하거나 여러 장비가 섞인 라벨은
        - <span style="color: #393">**.str.strip()**</span>으로 앞뒤 공백을 자르고
        - <span style="color: #393">**.str.title()**</span> 등으로 대소문자를 맞춘 뒤 중복·그룹핑에 들어가야 함<br><br>

    | 정제 대상     | 탐지 메서드                  | 처리 메서드                                 | 판단 기준                                                                                      |
    | :------------ | :--------------------------- | :------------------------------------------ | :--------------------------------------------------------------------------------------------- |
    | 중복 데이터   | df.duplicated(subset=...)    | df.drop_duplicates(subset=..., keep="last") | 완전 중복·특정 열 중복 확인 및 제거 (기본 keep="first")<br>센서 재전송 로그는 최신(last) 유지  |
    | 결측 데이터   | df.isna().sum()              | dropna(), fillna(), transform("median")     | 결측 개수 점검 및 핵심 열 누락 행 삭제,<br>수치형은 단일 기준값, 그룹 중앙값, 열 평균으로 대체 |
    | 문자열 불일치 | s.value_counts(dropna=False) | .str.strip().str.title(), .replace()        | "eco ", "ECO" 등을 단일 표준 표기로 통일                                                       |

<br>

## 2. V-Mini 2026 중복·결측 정제

- **실습 데이터 생성 코드**

    ```python
    import pandas as pd
    import numpy as np

    # V-Mini 2026 중복 전송, 결측치, 표기 오타가 포함된 R&D 검증 데이터
    raw_vmini_dirty = [
        {"test_id": "VM-101", "rig": "Rig-A", "mode": "Eco", "suction_kpa": 14.2, "noise_db": 62.0, "temp_c": 38.5},
        {"test_id": "VM-102", "rig": "Rig-A", "mode": " turbo ", "suction_kpa": 22.8, "noise_db": np.nan, "temp_c": 46.2},
        {"test_id": "VM-102", "rig": "Rig-A", "mode": "Turbo", "suction_kpa": 23.0, "noise_db": 75.0, "temp_c": 46.5}, # 중복 재전송
        {"test_id": "VM-103", "rig": "Rig-B", "mode": "ECO", "suction_kpa": np.nan, "noise_db": 61.0, "temp_c": 37.9},
        {"test_id": "VM-104", "rig": "Rig-B", "mode": "Standard", "suction_kpa": 18.4, "noise_db": 68.0, "temp_c": np.nan},
        {"test_id": "VM-105", "rig": "Rig-B", "mode": "Standard", "suction_kpa": 18.0, "noise_db": 67.0, "temp_c": 41.2},
        {"test_id": "VM-106", "rig": "Rig-A", "mode": "Turbo", "suction_kpa": 22.4, "noise_db": 74.0, "temp_c": 45.8},
        {"test_id": None,     "rig": "Rig-A", "mode": "Eco", "suction_kpa": 14.0, "noise_db": 62.0, "temp_c": 38.0}, # 식별자 결측
        {"test_id": "VM-107", "rig": "Rig-A", "mode": "Eco", "suction_kpa": 14.5, "noise_db": 63.0, "temp_c": 38.7},
    ]

    df_vm_clean = pd.DataFrame(raw_vmini_dirty)
    print("=== 정제 전 결측치 현황 ===")
    print(df_vm_clean.isna().sum())
    ```

- **단계별 실습 코드**

    ```python
    # 1) 핵심 식별자(test_id)가 없는 행 제거
    df_vm_clean = df_vm_clean.dropna(subset=["test_id"]).copy()

    # 2) 모드 표기 통일 (" turbo ", "ECO" -> "Turbo", "Eco")
    df_vm_clean["mode"] = df_vm_clean["mode"].str.strip().str.title()

    # 3) test_id 기준 중복 제거 (재전송된 마지막 정상 기록 유지)
    dup_count = df_vm_clean.duplicated(subset=["test_id"], keep="last").sum()
    print(f"중복 제거 대상 행 수: {dup_count}")
    df_vm_clean = df_vm_clean.drop_duplicates(subset=["test_id"], keep="last").reset_index(drop=True)

    # 4) 결측치 대체: 모드(mode)별 중앙값으로 흡입력·소음·온도 보정
    for col in ["suction_kpa", "noise_db", "temp_c"]:
        group_median = df_vm_clean.groupby("mode")[col].transform("median")
        df_vm_clean[col] = df_vm_clean[col].fillna(group_median)

    print("\n=== 정제 후 결측치 현황 ===")
    print(df_vm_clean.isna().sum())
    print("\n=== 정제 완료 데이터 ===")
    print(df_vm_clean)
    ```

<br>

## 3. AeroBrew Pro 2026

> **AeroBrew Pro 2026**의 시험 장비 중복 기록, 추출 TDS(총용존고형물) 결측, 로스팅 표기 오타를 정제하세요.
{: .yellow-quote}

```python
import pandas as pd
import numpy as np

raw_aero_dirty = [
    {"batch_id": "AB-201", "roast": "light ", "tds_pct": 1.32, "temp_c": 93.2, "note": "ok"},
    {"batch_id": "AB-202", "roast": "MEDIUM", "tds_pct": np.nan, "temp_c": 91.8, "note": "sensor_drop"},
    {"batch_id": "AB-202", "roast": "Medium", "tds_pct": 1.38, "temp_c": 92.0, "note": "re_sent"},
    {"batch_id": "AB-203", "roast": "Dark", "tds_pct": np.nan, "temp_c": 90.1, "note": "missing"},
    {"batch_id": "AB-204", "roast": "Dark", "tds_pct": 1.44, "temp_c": 89.9, "note": "ok"},
    {"batch_id": "AB-205", "roast": "Light", "tds_pct": 1.30, "temp_c": np.nan, "note": "ok"},
    {"batch_id": "AB-206", "roast": "Light", "tds_pct": 1.34, "temp_c": 93.6, "note": "ok"},
    {"batch_id": None,     "roast": "Dark", "tds_pct": 1.40, "temp_c": 90.0, "note": "corrupted"},
]
df_ab2 = pd.DataFrame(raw_aero_dirty)

```

- **미션:**
    > 1. <span style="color: #393">**batch_id**</span>가 결측인 행을 제거하세요.
    > 2. <span style="color: #393">**roast**</span> 문자열의 앞뒤 공백을 제거하고 첫 글자만 대문자(<span style="color: #393">**"Light"**</span>, <span style="color: #393">**"Medium"**</span>, <span style="color: #393">**"Dark"**</span>)로 통일하세요.
    > 3. <span style="color: #393">**batch_id**</span> 중복은 마지막(<span style="color: #393">**keep="last"**</span>) 기록만 남기세요.
    > 4. <span style="color: #393">**tds_pct**</span>와 <span style="color: #393">**temp_c**</span>의 결측치를 각각 <span style="color: #393">**roast**</span> 그룹별 평균값으로 대체하세요.
    {: .green-quote}

- 모범 답안

    ```python
    df_ab2 = df_ab2.dropna(subset=["batch_id"]).copy()
    df_ab2["roast"] = df_ab2["roast"].str.strip().str.title()
    df_ab2 = df_ab2.drop_duplicates(subset=["batch_id"], keep="last").reset_index(drop=True)

    for col in ["tds_pct", "temp_c"]:
        df_ab2[col] = df_ab2[col].fillna(df_ab2.groupby("roast")[col].transform("mean"))

    print(df_ab2)
    ```