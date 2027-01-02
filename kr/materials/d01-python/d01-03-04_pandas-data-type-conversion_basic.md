---
layout: page
lang: kr
permalink: /kr/materials/d01-03-04_pandas-data-type-conversion_basic
title: "데이터 타입 변환"
description: >-
    CSV·로그 파일에서 문자열로 잘못 읽힌 측정값과 날짜를 Pandas의 올바른 타입으로 변환하여 연산 가능하고 메모리 효율적인 테이블을 만드는 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


> 엑셀이나 CSV, 센서 로그를 Pandas로 처음 불러오면 숫자와 날짜가 글자(`str`)로 들어오는 경우가 많음<br>
> 글자 상태로는 평균을 내거나("14.0kPa"), "2026/12/02"와 "2026-12-01"의 날짜 차이를 계산하거나,<br>
> "Eco" < "Standard" < "Turbo" 같은 등급 순서를 비교할 수 없음
{: .yellow-quote}

<br>

## 1. 핵심 개념

- **숫자형 변환 (pd.to_numeric):**
    - 문자열에 단위('kPa', '°C')나 센서 오류('ERR', 'N/A')가 섞여 있으면 일반 형 변환은 즉시 중단됨
    - <span style="color: #C33">**errors="coerce"**</span>를 주면 **변환할 수 없는 값만 <span style="color: #C33">'NaN'</span>(빈 값)으로 넘기고** 나머지를 숫자로 살림

- **날짜/시간 변환 (pd.to_datetime):**
    - 날짜를 <span style="color: #C33">**datetime64**</span>로 바꾸면 <span style="color: #C33">**'.dt' 접근자**</span>(예: '.dt.hour', '.dt.date')로 시간대별·일별 패턴을 뽑을 수 있음
    - 포맷이 섞인 로그는 <span style="color: #C33">**format="mixed"**</span>와 <span style="color: #C33">**errors="coerce"**</span>를 함께 쓰면 안전함

- **Nullable 정수 ("Int64"):**
    - 일반 'int64'는 결측치('NaN')를 품지 못해 실수('float64')로 끌려가거나 오류가 발생함
    - 대문자 <span style="color: #C33">**"Int64"**</span>를 쓰면 정수 성질을 유지하면서 빈 칸('pd.NA')도 함께 담을 수 있음

- **범주형(category):**
    - 반복되는 모드나 등급 이름을 매번 긴 문자열로 들고 있으면 메모리를 낭비하게 됨
    - 'CategoricalDtype(..., ordered=True)'로 지정하면 **용량을 줄이고** 정렬·집계 순서를 고정할 수 있음<br><br>

    | 목적           | 핵심 함수 / 메서드                             | 실무 포인트                                               |
    | :------------- | :--------------------------------------------- | :-------------------------------------------------------- |
    | 숫자형 변환    | pd.to_numeric(s, errors="coerce")              | "err", "--" 같은 비정상 문자를 에러 없이 NaN으로 변환     |
    | 날짜/시간 변환 | pd.to_datetime(s, format=..., errors="coerce") | 변환 후 **.dt** 접근자('.dt.year', '.dt.hour') 사용 가능  |
    | 명시적 형 변환 | df.astype({"col": "int64"})                    | 결측치가 없는 열이나 Nullable 정수("Int64") 변환 시 사용  |
    | 범주형 최적화  | s.astype("category")                           | 반복되는 등급·모드 문자열의 메모리 절감 및 정렬/집계 가속 |

    <br>

    > **Pandas 3.0+ 체크포인트:**<br>
    > 문자열 열은 전용 <span style="color: #C33">str</span> 타입으로 추론되며 Copy-on-Write(CoW)가 기본 적용됨<br>
    > <span style="color: #C33">df["열"][조건] = 값</span> 같은 연쇄 대입 대신 <span style="color: #C33">**df.loc[조건, "열"] = 값**</span> 형태로 수정해야 안전함
    {: .yellow-quote}

<br>

## 2. V-Mini 2026 타입 변환

- **실습 데이터 생성 코드**

    ```python
    import pandas as pd
    import numpy as np

    # V-Mini 2026 R&D 검증 원시 데이터 (타입 혼재 및 단위 문자 포함)
    raw_vmini = {
        "test_id": ["VM-001", "VM-002", "VM-003", "VM-004", "VM-005", "VM-006", "VM-007", "VM-008"],
        "tested_at": [
            "2026-12-01 09:10", "2026-12-01 10:25", "2026/12/02 14:00", "invalid_date",
            "2026-12-03 11:30", "2026-12-03 15:45", "2026-12-04 09:05", "2026-12-04 16:20"
        ],
        "mode": ["Eco", "Turbo", "Eco", "Standard", "Turbo", "Eco", "Standard", "Turbo"],
        "suction_kpa": ["14.2", "22.5", "14.0kPa", "18.3", "ERR", "13.9", "18.1", "23.0"],
        "noise_db": ["62", "74", "61", "68", "75", None, "67", "76"],
        "battery_min": [45, 18, 44, 30, 17, 46, 29, 16],
        "pass_flag": ["True", "True", "True", "False", "False", "True", "True", "True"],
    }

    df_vm = pd.DataFrame(raw_vmini)
    print("=== 변환 전 dtypes ===")
    print(df_vm.dtypes)
    ```

<br>

- **단계별 실습 코드**

    ```python
    # 1) 단위 문자('kPa') 제거 후 float 변환 (비정상 'ERR'은 NaN 처리)
    df_vm["suction_kpa"] = (
        df_vm["suction_kpa"]
        .astype("str")
        .str.replace("kPa", "", regex=False)
        .str.strip()
    )
    df_vm["suction_kpa"] = pd.to_numeric(df_vm["suction_kpa"], errors="coerce")

    # 2) 결측치가 있는 정수형 데이터는 대문자 'Int64'(Nullable Integer)로 변환
    df_vm["noise_db"] = pd.to_numeric(df_vm["noise_db"], errors="coerce").astype("Int64")

    # 3) 혼합 포맷 날짜 변환 (invalid_date -> NaT)
    df_vm["tested_at"] = pd.to_datetime(df_vm["tested_at"], format="mixed", errors="coerce")
    df_vm["test_date"] = df_vm["tested_at"].dt.date

    # 4) 순서가 있는 범주형(Ordered Categorical) 지정
    mode_order = pd.CategoricalDtype(categories=["Eco", "Standard", "Turbo"], ordered=True)
    df_vm["mode"] = df_vm["mode"].astype(mode_order)

    # 5) 문자열 불리언("True"/"False")을 실제 bool 타입으로 매핑
    df_vm["pass_flag"] = df_vm["pass_flag"].map({"True": True, "False": False})

    print("\n=== 변환 후 dtypes ===")
    print(df_vm.dtypes)
    print("\n=== 변환 결과 ===")
    print(df_vm)
    ```

<br>

## 3. AeroBrew Pro 2026 타입 변환

> 스마트 드립 커피머신 **AeroBrew Pro 2026**의 추출 온도·유량 시험 로그를 올바른 타입으로 변환하세요.
{: .yellow-quote}

```python
import pandas as pd

raw_aero_ch1 = {
    "batch_id": ["AB-101", "AB-102", "AB-103", "AB-104", "AB-105", "AB-106"],
    "brew_time": [
        "2026-12-10 08:00:00", "2026-12-10 08:15:00", "2026/12/10 09:00:00",
        "2026-12-11 08:30:00", "N/A", "2026-12-11 10:00:00"
    ],
    "roast_level": ["Light", "Medium", "Dark", "Light", "Medium", "Dark"],
    "water_temp_c": ["93.5°C", "92.0", "90.5", "sensor_fail", "92.2", "89.8°C"],
    "flow_rate_ml": ["4.2", "4.0", "3.8", "4.1", None, "3.9"],
    "cups": ["2", "4", "2", "1", "4", "2"],
}
df_ab1 = pd.DataFrame(raw_aero_ch1)
```

<br>

- **미션:**

    > 1. <span style="color: #393">**brew_time**</span>을 <span style="color: #393">**datetime64**</span>로 변환하고, <span style="color: #393">**brew_hour**</span>(시간 정수) 컬럼을 추가하세요.
    > 2. <span style="color: #393">**water_temp_c**</span>에서 <span style="color: #393">**"°C"**</span> 기호를 제거하고 숫자형(<span style="color: #393">**float64**</span>)으로 변환하세요.
    > 3. <span style="color: #393">**flow_rate_ml**</span>은 <span style="color: #393">**float64**</span>, <span style="color: #393">**cups**</span>는 <span style="color: #393">**Int64**</span>로 변환하세요.
    > 4. <span style="color: #393">**roast_level**</span>을 <span style="color: #393">**["Light", "Medium", "Dark"]**</span> 순서의 <span style="color: #393">**category**</span> 타입으로 변환하세요.
    {: .green-quote}

    - **모범 답안**

        ```python
        df_ab1["brew_time"] = pd.to_datetime(df_ab1["brew_time"], format="mixed", errors="coerce")
        df_ab1["brew_hour"] = df_ab1["brew_time"].dt.hour.astype("Int64")

        df_ab1["water_temp_c"] = pd.to_numeric(
            df_ab1["water_temp_c"].astype("str").str.replace("°C", "", regex=False).str.strip(),
            errors="coerce",
        )
        df_ab1["flow_rate_ml"] = pd.to_numeric(df_ab1["flow_rate_ml"], errors="coerce")
        df_ab1["cups"] = pd.to_numeric(df_ab1["cups"], errors="coerce").astype("Int64")

        roast_dtype = pd.CategoricalDtype(categories=["Light", "Medium", "Dark"], ordered=True)
        df_ab1["roast_level"] = df_ab1["roast_level"].astype(roast_dtype)

        print(df_ab1.dtypes)
        print(df_ab1)
        ```