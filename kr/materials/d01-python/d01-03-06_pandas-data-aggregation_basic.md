---
layout: page
lang: kr
permalink: /kr/materials/d01-03-06_pandas-data-aggregation_basic
title: "데이터 집계 (groupby · pivot)"
description: >-
    정제된 검증 데이터를 조건별로 묶어 요약 통계(`groupby`)를 산출하고, 보고서용 교차표(`pivot_table`)로 재구조화하는 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [pandas]
recommended_posts: []
qna: true
---
* toc
{:toc}

> 수백 건의 로그를 한눈에 보려면 **같은 조건끼리 묶어서 계산**해야 함<br>
> 행이 수백·수천 개 쌓인 로그를 그대로 보고할 수는 없으므로 <span style="color: #C33">**분류(Split) 🡪 계산(Apply) 🡪 합치기(Combine)**</span> 흐름으로 요약함
{: .yellow-quote}

<br>

## 1. 핵심 개념

- **기초 그룹 집계 (<span style="color: #393">groupby()["열"].mean()</span>):**
    - 엑셀의 <span style="color: #393">**AVERAGEIF**</span>와 비슷합니다. 모드별 평균 흡입력을 빠르게 뽑을 때 사용

- **다중 통계 요약 (<span style="color: #393">.agg()</span>):**
    - 평균·최대·개수를 한 번에 구합니다. Named Aggregation을 쓰면 결과 열 이름을 바로 정할 수 있음

- **교차 요약표 (<span style="color: #393">pd.pivot_table()</span>):**
    - 행과 열 두 기준으로 값을 요약하는 엑셀 피벗 테이블

- **빈도·비율 교차표 (<span style="color: #393">pd.crosstab()</span>):**
    - 합격/불합격 건수나 비율(<span style="color: #393">**normalize="index"**</span>)을 빠르게 비교함<br><br>

    | 구분 | 함수 / 메서드                                          | 핵심 포인트                                          |
    | ---- | :----------------------------------------------------- | :--------------------------------------------------- |
    | 기초 | df.groupby("mode")["suction_kpa"].mean()               | 한 기준·한 지표의 평균/합계/개수 확인                |
    | 기초 | pd.pivot_table(df, values=..., index=..., columns=...) | 행×열 2차원 요약표 생성                              |
    | 기초 | pd.crosstab(행, 열)                                    | 범주 간 건수·비율 비교                               |
    | 확장 | .agg(별칭=("열", "함수")), observed=True, margins=True | 다중 지표 명명, 범주형 누락 축 정리, 합계 행/열 추가 |

<br>

- **<span style="color: #393">groupby().agg()</span>:**
    - 기준 열로 데이터를 나눈 뒤 통계량을 계산함
    - Named Aggregation(<span style="color: #393">**avg_kpa=("suction_kpa", "mean")**</span>)
        - 결과 열 이름을 처음부터 명확하게 지정할 수 있음 🡪 보고서 코드가 읽기 쉬워짐

- **<span style="color: #393">pd.pivot_table()</span>:**
    - 한 축(<span style="color: #393">**groupby**</span>)으로는 보기 어려운 **두 조건의 교차표**를 만듦
    - 엑셀 피벗 테이블과 같음
        - <span style="color: #393">**margins=True**</span>로 전체 합계·평균 행/열을 붙이고
        - <span style="color: #393">**observed=True**</span>를 주면
        - 실제 등장한 범주만 깔끔하게 모아 줌

- **<span style="color: #393">pd.crosstab()</span>:**
    - 값의 평균보다 **건수나 비율**을 빠르게 볼 때 편리함
    - <span style="color: #393">**normalize="index"**</span> 🡪 행별 합계가 1.0이 됨 🡪 <span style="color: #393">**.mul(100)**</span>을 곱해 합격률·통과율(%)로 바로 읽을 수 있음<br><br>

    | 기법             | 권장 용도                                        | 주요 옵션                                                                                |
    | :--------------- | :----------------------------------------------- | :--------------------------------------------------------------------------------------- |
    | groupby().agg()  | 그룹별 다중 통계(평균·최대·건수) 및 열 이름 지정 | Named Aggregation (<span style="color: #393">**avg_kpa=("suction_kpa", "mean")**</span>)         |
    | pd.pivot_table() | 행·열 두 축을 교차한 엑셀 스타일 요약표          | <span style="color: #393">**index, columns, values, aggfunc, fill_value=0, margins=True, observed=True**</span> |
    | pd.crosstab()    | 범주형 변수 간 단순 빈도수 및 비율 교차표        | <span style="color: #393">**normalize="index"**</span> (행 기준 비율)                      |

<br>

## 2. V-Mini 2026 성능 요약 및 교차표

- **실습 데이터 생성 코드**

    ```python
    import pandas as pd
    import numpy as np

    np.random.seed(2026)
    n = 120
    modes = np.random.choice(["Eco", "Standard", "Turbo"], size=n, p=[0.4, 0.35, 0.25])
    rigs = np.random.choice(["Rig-A", "Rig-B", "Rig-C"], size=n)

    suction_base = {"Eco": 14.0, "Standard": 18.5, "Turbo": 23.0}
    noise_base = {"Eco": 62.0, "Standard": 68.0, "Turbo": 75.0}

    df_vm_agg = pd.DataFrame({
        "test_id": [f"VM-{i:04d}" for i in range(1, n + 1)],
        "rig": rigs,
        "mode": pd.Categorical(modes, categories=["Eco", "Standard", "Turbo"], ordered=True),
        "suction_kpa": [round(suction_base[m] + np.random.normal(0, 0.8), 2) for m in modes],
        "noise_db": [round(noise_base[m] + np.random.normal(0, 1.2), 1) for m in modes],
    })
    df_vm_agg["passed"] = np.where(df_vm_agg["noise_db"] <= 76.5, "PASS", "FAIL")
    ```

- **단계별 실습 코드**

    ```python
    # 1) 가장 기본적인 groupby 평균
    print("=== 모드별 평균 흡입력 (기초) ===")
    print(df_vm_agg.groupby("mode", observed=True)["suction_kpa"].mean().round(2))

    # 2) 기본 pivot_table (행: rig, 열: mode, 값: suction_kpa)
    print("\n=== 장비 x 모드 평균 흡입력 (기초) ===")
    print(pd.pivot_table(df_vm_agg, values="suction_kpa", index="rig", columns="mode", observed=True).round(2))

    # 3) 기본 crosstab (건수)
    print("\n=== 모드별 PASS/FAIL 건수 ===")
    print(pd.crosstab(df_vm_agg["mode"], df_vm_agg["passed"]))

    # 4) Named Aggregation으로 모드별 핵심 지표 요약
    mode_summary = (
        df_vm_agg.groupby("mode", observed=True)
        .agg(
            test_count=("test_id", "count"),
            avg_suction=("suction_kpa", "mean"),
            max_suction=("suction_kpa", "max"),
            avg_noise=("noise_db", "mean"),
        )
        .round(2)
    )
    print("=== 모드별 R&D 성능 요약 ===")
    print(mode_summary)

    # 5) 시험 장비(rig) x 모드(mode) 평균 흡입력 피벗 테이블 (전체 평균/합계 포함)
    pivot_suction = pd.pivot_table(
        df_vm_agg,
        values="suction_kpa",
        index="rig",
        columns="mode",
        aggfunc="mean",
        fill_value=0,
        margins=True,
        margins_name="전체",
        observed=True,
    ).round(2)
    print("\n=== 장비 x 모드별 평균 흡입력 (kPa) ===")
    print(pivot_suction)

    # 6) 모드별 PASS / FAIL 비율 교차표
    pass_rate = pd.crosstab(
        df_vm_agg["mode"],
        df_vm_agg["passed"],
        normalize="index",
    ).mul(100).round(1)
    print("\n=== 모드별 합격률(%) ===")
    print(pass_rate)
    ```

## 3. AeroBrew Pro 2026

> **AeroBrew Pro 2026**의 100건 추출 시험 결과를 이용해 로스팅 등급·물 경도별 품질 지표를 집계하세요.
{: .yellow-quote}

```python
import pandas as pd
import numpy as np

np.random.seed(2026)
n = 100
roasts = np.random.choice(["Light", "Medium", "Dark"], size=n)
waters = np.random.choice(["Soft", "Medium-Hard", "Hard"], size=n)
tds_base = {"Light": 1.32, "Medium": 1.38, "Dark": 1.44}

df_ab3 = pd.DataFrame({
    "batch_id": [f"AB-{i:04d}" for i in range(1, n + 1)],
    "roast": pd.Categorical(roasts, categories=["Light", "Medium", "Dark"], ordered=True),
    "water_type": waters,
    "tds_pct": [round(tds_base[r] + np.random.normal(0, 0.04), 3) for r in roasts],
    "brew_sec": np.random.randint(145, 195, size=n),
})
df_ab3["quality"] = np.where((df_ab3["tds_pct"] >= 1.28) & (df_ab3["tds_pct"] <= 1.48), "OK", "CHECK")
```

<br>

- **미션:**
    > 1. <span style="color: #393">**roast**</span>별 시험 건수(<span style="color: #393">**count**</span>), 평균 TDS(<span style="color: #393">**mean**</span>), 추출 시간 표준편차(<span style="color: #393">**std**</span>)를 <span style="color: #393">**groupby().agg()**</span>로 계산하세요.
    > 2. <span style="color: #393">**water_type**</span>을 행(<span style="color: #393">**index**</span>), <span style="color: #393">**roast**</span>를 열(<span style="color: #393">**columns**</span>)로 두고 평균 <span style="color: #393">**brew_sec**</span>를 보여주는 피벗 테이블을 작성하세요 (<span style="color: #393">**margins=True**</span>, <span style="color: #393">**observed=True**</span> 포함).
    > 3. <span style="color: #393">**roast**</span>별 <span style="color: #393">**quality**</span>("OK"/"CHECK") 비율(%)을 <span style="color: #393">**pd.crosstab()**</span>으로 구하세요.
    {: .green-quote}

- **모범 답안**

    ```python
    roast_summary = (
        df_ab3.groupby("roast", observed=True)
        .agg(
            count=("batch_id", "count"),
            avg_tds=("tds_pct", "mean"),
            std_brew_sec=("brew_sec", "std"),
        )
        .round(3)
    )
    print("=== 로스팅 등급별 요약 ===")
    print(roast_summary)

    pivot_brew = pd.pivot_table(
        df_ab3,
        values="brew_sec",
        index="water_type",
        columns="roast",
        aggfunc="mean",
        margins=True,
        margins_name="전체 평균",
        observed=True,
    ).round(1)
    print("\n=== 물 경도 x 로스팅별 평균 추출 시간(초) ===")
    print(pivot_brew)

    quality_ct = pd.crosstab(df_ab3["roast"], df_ab3["quality"], normalize="index").mul(100).round(1)
    print("\n=== 로스팅별 품질 통과율(%) ===")
    print(quality_ct)
    ```
