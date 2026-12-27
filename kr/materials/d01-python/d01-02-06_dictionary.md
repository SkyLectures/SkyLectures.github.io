---
layout: page
lang: kr
permalink: /kr/materials/d01-02-06_dictionary
title: "딕셔너리"
description: >-
    키-값 쌍으로 데이터를 매핑해 빠른 조회와 구조화된 레코드 관리를 다루는 딕셔너리(Dictionary)에 대하여 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 정의와 핵심 특징

- **딕셔너리(`dict`)란?**
    - **키(key)-값(value) 쌍**으로 데이터를 저장하는 매핑(mapping) 컨테이너
    - 위치(인덱스) 대신 고유한 키로 값을 조회하므로, 필드명이 분명한 레코드나 식별자 기반 조회에 적합함

- **특징**
    - **키-값 매핑(Key-Value Mapping):**
        - 각 키는 유일해야 함
        - 키를 통해 값에 평균 $O(1)$ 시간으로 접근

    - **삽입 순서 유지(Python 3.7+):**
        - 키가 추가된 순서가 보존됨
        - 기존 키의 값을 덮어쓸 때는 순서가 유지됨

    - **가변성(Mutable):**
        - 항목의 추가·수정·삭제를 제자리에서 수행할 수 있음

    - **키의 해시 가능성(Hashability):**
        - 키는 `str`, `int`, `float`, 불변 요소만 담은 `tuple`처럼 해시 가능해야 함
        - 값(value)에는 `list`, 중첩 `dict` 등 어떤 객체도 올 수 있음


    <div class="insert-image" style="text-align: center;">
        <img style="width: 700px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-06_dictionary-01.jpg">
        <span style="width: 740px;" class="caption">딕셔너리의 키-값 매핑 구조 (Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
    </div>
    
<br>

## 2. 주요 활용 분야

- **구조화된 시험 레코드 표현:**
    - 위치 암기 없이 `"voltage_v"`, `"temp_c"`, `"passed"`처럼 의미 있는 필드로 관리

- **식별자 기반 설정·기준표:**
    - 배치 코드(`"B01"`), 센서 ID, 파라미터 사전 조회

- **집계·카운팅 및 그룹핑:**
    - 상태별 건수(`PASS`, `WARN`, `FAIL`)나 배치별 이력 묶기

- **JSON·API 페이로드 직렬화:**
    - 외부 설정 파일, 로그 스키마, REST 응답과의 자연스러운 1:1 매핑

<br>

## 3. 리스트·튜플과의 공통점 및 차이점

- **공통점**
    - 모두 여러 객체를 담는 **내장 컨테이너**
    - `len()`, `in`(딕셔너리는 **키** 기준), 반복 순회, 참조 기반 저장이라는 공통 모델을 따름
    - 얕은 복사(`.copy()`) 시 내부 가변 객체의 참조가 공유될 수 있음

- **차이점**

    | 비교 항목      | 딕셔너리 (dict)                 | 리스트 (list)                  | 튜플 (tuple)                    |
    | :------------- | :------------------------------ | :----------------------------- | :------------------------------ |
    | 접근 기준      | 키(`d[key]`, `d.get(key)`)      | 정수 인덱스(`lst[i]`)          | 정수 인덱스(`t[i]`)             |
    | 가변성         | 가변(키-값 추가·수정·삭제 가능) | 가변(슬롯 추가·수정·삭제 가능) | 불변(슬롯 변경 불가)            |
    | 중복 제어      | 키 중복 불가(덮어쓰기)          | 값 중복 허용                   | 값 중복 허용                    |
    | `in` 검사 대상 | **키** 존재 여부                | 요소 값 존재 여부              | 요소 값 존재 여부               |
    | 주된 용도      | 명명된 필드 레코드, 사전 조회   | 순서가 중요한 가변 시퀀스      | 고정 레코드, 다중 반환, 복합 키 |

<br>

## 4. R&D 시나리오 데이터셋 구성

- 무선 핸디 진공청소기 **V-Mini 2026**의 배치별 검증 결과를 키-값 구조로 구성

```python
batch_results = {
    "B01": {"voltage_v": 25.2, "temp_c": 41.5, "passed": True},
    "B02": {"voltage_v": 21.8, "temp_c": 68.0, "passed": True},
    "B03": {"voltage_v": 18.4, "temp_c": 82.3, "passed": False},
    "B04": {"voltage_v": 24.6, "temp_c": 54.2, "passed": True},
}
```

<br>

## 5. 딕셔너리 사용법과 주요 기능 예제

### 5.1 조회, 안전 접근, 추가·수정, 삭제

- **조회**
    - 키로 값을 읽는 연산

- **안전 접근**
    - 누락 시 기본값을 돌려주는 조회
    - **`d[key]` vs `d.get(key)`:**
        - `d[key]`는 키가 없으면 `KeyError`를 발생 시킴
        - 누락이 날 수 있는 외부 입력·로그 키는 `KeyError`를 피하기 위해 `get()`이나 `in` 검사를 먼저 수행시킴
    
- **추가·수정**
    - 키 슬롯 생성/갱신
    
- **삭제**
    - 항목 제거 및 반환 연산임
    - `pop(key)`: 평균 $O(1)$의 효율을 보임
    - `popitem()`: 마지막 삽입 항목(LIFO)을 꺼냄

- **실습 코드**

    ```python
    # 직접 조회 및 안전 조회
    print("B02 온도:", batch_results["B02"]["temp_c"])
    print("B05 조회(기본값):", batch_results.get("B05", {"passed": None}))

    # 신규 항목 추가 및 기존 키 값 갱신
    batch_results["B05"] = {"voltage_v": 23.9, "temp_c": 51.0, "passed": True}
    batch_results["B03"]["temp_c"] = 79.8
    print("보정 후 B03:", batch_results["B03"])

    # 삭제(pop / popitem)
    removed_b05 = batch_results.pop("B05")
    print("제거된 B05 전압:", removed_b05["voltage_v"])
    print("B05 존재 여부:", "B05" in batch_results)
    ```

<br>

### 5.2 뷰, 병합, 집계

- **뷰(`keys`, `values`, `items`)**
    - 딕셔너리 변경을 실시간 반영하는 동적 창
    - `dict.items()`는 튜플 `(key, value)` 뷰를 반환
    
- **병합(`|`)**
    - 두 매핑을 합친 새 `dict` 생성
    - `|` 연산자에서 양쪽에 같은 키가 있으면 우측 피연산자 값이 우선함

- **집계**
    - 값들을 누적해 요약 지표를 만드는 작업

- **실습 코드**

    ```python
    print("배치 키 목록:", list(batch_results.keys()))
    print("총 레코드 수:", len(batch_results))

    for batch_id, metrics in batch_results.items():
        print(f"{batch_id} -> 전압={metrics['voltage_v']}V, 온도={metrics['temp_c']}C, 합격={metrics['passed']}")

    # 딕셔너리 병합(새 dict 생성, 우측 우선)
    overrides = {"B04": {"voltage_v": 24.8, "temp_c": 53.5, "passed": True}}
    merged = batch_results | overrides
    print("병합 후 B04 온도:", merged["B04"]["temp_c"])
    print("원본 B04 온도:", batch_results["B04"]["temp_c"])

    # 키가 없을 때만 기본값 초기화하며 집계
    status_counts = {}
    for metrics in batch_results.values():
        label = "PASS" if metrics["passed"] else "FAIL"
        status_counts[label] = status_counts.get(label, 0) + 1
    print("합격/불합격 집계:", status_counts)
    ```

<br>

> 아래의 항목은 실무 시 발생할 수 있는 문제이지만 이해가 되지 않는다면 지금은 그냥 넘어가도 문제없음
{: .pink-quote}

### 5.3 중첩 딕셔너리 병합·복사와 `copy.deepcopy()`

- 병합/복사 결과의 내부 객체 독립성을 검증하는 실습
- `|`나 `.copy()`는 최상위 슬롯만 복제함
    - 병합 후 `overrides` 쪽 중첩 `dict`를 외부에서 수정하면 `merged`에도 영향을 줄 수 있음
        - `merged = batch_results | overrides`에서 `B04` 같은 중첩 `dict`는 새 참조로 교체되지만,
        - `overrides` 내부 객체를 외부에서 수정하면 공유 위험이 있음
- 병합/복사에 대한 스냅샷이 필요하다면 완전 격리를 지원하는 `copy.deepcopy()`를 사용할 것

- **실습 코드**

    ```python
    import copy

    base_cfg = {"B01": {"temp_c": 41.5}}
    patch_cfg = {"B01": {"temp_c": 45.0}}

    merged_shallow = base_cfg | patch_cfg
    patch_cfg["B01"]["temp_c"] = 99.0
    print("얕은 병합 후 공유 확인:", merged_shallow["B01"]["temp_c"])

    snapshot_deep = copy.deepcopy(base_cfg)
    base_cfg["B01"]["temp_c"] = 10.0
    print("deepcopy 후 스냅샷:", snapshot_deep["B01"]["temp_c"])
    ```

<br>

### 5.4 불변 복합 키와 가변 키 `TypeError`

- 복합 식별자를 딕셔너리 키로 쓸 때 해시 가능성 제약을 확인하는 실습
- 키는 해시값과 동등성(`__hash__`, `__eq__`)이 안정적이어야 함
    - `list`나 `dict`를 키로 쓰면 `TypeError`가 발생하므로 `list`나 `dict`는 키가 될 수 없음
    - 복합 키가 필요하면 `(모델명, 배치코드)` 형태의 불변 `tuple`을 사용함

- **실습 코드**

    ```python
    key_ok = ("V-Mini 2026", "B01")
    calibrated = {key_ok: 41.5}
    print("복합 키 조회:", calibrated[("V-Mini 2026", "B01")])

    for bad_key in (["B01"], {"code": "B01"}):
        try:
            _ = {bad_key: 1}
        except TypeError as exc:
            print("허용 불가 키:", type(bad_key).__name__, "->", exc)
    ```

<br>

### 5.5 순회 중 키 추가·삭제 회피

- 딕셔너리 반복 중에 구조를 변경해 `RuntimeError`가 나는 상황을 피하는 패턴
- 순회 중 새 키를 넣거나 기존 키를 삭제하면 해시 테이블 크기가 바뀔 수 있어 파이썬이 즉시 `RuntimeError`를 발생시킴
- 필터링, 순회 중 구조 변경은 딕셔너리 컴프리헨션으로 새 매핑을 만들어서 회피하는 편이 안전함

- **실습 코드**

    ```python
    raw_temps = {"B01": 41.5, "B02": 82.3, "B03": 54.2, "B04": 85.0}

    # 권장: 새 딕셔너리 생성(임계치 이하만 유지)
    safe_temps = {k: v for k, v in raw_temps.items() if v <= 80.0}
    print("필터링된 온도 맵:", safe_temps)
    ```

<br>

## 6. 챕터별 통합 실습

- **목적:**
    - 부품별 이슈 이력, 공급사·인증 메타, 추가 점검 항목을 결합할 때 누락 키 기본값 보완과 충돌 없는 병합이 가능한지 확인

- **실습 코드:**

    ```python
    product_meta = {
        "model": "AeroBrew Pro 2026",
        "market": "KR-220V",
        "compliance": {"KC": True, "CE": False, "hardness_ppm": 42.5},
    }
    issues_map = {
        "HTR-01": {"issue_id": "ISS-01", "severity": "HIGH", "supplier": "SUP-A", "open": True},
        "PMP-03": {"issue_id": "ISS-02", "severity": "MED", "supplier": "SUP-B", "open": True},
    }
    issues_map.setdefault("VLV-04", {"issue_id": "ISS-03", "severity": "LOW", "supplier": "SUP-C", "open": False})
    merged_issues = issues_map | {"PCB-05": {"issue_id": "ISS-04", "severity": "LOW", "supplier": "SUP-D", "open": False}}

    for code, info in merged_issues.items():
        print(product_meta["model"], code, info["issue_id"], info.get("supplier"), info["open"])
    ```

- **확인 결과:**
    - 제품 인증 메타와 4개 부품 이슈 맵이 하나로 통합되는지 확인
    - 누락된 `VLV-04` 항목이 기본값으로 채워지는지 확인