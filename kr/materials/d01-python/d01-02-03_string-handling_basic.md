---
layout: page
lang: kr
permalink: /kr/materials/d01-02-03_string-handling_basic
title: "문자열 다루기"
description: >-
    유니코드 문자열(str)의 불변성과 인덱싱·슬라이싱부터 주요 메서드, f-string 포맷팅, 인코딩·디코딩까지 예제를 통해 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


> 파이썬에서 문자열(`str`)은 **유니코드 코드 포인트(문자)의 불변 시퀀스**를 가리킴<br>
> 기본 자료형 챕터에서 다뤘듯 단일 값처럼 취급되기도 하지만, 내부적으로는 인덱싱과 슬라이싱, 순회를 지원하는 시퀀스 성격을 함께 가짐
{: .yellow-quote}

<br>

## 1. 문자열 생성 및 리터럴 규칙

- 문자열은 따옴표(`'...'`, `"..."`)와 다중 행 리터럴(`"""..."""`)로 만듦

- **따옴표 종류:**
    - `'...'`, `"..."` 모두 같은 `str` 객체
    - 내부 인용부호 충돌을 줄이기 위해 혼용함

- **다중 행 리터럴:**
    - `"""..."""` 또는 `'''...'''`로 줄바꿈을 보존한 문자열을 만듦

- **원시 문자열(`r"..."`):**
    - 백슬래시(`\`) 이스케이프를 억제함
        - 정규식(\\d+)이나 경로 표기처럼 \가 빈번한 문자열에서 \\를 반복해 적는 번거로움과 오타를 줄이기 위해서

    - 정규식 패턴이나 경로 문자열을 적을 때 유용함 (단, 끝 글자가 단독 `\`인 경우는 예외)
        - 정규식 엔진이나 외부 도구가 해석할 메타문자를 파이썬 파서가 먼저 \n, \t 등으로 변형해 버리는 사고를 막아줌
        - 끝 글자가 단독 \일 때 예외인 이유:
            - r"abc\"처럼 쓰면 \"가 닫는 따옴표를 이스케이프하는지, 원시 문자열 끝의 \인지 문법 파서 수준에서 모호해져 SyntaxError가 발생함
            - 따라서 r"abc" + "\\"처럼 분리하거나 os.path 계열 경로 조합을 사용함

- **이스케이프 시퀀스:**
    - 백슬래시(\)와 결합해 줄바꿈·탭·따옴표·역슬래시 자체처럼 문자열 리터럴에 직접 쓰기 곤란한 제어 문자나 특수 문자를 표현하는 표기 규칙
    - `\n`(개행), `\t`(탭), `\\`(역슬래시), `\"`, `\'` 등을 사용<br><br>

- **예제 코드**

    ```python
    device_code = "VMINI-2026-B01"
    single = 'V-Mini 2026'
    quoted = '장비명: "V-Mini 2026"'
    raw_pattern = r"\d+\.\d+"
    note = """검증 대상: V-Mini 2026
    항목 1: 전압 확인 및 배터리 전압 측정
    항목 2: 센서 보정 및 모터 온도 확인"""

    print(type(device_code), type(single))  # <class 'str'> <class 'str'>
    print(len(device_code))                 # 14
    print(quoted)                           # 장비명: "V-Mini 2026"
    print(raw_pattern)                      # \d+\.\d+
    print(note)                             # 다중 행 문자열 출력

    lower_code = device_code.lower()
    print(lower_code)                       # vmini-2026-b01
    print(device_code)                      # VMINI-2026-B01 (원본 유지)
    ```

<br>

## 2. 불변성과 참조 동작

- **한 번 만들어진 문자열 객체는 제자리에서 수정(in-place mutation)할 수 없음 🡪 불변성(Immutability)**
    - 치환이나 대문자 변환 메서드를 호출하면 기존 문자열이 바뀌는 것이 아니라 **새 `str` 객체가 생성**됨
    
- **예제 코드**

    ```python
    s = "abc"
    s_upper = s.upper()

    print(s)            # abc (원본 유지)
    print(s_upper)      # ABC (새 객체)
    # s[0] = "X"        # TypeError: 'str' object does not support item assignment
    ```

<br>

## 3. 인덱싱과 슬라이싱

- 문자열은 문자(유니코드 코드 포인트)가 순서대로 놓인 시퀀스
    - **인덱싱:** 위치 번호로 한 글자를 꺼낼 수 있음 (`s[i]`)
        - **양수 인덱스:** 앞에서부터 `0, 1, 2, ...`
        - **음수 인덱스:** 뒤에서부터 `-1, -2, ...`

    - **슬라이싱:** 구간을 잘라낼 수 있음 (`s[start:stop:step]`)
        - `stop` 위치는 포함하지 않음
        - `start` 이상 `stop` **미만** 구간을 `step` 간격으로 추출
        - 추출 가능한 범위를 벗어나도 `IndexError` 대신 빈 문자열이나 가능한 범위까지만 반환함

    <div class="insert-image" style="text-align: center;">
        <img style="width: 700px;" src="/assets/images/contents/d01/{{page.lang}}/d01-02-03_string-handling-01.jpg">
        <span style="width: 740px;" class="caption">문자열의 인덱싱 위치 구조 (Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
    </div>

    ```python
    code = "LOT-2026-A01"

    print(code[0])          # L
    print(code[-3:])        # A01
    print(code[4:8])        # 2026
    print(code[::2])        # LT20-0
    print(code[::-1])       # 10A-6202-TOL

    lot_id = "VMINI-2026-B01"

    print("첫 글자:", lot_id[0])             # V
    print("마지막 글자:", lot_id[-1])        # 1
    print("연도 구간:", lot_id[6:10])        # 2026
    print("배치 코드:", lot_id[-3:])         # B01
    print("역순 확인:", lot_id[::-1])        # 10B-6202-INIMV
    ```

<br>

## 4. 자주 쓰는 문자열 연산과 메서드

- 검증 로그 앞뒤 공백 정리, 상태 접두사 제거, 포함 여부 확인(`in`), 구분자 기준 분할(`split`)에 쓰이는 핵심 도구

    | 영역           | 주요 연산 / 메서드                               | 역할 및 실무 포인트                                                                            |
    | :------------- | :----------------------------------------------- | :--------------------------------------------------------------------------------------------- |
    | 결합·반복      | `+`, `*`, `"sep".join(seq)`                      | 다수의 조각을 합칠 때는 반복 `+`보다 `join()`이 간결하고 효율적                                |
    | 공백·문자 제거 | `strip()`, `lstrip()`, `rstrip()`                | 양끝·좌·우의 공백이나 지정 문자 집합 제거(접두/접미 제거는 `removeprefix()`, `removesuffix()`) |
    | 검색·판별      | `in`, `find()`, `startswith()`, `endswith()`     | 포함 여부 확인(`find`는 미발견 시 `-1`), 접두·접미 검사                                        |
    | 치환·대소문자  | `replace(old, new, count)`, `lower()`, `upper()` | 부분 치환 및 정규화                                                                            |
    | 분할           | `split(sep, maxsplit)`, `splitlines()`           | 구분자 기준 분리, 줄 단위 분리                                                                 |

<br>

- **예제 코드**

    ```python
    raw_line = "  [WARN] sensor_01: temp=78.5C  \n"
    cleaned_01 = raw_line.strip()

    print(cleaned_01.removeprefix("[WARN]").strip())    # sensor_01: temp=78.5C
    parts = cleaned_01.split(":")
    print(parts[0].strip(), parts[1].strip())           # [WARN] sensor_01  temp=78.5C

    tokens = ["2026", "12", "25"]
    print("-".join(tokens))                             # 2026-12-25
    print(cleaned_01.replace("78.5", "80.0", 1))        # [WARN] sensor_01: temp=80.0C

    log_01 = "  [PASS] VMINI-2026-B01 | batt=25.2V | temp=41.5C  "
    log_02 = "  [WARN] VMINI-2026-B02 | batt=21.8V | temp=68.0C  "
    log_03 = "  [FAIL] VMINI-2026-B03 | batt=18.4V | temp=82.3C  "

    clean_02 = log_02.strip()
    print("공백 제거:", clean_02)

    no_tag_02 = clean_02.removeprefix("[WARN]").strip()
    print("태그 제거:", no_tag_02)

    print("FAIL 포함 여부:", "FAIL" in log_03)          # True
    print("B01 시작 여부:", clean_02.startswith("[WARN]"))  # True

    replaced_03 = log_03.strip().replace("82.3C", "79.0C")
    print("치환 결과:", replaced_03)

    # 구분자(|) 기준 앞부분만 확인(인덱싱으로 직접 접근)
    parts_01 = log_01.strip().split(" | ")
    print("첫 필드:", parts_01[0])
    print("두 번째 필드:", parts_01[1])
    ```

<br>

## 5. 문자열 포맷팅 (f-string 중심)

- 문자열 리터럴 앞에 f 또는 F를 붙여 중괄호 {} 안의 표현식 결과를 즉시 평가·삽입해 새 str 객체를 만드는 파이썬 포맷팅 문법
- 변수 값과 단위·소수점 자릿수를 한 줄 보고서 문자열로 조합할 때 주로 사용함
- 현재 실무에서는 가독성과 표현력이 높은 **f-string**을 기본으로 사용 중

- **가장 많이 쓰는 규칙**
    - **기본 삽입과 표현식 계산:**
        - {변수명}뿐 아니라 {temp + 5}, {code.upper()}처럼 식을 직접 넣을 수 있음
    - **소수점 자릿수 고정:**
        - :.1f, :.2f로 반올림된 고정 소수점 출력을 맞춤 (f"{voltage:.1f}V")
    - **정수 자릿수·0 채움:**
        - :02d, :04d로 선행 0을 붙여 배치 번호나 시퀀스 코드를 정렬함
    - **백분율 표기:**
        - :.2%는 값에 100을 곱한 뒤 %를 붙여 불량률·달성률을 표시함
    - **폭·정렬 지정:**
        - :<10, :>6, :^8로 컬럼 폭과 좌·우·가운데 정렬을 맞춤
    - **디버그용 출력(=):**
        - {x=}처럼 쓰면 x=25.2 형태로 변수명과 값을 함께 찍어 빠른 확인에 유리함
    - **중괄호 문자 그대로 출력:**
        - 리터럴 {, }가 필요하면 {{, }}로 두 번 겹쳐 출력

- **예제 코드**

    ```python
    device = "V-Mini 2026"
    error_rate = 0.01234
    seq = 7

    summary = f"{device} | #{seq:03d} | 불량률={error_rate:.2%}"
    print(summary)  # V-Mini 2026 | #007 | 불량률=1.23%

    model_name = "V-Mini 2026"
    batch_no = 2
    voltage = 21.8
    temp = 68.0
    is_pass = False

    report_line = (
        f"모델={model_name} | 배치={batch_no:02d} | "
        f"전압={voltage:.1f}V | 온도={temp:.1f}C | 합격={is_pass}"
    )
    print(report_line)
    ```

<br>

## 6. 인코딩·디코딩과 유니코드 주의점

- **인코딩/디코딩:**
    - 네트워크 전송이나 파일 입출력에서는
        - `str`을 `bytes`로 인코딩(`encode("utf-8")`)한 후 송신 또는 입력
        - 수신 후 `decode("utf-8")`로 복원함

    - **문자열 처리에서 인코딩(encoding)과 디코딩(decoding)을 쓰는 이유**
        - “사람·프로그램이 다루는 추상적 문자(str)”와 “하드웨어·네트워크·파일이 실제로 저장·전송하는 바이트(bytes)” 사이의 번역 계층이 필요하기 때문

        - **핵심 이유**
            - 저장·전송 매체는 바이트 단위:
                - 디스크 파일, 소켓, 시리얼 통신, HTTP 본문은 글자 개념을 모르고 0~255 범위의 바이트 열만 다룸
                - 따라서 str을 내보낼 때 encode()로 바이트화해야 함
            - 문자 집합·규칙의 명시:
                - 같은 글자라도 UTF-8, CP949/EUC-KR, ASCII 등 인코딩 규칙에 따라 바이트 표현이 다름
                - decode() 시 규칙을 맞춰야 한글 깨짐(UnicodeDecodeError나 오역)을 막을 수 있음
            - 외부 시스템·레거시 호환:
                - 구형 장비 로그, CSV/DB export, 다국어 API처럼 발신 측 인코딩이 고정된 데이터를 읽을 때 정확한 디코딩이 필수

- **정규화·길이 함정:**
    - `len("가")`는 `1`이지만,
    - 결합 문자(NFD)나 이모지 조합(ZWJ 시퀀스)은 `len()` 결과가 시각적 글자 수와 다를 수 있음
    - 외부 텍스트 비교·검색 전에는 `unicodedata.normalize()`를 고려함

- **예제 코드**

    ```python
    summary_kr = "VMINI-2026-B02: 온도경고"
    encoded_bytes = summary_kr.encode("utf-8")
    decoded_str = encoded_bytes.decode("utf-8")

    print(encoded_bytes, type(encoded_bytes))       # <class 'bytes'>
    print("바이트 길이:", len(encoded_bytes))
    print("복원 일치:", decoded_str == summary_kr)  # True
    ```

<br>

> - **실무에서 자주 하는 실수**
>   - **루프 내 누적 `+` 남용:**
>       - 수만 건 이상의 로그를 한 문자열로 모을 때는 리스트에 담았다가 `"\n".join(lines)`로 합치는 편이 안전함
>   - **문자열 내 `in`과 단어 경계 혼동:**
>       - `"err" in "error"`는 `True`이므로 토큰 단위 검사가 필요하면 분리 후 집합/리스트 비교나 정규식을 사용함
>   - **외부 입력의 `strip("abc")` 오용:**
>       - 인자로 준 문자를 **집합**으로 취급해 `"abc"` 순서와 무관하게 양끝에서 제거함
>       - 특정 접두·접미 문자열을 떼려면 `removeprefix()` / `removesuffix()`를 사용함
>   - **`strip()` vs `removeprefix()`:**
>       - 공백 정리는 `strip()`
>       - 앞머리 라벨 제거는 `removeprefix()`
>       - 와 같이 역할을 분리해 보여주면 실수가 줄어듦
>   - **비교 연산자 연계:**
>       - `"WARN" in log_02`는 문자열 포함 검사
>       - `clean_02 == log_02.strip()`는 내용 비교
{: .yellow-quote}


## 7. 챕터별 통합 실습

- **목적:**
    - 현장 리뷰 코멘트, 펌웨어 태그, Windows 지그 경로처럼 표기가 제각각인 문자열을 리포트·로그용 표준 포맷으로 손실 없이 정규화할 수 있는지 확인

- **실습 코드:**

    - **log 파일 내용**

        ```text
        # AeroBrew Pro 2026 | RIG-01 | FW-1.4.2 | KR-220V | hardness_ppm=42.5 | unit_cost_krw=148000
        2026-12-27T08:00:01Z | RUN=R01 | PART=HTR-01 | TEMP_C=93.1 | FLOW_ML_S=4.1 | POWER_W=1412 | STATUS=PASS | MSG=예열 정상; 목표 온도 도달
        2026-12-27T08:03:15Z | RUN=R02 | PART=NTC-02 | TEMP_C=92.8 | FLOW_ML_S=4.0 | POWER_W=1398 | STATUS=PASS | MSG=센서 오차 0.2C 이내
        2026-12-27T08:06:40Z | RUN=R03 | PART=PMP-03 | TEMP_C=88.9 | FLOW_ML_S=3.4 | POWER_W=1360 | STATUS=WARN | MSG=펌프 소음 증가; 유량 하한 근접
        2026-12-27T08:10:02Z | RUN=R04 | PART=VLV-04 | TEMP_C=96.4 | FLOW_ML_S=3.9 | POWER_W=1475 | STATUS=FAIL | MSG=ISS-01: 과열 임계치 초과; 밸브 응답 지연
        2026-12-27T08:14:28Z | RUN=R05 | PART=PCB-05 | TEMP_C=N/A  | FLOW_ML_S=0.0 | POWER_W=ERR  | STATUS=ERR  | MSG=ISS-04: 텔레메트리 패킷 누락
        REVIEW | 5 | KR-220V | 온도 안정적; 향이 깔끔함
        REVIEW | 2 | KR-220V | 펌프 소음 큼; 히터 지연
        REVIEW | 4 | FW-1.4.2 | 세척 간편, 물때 적음
        ```

    - **로그 파일 저장 코드**

        ```python
        from pathlib import Path

        # Windows 기준: Path(r"D:\AeroBrew\FW-1.4.2\rig_01.log")
        log_path = Path("AeroBrew/FW-1.4.2/rig_01.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)

        content = """# AeroBrew Pro 2026 | RIG-01 | FW-1.4.2 | KR-220V | hardness_ppm=42.5 | unit_cost_krw=148000
        2026-12-27T08:00:01Z | RUN=R01 | PART=HTR-01 | TEMP_C=93.1 | FLOW_ML_S=4.1 | POWER_W=1412 | STATUS=PASS | MSG=예열 정상; 목표 온도 도달
        2026-12-27T08:03:15Z | RUN=R02 | PART=NTC-02 | TEMP_C=92.8 | FLOW_ML_S=4.0 | POWER_W=1398 | STATUS=PASS | MSG=센서 오차 0.2C 이내
        2026-12-27T08:06:40Z | RUN=R03 | PART=PMP-03 | TEMP_C=88.9 | FLOW_ML_S=3.4 | POWER_W=1360 | STATUS=WARN | MSG=펌프 소음 증가; 유량 하한 근접
        2026-12-27T08:10:02Z | RUN=R04 | PART=VLV-04 | TEMP_C=96.4 | FLOW_ML_S=3.9 | POWER_W=1475 | STATUS=FAIL | MSG=ISS-01: 과열 임계치 초과; 밸브 응답 지연
        2026-12-27T08:14:28Z | RUN=R05 | PART=PCB-05 | TEMP_C=N/A  | FLOW_ML_S=0.0 | POWER_W=ERR  | STATUS=ERR  | MSG=ISS-04: 텔레메트리 패킷 누락
        REVIEW | 5 | KR-220V | 온도 안정적; 향이 깔끔함
        REVIEW | 2 | KR-220V | 펌프 소음 큼; 히터 지연
        REVIEW | 4 | FW-1.4.2 | 세척 간편, 물때 적음
        """

        log_path.write_text(content.strip() + "\n", encoding="utf-8", newline="\n")

        lines = log_path.read_text(encoding="utf-8").splitlines()
        review_lines = [line for line in lines if line.startswith("REVIEW |")]

        formatted_reviews = []
        for row in review_lines:
            _, score_s, market_s, body_s = [part.strip() for part in row.split("|", 3)]
            body_clean = body_s.replace(";", ",")
            formatted_reviews.append(f"[{market_s}][{score_s}점] {body_clean}")

        print("\n".join(formatted_reviews))
        ```

    - **작업 코드**

        ```python
        raw_reviews = [
            "  5 | KR-220V | 온도 안정적; 향이 깔끔함  ",
            "  2 | KR-220V | 펌프 소음 큼; 히터 지연  ",
            "  4 | FW-1.4.2 | 세척 간편, 물때 적음  ",
        ]
        jig_log_path = r"D:\AeroBrew\FW-1.4.2\rig_01.log"

        formatted = []
        for row in raw_reviews:
            score_s, market_s, body_s = [part.strip() for part in row.split("|", 2)]
            body_clean = body_s.replace(";", ",")
            formatted.append(f"[{market_s}][{score_s}점] {body_clean}")

        summary_text = "\n".join(formatted)
        wire_bytes = summary_text.encode("utf-8")
        print(jig_log_path)
        print(wire_bytes.decode("utf-8"))
        ```

- **확인 결과:**
    - 역슬래시 경로(`r""`)가 이스케이프 없이 보존됨을 확인
    - 구분자 치환 후 UTF-8 인코딩·디코딩 왕복 결과가 원문과 일치하는지 확인