---
layout: page
lang: kr
permalink: /kr/materials/d01-02-01_variables
title: "값의 처리와 변수"
description: >-
    파이썬에서 리터럴과 연산으로 값을 다루고, 변수 바인딩·동적 타이핑·기본 자료형 변환의 핵심을 정리한 기초 입문 가이드입니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


> <span style="color: #C33">**아래에 나오는 용어들은 알아두면 좋겠지만 꼭 외어야만 하는 것은 아님**</span>
{: .pink-quote}

<br>

## 1. 프로그래밍이란?

> 컴퓨터에게 일을 시키기 위한 명령어들의 <span style="color: #C33">**순차적인**</span> 모음을 구성하는 작업
{: .yellow-quote}

<br>

- **프로그래밍의 본질:**
    - 입력 데이터 가공·처리 절차의 순차적 기술(입력 🡪 처리 🡪 출력)
    - **<span style="color: #C33">우리가 가지고 있는 데이터</span>를 <span style="color: #C33">우리가 원하는 형태</span>로 <span style="color: #C33">가공, 처리하는 과정</span>을 <span style="color: #C33">정리</span>하는 작업**
    - 우리가 데이터를 가지고 있고, 그 데이터를 특정 형태로 바꾸기를 원할 때, 바꾸는 과정을 몇 개의 명령어를 이용하여 규칙에 따라 순서대로 적어주면 끝
    - 그래서 프로그래밍 작업에서의 코드 구성은 <span style="color: #C00">**데이터 입력 → 데이터 처리 → 데이터 출력**</span>이라는 과정으로 이루어짐<br><br>

    <div class="insert-image" style="width: 800px;">
        <img src="/assets/images/contents/d01/{{page.lang}}/d01-02-01_variables-01.jpg">
        <span style="width: 780px;" class="caption">프로그래밍의 본질적인 개념 (Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span>
    </div>

<br>

- **첫번째 파이썬 프로그램**

    <div class="insert-image" style="width: 500px;">
        <img src="/assets/images/contents/d01/d01-01-03_variables-02.png">
        <span style="width: 490px;" class="caption">매우 단순해 보이지만 제대로 작동하는 프로그램임</span>
    </div>

    - **프로그램은 <span style="color: #C33">입력 🡪 연산 🡪 출력</span> 구조로 구성됨**

    - **코드를 입력과 출력으로 분리하기**
        - 위의 계산에서 사용된 1, 2 등의 `값`이 우리가 다룰 데이터
        - 데이터를 입력하려면 데이터를 담아둘 통이 필요함 🡪 `변수`가 필요함
            - 그냥 휙 던지면 컴퓨터는 그게 데이터인지 아닌지 모름
            - 이 통 안에 있는 것이 `데이터`임을 알려줌
                - 통의 내용물을 바꿔 담을 수 있는 것: 변수 🡪 `변경 가능한 값을 저장하는 이름표`
                - 뚜껑으로 봉인되어 바꿔담을 수 없는 것: 상수 🡪 불변 값

        - 여러 변수를 구분하기 위해서 이름이 필요함
            - 두 개의 숫자를 `입력 데이터`로 줄 것 🡪 변수도 2개 🡪 이름: `a, b`
                - a에는 1을, b에는 2를 던져 넣음
            - `출력 데이터`를 넣어줄 변수 🡪 이름: `c`

    - **처리순서 작성하기**
        - `a와 b를 더해주는 연산` 수행
        - 연산의 결과는 출력용 변수 c에 던져 넣기

    - **결과 출력**
        - 출력용 변수 c의 내용을 화면에 출력 🡪 `print`라는 함수 사용

        <div class="insert-image" style="width: 500px;">
            <img style="width: 500px;" src="/assets/images/contents/d01/d01-01-03_variables-03.png">
        </div>

    - **<span style="color: #C33">이 과정이 프로그래밍의 가장 기본적인 흐름</span>**
        - 아래의 내용이 이해가 잘 되지않을 경우, 여기까지만 이해해도 됨(점점 이해가 될 것임)<br><br>



## 2. 값(Value)의 처리

- 프로그래밍 언어는 모든 것을 값으로 처리함

### 2.1 리터럴(Literal)

- 프로그래밍 언어로 작성된 코드에서 값을 대표하는 용어
- 파이썬에서는 모든 것을 값으로 처리하며
    - 이러한 값은 정수, 부동 소수점 숫자, 문자열, 불린(Boolean, True/False) 등의 객체로 평가, 관리하고,
    - 이를 통해 결과를 출력함

    <div class="insert-image" style="width: 700px;">
        <img src="/assets/images/contents/d01/d01-01-03_variables-04.png">
        <span style="width: 680px;" class="caption">(주어진 모든 값이 그대로 실행(?)되고 그대로 결과가 되어 출력되는 것을 확인할 수 있음)</span>
    </div>

<br>

### 2.2 표현식(Expression)

- 프로그래밍 언어가 해석하는 하나 이상의 명시적인 값, 상수, 변수, 연산자들의 조합
    - 뒤에서 배울 함수(Function)도 실행하면 하나의 값이 되므로 함수를 조합하는 것도 표현식으로 인식함

- 여러 개의 값을 하나로 묶어서 처리하기 위한 방법
    - 리터럴은 단순히 하나의 값을 처리함

- 표현식을 평가(?)해서 실행할 때는
    - 우선순위 및 연관규칙에 따라 해석하여 실행되며
    - 평가 결과는하나의 값인 리터럴로 표현됨

- 표현식을 표시하기 위해서는 다음의 요소가 필요함
    - 피연산자(Operand): 일반적인 리터럴 값
    - 연산자(Operator): 피연산자를 평가하거나 계산하기 위한 요소
        - 단항 연산자(Unary): 하나의 연산자와 피연산자를 묶어서 처리하는 연산자
        - 이항 연산자(Binary): 하나의 연산자와 두 개의 피연산자를 묶어서 처리하는 연산자
        - 여러 개의 표현식은 괄호로 묶어서 처리

- 표현식의 처리 순서
    - 좌측에서 우측으로
    - 괄호를 만나면 최우선으로 처리

    <div class="insert-image" style="width: 700px;">
        <img src="/assets/images/contents/d01/d01-01-03_variables-05.png">
    </div>

<br>

### 2.3 조건식(Condition Expression)

- 표현식 중에서 특정 조건문 등에 제한적으로 사용되는 것
- 주로 if문이나 while문과 같은 특정 구문에서 사용되며, 조건이 평가되면 참(True)/거짓(False)의 결과로 처리됨
    - 조건의 판단이 필요한 경우에는 조건식을 사용하여 참(True)/거짓(False)으로 평가 후 처리하는 것이 좋음
- 파이썬에서는 다른 프로그래밍 언어와 달리 if구문과 같은 일반적인 조건문외에도 간결한 조건식을 활용하는 경우가 많음

    <div class="insert-image" style="width: 700px;">
        <img src="/assets/images/contents/d01/d01-01-03_variables-06.png">
        <span style="width: 680px;" class="caption">(if의 조건식("")을 평가하면 False가 되므로 실행결과는 False임)</span>
    </div>

<br>

## 3. 이름(Name)의 처리

- 파이썬 내의 객체들이 값으로 처리되고 난 후, 그 값들을 재사용하기 위해서는 이름(Name)을 사용함

- 프로그램의 작성이란
    - `값을 저장`하고 🡪 필요한 경우 `저장된 값을 읽어와서 계산`한 후 🡪 `다시 저장`해서 처리한다는 것<br><br>

- 이러한 **값들의 변화를 저장, 관리하는 기준**이 필요함 🡪 파이썬에서는 네임스페이스(Namespace)를 만들어서 관리

    > - **네임스페이스(Namespace)**
    >   - 모듈 단위로 이름을 관리할 수 있는 영역. 이름이 바인딩된 상태의 영역을 나타냄
    >       - 파이썬에서 프로그램을 작성하는 기준이 모듈이므로 모듈단위
    >   - <span style="color: #C33">**지역(Local)/전역(Global)/내장(Built-In) 네임스페이스**</span>의 3가지로 구성됨
    >       - 지역(Local) 네임스페이스: 함수 내부에서 바인딩된 이름
    >       - 전역(Global) 네임스페이스: 코드블록이 속한 모듈의 최상위 네임스페이스. 모듈 전체에서 사용가능
    >       - 내장(Built-in) 네임스페이스:<br>파이썬 인터프리터가 시작할 때 생성되어 실행이 중단되기 전까지 유지됨. 내장 모듈의 이름을 포함함
    >   - 네임스페이스는 **독립적으로 생성되고 유지**되며, 서로 다른 네임스페이스에서 동일한 변수나 함수 이름을 가질 수 있음
    >   - 네임스페이스와 유효범위를 이해하면 파이썬 프로그래밍에서 변수와 함수의 사용을 더욱 효율적으로 관리할 수 있음
    >   - **네임스페이스로 사용하는 이름은 프로그램 전체에서 유일해야 함**
    {: .yellow-quote}

<br>

- 이름을 구별해야 하므로 **식별자(identifier)**라는 개념을 사용함
    - 각 이름을 구별할 수 있도록 프로그램 내에서 식별자 별로 의미를 부여해서 지정함
    - 이름(식별자)으로 지정하는 요소
        - 변수(Variables), 함수(Function), 클래스(Class), 모듈(Module), 패키지(Package) 등
    - 변수를 제외하면 모두 객체로 사용됨 🡪 값으로 관리됨<br><br>

- 파이썬은 변수, 함수, 클래스 등에 대한 이름을 구별하지 않음 🡪 <span style="color: #C33">**명명규칙을 명확히**</span> 해서 각각을 이름으로 식별할 수 있어야 함

<br>

### 3.1 예약어(Keyword)

- <span style="color: #C33">**개발자가 직접 정의할 수 없고 프로그래밍 언어(파이썬 등)의 내부 문법규칙에서만 사용할 수 있도록 정의된 것**</span>

- **Keyword 모듈을 이용한 예약어 확인** <span style="color: #393">(아직은 코드의 내용에 대하여 신경쓰지 말것)</span>

    ```python
    import keyword
    import pprint

    pprint.pprint(keyword.kwlist, width=60, compact=True)

    print(keyword.kwlist)
    ```

<br>

- **Pretty print(pprint)**

    ```python
    import pprint

    help(pprint.pprint)
    ```

<br>

- **keyword로 변수를 정의할 경우**
    - 문법 오류로 처리

        ```python
        in = 1
        ```

<br>

- **모듈 내에 식별자 이름이 중복될 경우**

    - 동일한 모듈 내에서 동일한 이름으로 변수, 함수를 지정하면 동일한 이름으로 처리, 사용되므로 명확한 에러가 발생하지 않음
    - 이 이름을 호출해서 사용할 때 실행상의 예외(Run-time Error)나 다른 처리 결과가 발생함

        ```python
        import sys

        print(type(sys))
        sys = 100
        print(type(sys))
        ```

<br>

### 3.2 명명 규칙(Name Convention)

- 변수, 함수, 클래스, 모듈, 패키지 등 다양한 이름에 대한 명명 규칙을 처리하는 규약을 제공하고 이를 따라 이름을 정의하면 이름 간의 충돌을 예방할 수 있음
    - Naming Convention (명명 규칙):
        - 변수, 함수, 클래스, 상수, 파일 등의 이름을 짓는 규칙
        - 예: snake_case, camelCase, PascalCase, UPPER_SNAKE_CASE
    - Coding Convention / Style Guide (코딩 규약·스타일 가이드):
        - 명명 규칙을 포함한 들여쓰기, 공백, import 순서, 주석·독스트링, 줄 길이 등 전반적인 작성 기준
        - 예: 파이썬의 PEP 8

<br>

- **파이썬 권장 명명 규칙: 모듈, 패키지**

    - **모듈**
        - 모듈 이름은 짧아야 함
        - 전부 소문자로 작성할 것을 권장함
        - 가독성을 위해서 밑줄(_, Under Bar)를 사용할 수 있음<br><br>

    - **패키지**
        - 패키지 이름은 짧아야 함
        - 전부 소문자로 작성할 것을 권장함
        - 밑줄 사용을 권장하지 않음<br><br>

    - **클래스**

        - 클래스의 이름은 Capitalized Words 형식을 따르며 카멜 표기법(Camel Case)도 사용 가능함
            - **Capitalized Words** 형식
                - 모든 단어의 첫 글자를 대문자로 표기하고 나머지 글자는 소문자로 표기함
                - 띄어쓰기 없이 단어를 이어붙임
                - 예: DailyUserTable

            - **Camel Case 형식**
                - 모든 단어의 첫 글자를 대문자로 표기하고 나머지 글자는 소문자로 표기하되, 첫 번째 단어는 소문자로 시작함
                - 띄어쓰기 없이 단어를 이어붙임
                - 예: dailyUserTable
                
            - **Snake 표기법(= Under Score / Under Bar 표기법)**
                - 모든 글자를 소문자료 표기하고 단어 사이에 밑줄 문자 (_)를 사용하여 이름을 작성함
                - 주로 변수명이나 함수명을 작성할 때 사용되며, 가독성을 높이기 위해 단어를 구분하는데 유용함
                - 클래스의 이름을 위한 표기법으로는 권장하지 않음
                - 예: daily_user_table
                
        - Exception은 클래스이므로
            - 다른 클래스와 동일하게 Capitalized Words 형식을 적용하되
            - 맨 뒤는 "Error"로 끝내는 것을 권장함<br><br>

    - **상수, 변수, 함수, 메서드**

        - 변수, 함수와 메서드의 이름은 원칙적으로 소문자로 표기함
        - 가독성을 위해 밑줄 문자 단어(스네이크 표기법)로 쓰는 것을 권장함
        - 보호 속성이 요구될 때는 맨 앞에 '_'(Leading Underscore)를 추가적으로 붙임
        - 키워드와 동일한 변수명일 때는 맨 뒤에 '_'(Leading Underscore)를 추가적으로 붙임
        - 비공개 속성일 때는 맨 앞에 '__'(Double Underscore)를 붙임
        - 스페셜 속성일 때는 앞과 뒤에 '__'(Double Underscore)를 붙임
        - 모듈에서 정의되는 상수는 모두 대문자로 작성함(All Capitalized Words 형식)

<br>

### 3.3 변수(Variables)

- 파이썬에서의 변수는
    - 선언 시에 특정한 자료형을 배정하지 않음
    - 단순히 값을 보관하는 장소가 아니라 값들의 임시 저장 장소로만 사용함<br><br>

- 프로그램 내에서는
    - 변수는 이름으로 구별하고
    - 변수에는 값인 객체가 저장된 메모리 주소인 레퍼런스를 보관함
        - 레퍼런스만 저장하므로 자료형의 종류과 관계없이 쉽게 관리가 가능함<br><br>

- 변수의 정의
    - 변수에 이름을 부여할 때 처음 글자는 반드시 문자(알파벳, 한글도 포함)나 밑줄 문자가 위치함
    - 두 번째 글자부터는 문자, 숫자, 밑줄 문자를 조합해서 구성할 수 있음
    - 별도의 초기화 문법이 제공되지 않으므로 변수가 정의되면 이 변수에 반드시 어떠한 값이라도 할당해야 함

<br>

## 4. 주석(Comment)의 표기

> - **주석(Comment):**
>   - 프로그램 실행에 영향을 주지 않고, 코드의 의도나 동작을 설명하기 위해 소스코드 안에 적어 두는 메모
>   - 코드의 의도·제약·설계 결정을 남기고, 독스트링(docstring)은 모듈·함수·클래스의 공개 API 문서를 런타임에 보존하는 문자열
{: .yellow-quote}

<br>

- **주석의 문법과 유형**
    - **한 줄 주석(#):** 
        - #부터 줄 끝까지 주석으로 처리함
        - 문자열 리터럴 안의 #은 문자 그대로 취급됨

    - **블록 주석:**
        - 연속된 # 줄로 단락·알고리즘 단계나 불변식(invariant)을 묶어 설명함

    - **인라인 주석:**
        - 코드 뒤에 공백 두 칸 이상을 두고 #을 붙여 해당 줄의 맥락만 짧게 보충함

    ```python
    MAX_RETRY = 3  # 재시도 상한 (외부 API 일시 오류 대응)

    def compute_score(values: list[float]) -> float:
        """빈 리스트가 아니면 평균을 반환하고, 비어 있으면 0.0을 반환한다."""
        if not values:
            return 0.0
        # 이상치 제거는 전처리 단계에서 완료된 것으로 가정함
        return sum(values) / len(values)
    ```

    - **다중 행 주석 관례:**
        - 파이썬에는 별도의 /* ... */ 구문이 없음 🡪 여러 줄을 막을 때는 #을 이어 쓰는 것이 원칙
        - 큰따옴표/작은따옴표 세 개("""...""")로 감싼 블록
            - 주석이 아니라 문자열 리터럴
            - 선언 직후에 오면 독스트링(__doc__)이 됨

- **독스트링(Docstring):**
    - 파이썬 모듈, 클래스, 함수, 메서드의 선언 바로 아래에 오는 첫 번째 문자열 리터럴
    - 런타임의 __doc__ 속성에 보존됨
    - help()나 IDE·문서화 도구가 읽는 공식 설명

    ```python
    def normalize_ratio(part: float, total: float) -> float:
        """전체 대비 비율을 0.0~1.0 범위로 계산해 반환한다."""
        if total <= 0:
            return 0.0
        return part / total

    print(normalize_ratio.__doc__)
    ```

- **주석 vs 독스트링 vs 타입 힌트**

    | 구분 | 문법 | 런타임 보존 여부 | 주된 용도 |
    | :--- | :--- | --- | --- |
    | 주석 | # ... | 아니오 (토큰 단계에서 제거) | 왜 이렇게 구현했는지, 예외·제약·TODO 기록 |
    | 독스트링 | """...""" | 예 (`obj.__doc__`, `help()`) | 모듈·클래스·함수의 목적, 인자, 반환값, 예외 계약 |
    | 타입 힌트 | : int, -> float | 예 (`__annotations__`) | 정적 분석·IDE 검증·인터페이스 명시 |

<br>

## 5. 연산자(Operator)

- 값이나 객체에 대해 산술, 비교, 논리, 바인딩(대입) 등의 연산을 수행하는 기호 또는 키워드


### 5.1 산술 및 복합 대입 연산자

- **산술 연산자**
    - 숫자를 계산할 때 사용하는 가장 기본이 되는 **4칙연산** 기반의 연산자
    - 4칙연산 산술연산자: `+` (덧셈), `-` (뺄셈), `*` (곱셈), `/` (나눗셈)
    - **추가로 볼 연산자의 종류**
        - **나누기 구분:**
            - `/`: 소수점까지 나오는 실수 나누기
            - `//`: 몫만 구하는 정수 나누기
        - **나머지·거듭제곱:**
            - `%`는 나눈 뒤 남는 값
            - `**`는 거듭제곱

- **복합 대입 연산자**
    - “기존 변수 값에 계산한 결과를 다시 저장”하는 줄임 표현
    - `x += 3`은 `x = x + 3`과 같은 뜻 🡪 카운터나 누적 합계를 갱신할 때 자주 사용

- **예제 코드**

    ```python
    a = 10
    b = 3

    print("더하기:", a + b)          # 13
    print("빼기:", a - b)            # 7
    print("곱하기:", a * b)          # 30
    print("실수 나누기:", a / b)     # 3.3333333333333335
    print("몫:", a // b)             # 3
    print("나머지:", a % b)          # 1
    print("거듭제곱:", a ** b)       # 1000

    count = 5
    count += 3                       # count = count + 3
    print("누적 더하기:", count)     # 8

    count -= 2                       # count = count - 2
    print("누적 빼기:", count)       # 6

    count *= 2                       # count = count * 2
    print("누적 곱하기:", count)     # 12
    ```

### 5.2 비교 및 연쇄 비교

- **비교 연산자**
    - 두 값의 크고 작음이나 같음을 따져 bool(True 또는 False) 값을 반환
    - `==`, `!=`, `<`, `<=`, `>`, `>=`
    - **연산자의 종류**
        - **동등/부등:**
            - `==`(같다), `!=`(다르다)
            - 대입 기호 `=`와 혼동하지 않도록 주의
        - **크기 비교:**
            - `<`, `<=`, `>`, `>=`

- **연쇄 비교(chained comparison)**
    - 범위 조건을 수학 기호처럼 한 줄로 이어 적는 문법 (예: a < b < c)
    - `80 <= score < 90`처럼 가운데 기준 값을 한 번만 써서 구간을 표현할 수 있음

- **예제 코드**

    ```python
    score = 85

    print("85와 같은가:", score == 85)          # True
    print("90과 다른가:", score != 90)          # True
    print("80보다 큰가:", score > 80)            # True
    print("85 이상인가:", score >= 85)          # True
    print("80 미만인가:", score < 80)           # False

    is_in_range = 80 <= score < 90
    print("80 이상 90 미만인가:", is_in_range) # True
    ```    

### 5.3 논리 연산자와 단락 평가

- **논리 연산자**
    - 여러 조건을 합치거나 뒤집을 때 사용
    - **연산자의 종류**
        - **`and`:** 앞뒤 조건이 모두 *True* 일 때만 *True*
        - **`or`:** 둘 중 하나라도 *True* 이면 *True*
        - **`not`:** *True* 🡪 *False*, *False* 🡪 *True* 로 반전

- **단락 평가(short-circuit evaluation)**
    - 전체 결과가 이미 정해졌을 때 뒷부분을 굳이 따지지 않고 넘어가는 규칙

- **연산자 별 단락 평가 감각:**
    - **`and`:** 앞이 거짓(falsy)이면 뒤를 평가하지 않고 앞의 값을 그대로 반환
    - **`or`:** 앞이 참(truthy)이면 뒤를 평가하지 않고 앞의 값을 그대로 반환
    - **`not`:**
        - 단락 평가 대상이 아님
        - 피연산자의 진릿값을 반전해 `bool`(`True`/`False`)을 반환

- **예제 코드**

    ```python
    has_id = True
    has_ticket = False

    print("둘 다 충족:", has_id and has_ticket)     # False
    print("하나 이상 충족:", has_id or has_ticket)  # True
    print("반대:", not has_id)                      # False

    is_ready = False
    can_start = is_ready and (100 > 50)
    print("시작 가능:", can_start)                  # False
    ```

### 5.4 항등 연산자와 멤버십 연산자

- **항등 연산자**
    - 두 값이 “같은 객체인지” 확인
    - 값의 동등성(`==`)과 객체 동일성(`is`)을 혼동하지 않는 것이 중요함
    - **`is` / `is not`:**
        - `None` 여부를 확인할 때 가장 흔히 사용
        - 값 비교(`==`)와 구분해야 함

- **멤버십 연산자**
    - 문자열 안에 “특정 조각이 들어 있는지” 확인
    - **`in` / `not in`:**
        - 문자열 포함 여부(`"2026" in code`)로 먼저 익히면 쉬움

    ```python
    x = [1, 2]
    y = [1, 2]
    z = x

    print(x == y)         # True  (내용 동일)
    print(x is y)         # False (서로 다른 리스트 객체)
    print(x is z)         # True  (같은 리스트 참조)

    result = None
    print("값이 없는가:", result is None)          # True
    print("값이 있는가:", result is not None)      # False

    model_code = "V-Mini 2026"
    print("2026 포함:", "2026" in model_code)       # True
    print("PRO 미포함:", "PRO" not in model_code)   # True

    print("sensor_01" not in ["s02"])    # True
    ```

### 5.5 비트 연산자 및 조건식

- **비트 연산자**
    - 정수를 2진수로 놓고 자리별 연산을 수행
    - 일반 업무 계산보다 장비 상태 플래그나 저수준 제어에서 주로 사용
    - `&`(둘 다 1), `|`(하나라도 1), `^`(서로 다름), `<<`(왼쪽으로 자리 이동)

- **조건식**
    - 조건에 따라 두 값 중 하나를 한 줄로 고르는 문법
    - `참일_때_값 if 조건 else 거짓일_때_값` 형태로 사용
    - 간단한 값 선택에 편리함

    ```python
    a = 5   # 2진수 0101
    b = 3   # 2진수 0011

    print("비트 AND:", a & b)        # 1 (0001)
    print("비트 OR:", a | b)         # 7 (0111)
    print("비트 XOR:", a ^ b)        # 6 (0110)
    print("좌측 시프트:", b << 1)    # 6 (0110)

    temp = 30
    weather_label = "더움" if temp >= 28 else "보통"
    print("상태:", weather_label)    # 더움
    ```

- 비트 연산자와 조건식을 이용한 마스킹 예제
    - 마스킹(masking):
        - 비트 연산(`&`, `|`, `^` 등)으로 정수의 특정 비트 자리만 남기거나, 끄거나, 반전하기 위해 덧씌우는 패턴(마스크)을 적용하는 기법
        - 주로 사용되는 때
            - 레지스터·센서 상태 플래그의 개별 스위치를 읽거나 제어할 때
            - 권한/옵션 조합을 검사할 때
            - 하위 비트만 잘라내어 주소·필드를 추출할 때

    ```python
    # flags(0b0101, 10진수 5)에 비트 마스크 mask(0b0011, 10진수 3)를 적용해 상태 플래그를 추출·합성·반전·이동·판정하는 비트 마스킹 예제
    # flags의 각 비트 자리를 0b0011 마스크로 걸러내어 읽기(&), 켜기(|), 토글(^), 자리 이동(<<), 단일 비트 판정(if flags & 0b0001)을 수행함

    flags = 0b0101        # 5
    mask = 0b0011         # 3

    print(bin(flags & mask))    # 0b1 (AND): 두 비트 모두 1인 하위 2비트만 남김 (마스킹(추출))
    print(bin(flags | mask))    # 0b111 (OR): 마스크 자리에 해당하는 비트를 1로 강제 설정 (비트 켜기(설정))
    print(bin(flags ^ mask))    # 0b110 (XOR): 마스크 자리에 해당하는 비트를 뒤집음 (비트 토글(반전))
    print(bin(mask << 2))       # 0b1100 (좌측 시프트): 마스크 패턴을 상위 비트 위치로 이동

    status = "정상" if flags & 0b0001 else "점검필요"   # 플래그 검사: 최하위 비트(bit 0)가 켜져 있으면 "정상", 아니면 "점검필요"
    print(status)              # 정상
    ```
    - 코드 설명
        - bin():
            - 출력의 앞자리 0 생략
            - b0101로 적어도 bin()은 선행 0을 생략하고 0b1, 0b111처럼 출력함<br><br>

- **연산자 분류 요약**

    | 구분           | 주요 연산자                                           | 반환·동작 특징                                                  |
    | :------------- | :---------------------------------------------------- | :-------------------------------------------------------------- |
    | 산술           | `+`, `-`, `*`, `/`, `//`, `%`, `**`                   | 수치 계산(`/`는 `float`, `//`는 바닥 나눗셈)                    |
    | 대입·복합 대입 | `=`, `+=`, `-=`, `*=`, `/=`, `//=`, `%=`, `**=`, `:=` | 이름 바인딩·재바인딩(가변 객체는 제자리 변경 가능), 할당 표현식 |
    | 비교           | `==`, `!=`, `<`, `<=`, `>`, `>=`                      | `bool` 반환, 연쇄 비교(`a < b < c`) 지원                        |
    | 논리           | `and`, `or`, `not`                                    | 단락 평가(short-circuit) 수행, 피연산자 자체를 반환할 수 있음   |
    | 항등(동일성)   | `is`, `is not`                                        | 두 이름이 같은 객체(`id`)를 가리키는지 검사                     |
    | 멤버십         | `in`, `not in`                                        | 시퀀스·컬렉션·문자열 내 포함 여부 검사                          |
    | 비트           | `&`, `|`, `^`, `~`, `<<`, `>>`                        | 정수 비트 단위 연산(집합의 `&`, `|`, `^`, `-`도 유사하게 동작)  |
    | 조건식(삼항)   | `참값 if 조건 else 거짓값`                            | 표현식 수준 분기                                                |

    <br>

    > - **우선순위와 주의점**
    >   - **단항 부호 vs 거듭제곱:**
    >       - `-2 ** 2`는 `-(2 ** 2)`로 해석되어 `-4`가 됨
    >       - 음수 밑의 거듭제곱은 `(-2) ** 2`처럼 괄호를 명시함
    >   - **`is`는 `None`·싱글톤 검사 전용:**
    >       - 리터럴이나 작은 정수 캐싱 때문에 우연히 `is`가 참이 되는 사례를 믿고 값 비교에 사용하면 위험함
    >   - **복잡한 식은 괄호로 명시:**
    >       - `and`/`or` 혼용이나 비트·산술 혼합 식은 우선순위 암기보다 괄호로 의도를 드러내는 편이 유지보수에 유리함
    {: .yellow-quote}

<br>

## 6. Underscore(_)의 사용

- 공식·국제 표준표기는 Underscore 이며, 국내 현업/현장에서는 Underbar를 사용하기도 함

### 6.1 인터프리터 내에서의 마지막 값을 의미

```python
1 + 1
```

```python
_ + 2
```

```python
_ = 5
```

```python
_
```

### 6.2 무시하고자 하는 값을 처리할 때 사용

- 튜플 등의 데이터를 언패킹할 때 특정 값을 버리는 용도로 사용
- '* (Asterisk)'를 이용하여 여러 개의 값을 동시에 무시할 수도 있음

    ```python
    n_tuple = (1, 2, 3, 4, 5)
    a, b, c, _, e = n_tuple  # 4는 무시하고 1,2,3,5만 언패킹
    print(a, b, c, e)
    ```

    ```python
    a[0]
    ```

    ```python
    _
    ```

    ```python
    n_tuple = (1, 2, 3, 4, 5)
    a, *_, b = n_tuple  # 2,3,4를 무시하고 1과 5만 언패킹
    print(a, b)
    ```

    ```python
    _
    ```

- for문 안에서도 사용 가능

    ```python
    all_tuple = []
    tuple_1 = (1, 2)
    tuple_2 = (3, 4)
    all_tuple.append(tuple_1)
    all_tuple.append(tuple_2)

    all_tuple
    ```

    ```python
    for _, even in all_tuple:
        print(even)
    ```

    ```python
    _
    ```


### 6.3 숫자 리터럴의 자릿수를 구분할 때 사용

- 이때 _는 메모리에 입력되지 않음(숫자만 입력됨)

    ```python
    number = 100_000_000
    number_2 = 0x_5f_5e_100
    print(number, number_2)
    ```

### 6.4 네이밍에 활용

- **앞에 underbar가 하나 붙은 경우(ex: _variable)**
    - 모듈 내에서만 해당 변수/함수를 사용하겠다는 의미
    - 완전한 private은 아니기때문에 외부에서 접근하는데 문제는 없음. 단지 그런 의도를 전달하고자 할 뿐.
    - 외부 모듈에서 해당 모듈을 *를 이용하여 전체 임포트를 할 경우에는 앞에 _가 붙은 변수/함수는 임포트 하지 않음
    - 외부에 만든 파일을 임포트하는 예시는 여기에서는 생략함<br><br>

- **뒤에 underbar가 하나 붙은 경우(ex: variable_)**
    - 파이썬 키워드와 변수/함수명의 충돌을 피하기 위해 사용함
        - 예: list, print 같은 키워드를 변수/함수명으로 사용하고 싶을때

        ```python
        list_ = [1, 2, 3, 4, 5]

        def print_(args):
        print('hi')
        print(args)

        print_(list_)
        ```

<br>

- **앞에 underbar가 두 개 붙은 경우(ex: __variable)**
    - 네이밍 룰보다는 문법적인 요소에 가까움
    - **네임 맹글링(Name Mangling)**을 위해 사용함
        - 네임 맹글링을 당한 변수/함수는 본연의 이름으로는 접근할 수 없게 됨
        - 맹글링을 적용한 변수/함수는 _ 클래스명__ 형태로 이름이 변경됨<br><br>

    - **맹글링을 사용하는 경우**
        - **맹글링 Case 1:** 클래스의 속성값을 외부에서 접근하기 힘들게 할 때(private 화)

            ```python
            class TestClass:
                def __init__(self):
                    self.name = "홍길동"
                    self.age = 21
                    self.hobby = "도술쓰기"

            man = TestClass()
            print(man.name, man.age, man.hobby)

            class TestClass2:
                def __init__(self):
                    self.name = "홍길동"
                    self.age = 21
                    self.__hobby = "도술쓰기"

            man2 = TestClass2()
            print(man2.name, man2.age, man2.__hobby)
            ```

        - **맹글링 Case 2:** 하위 클래스가 상위 클래스의 속성을 오버라이딩 하는 것을 막을 때

            ```python
            class TestClass:
                def __init__(self):
                    self.name = "홍길동"
                    self.age = 21
                    self.hobby = "도술쓰기"

            class TestClass2(TestClass):
                def __init__(self):
                    super().__init__()
                    self.name = "한석봉"
                    self.age = 23
                    self.hobby = "글쓰기"

            man = TestClass2()
            print(man.name, man.age, man.hobby)

            class TestClass:
                def __init__(self):
                    self.name = "홍길동"
                    self.age = 21
                    self.__hobby = "도술쓰기"

            class TestClass2(TestClass):
                def __init__(self):
                    super().__init__()
                    self.name = "한석봉"
                    self.age = 23
                    self.hobby = "글쓰기"

            man = TestClass2()
            print(man.name, man.age, man.__hobby)
            ```

<br>

- **앞뒤로 underbar가 두 개씩 붙은 경우(ex: __ variable__)**
    - 파이썬이 특별히 정의한 변수나 함수에 사용되는 네이밍 룰
    - 직접 함수를 만들때는 사용할 수 없고 대부분 오버라이딩 할 때 사용함
    - 이 네이밍 룰이 적용된 함수는 매직 메소드(Magic Method) 또는 던더 메소드(Dunder Method, Double Underscore Method)라고 부름
    - 대표적인 예로 __ init__ 함수가 있음

    ```python
    class TestClass():
        # 앞뒤로 underbar가 두 개씩 붙은 경우
        def __init__(self):
            self.name = "홍길동"
            self.gender = "male"
            self.__age = 32     # 앞에 underbar가 두 개 붙은 경우

    man = TestClass()

    print(man.name)
    print(man.gender)
    ```

    ```python
    print(man.__age) # AttributeError 발생
    ```

    ```python
    print(dir(man))
    ['_TestClass__age', '__class__', '__delattr__', '__dict__', '__dir__', 
    '__doc__', '__eq__', '__format__', '__ge__', '__getattribute__', '__gt__',
    '__hash__', '__init__', '__init_subclass__', '__le__', '__lt__', '__module__', 
    '__ne__', '__new__', '__reduce__', '__reduce_ex__', '__repr__', '__setattr__', 
    '__sizeof__', '__str__', '__subclasshook__', '__weakref__', 'gender', 'name']
    ```

<br>

## 7. 챕터별 통합 실습

- **목적:**
    - 제품 마스터 상수·펌웨어 버전·시험 상태 메모가 서로 다른 수명과 별칭으로 관리될 때,
    - 값 교환과 재바인딩이 기준선(`TARGET_TEMP_C`, `MODEL_NAME`)을 훼손하지 않는지 확인함

- **실습 코드:**

    ```python
    MODEL_NAME = "AeroBrew Pro 2026"
    PRODUCT_CATEGORY = "스마트 드립 커피머신"
    TARGET_MARKET = "KR-220V"
    FW_VERSION = "FW-1.4.2"
    TARGET_TEMP_C = 93.0
    UNIT_COST_KRW = 148_000

    active_part = "HTR-01"
    measured_temp = 91.6
    rated_temp = 93.0
    measured_temp, rated_temp = rated_temp, measured_temp

    issue_state = None
    issue_state = "ISS-01: 예열 편차 관찰 중"
    model_ref = MODEL_NAME

    print(MODEL_NAME, PRODUCT_CATEGORY, TARGET_MARKET, FW_VERSION)
    print("참조 동일:", model_ref is MODEL_NAME, "| 스왑:", measured_temp, rated_temp, "| 상태:", issue_state)
    ```

- **확인 결과:**
    - `model_ref is MODEL_NAME`이 `True`로 유지됨을 검증
    - 스왑과 상태 갱신 후에도 제품 사양 상수(`93.0`, `148000`)가 변하지 않음을 검증