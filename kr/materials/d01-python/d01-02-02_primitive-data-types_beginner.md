---
layout: page
lang: kr
permalink: /kr/materials/d01-02-02_primitive-data-types_beginner
title: "파이썬 기본 자료형(입문)"
description: >-
    파이썬이 제공하는 기본 자료형(단일 값 중심 내장 타입)의 특징과 불변성, 실무 주의점을 핵심 예제 중심으로 빠르게 정리합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. 기본 자료형

- 데이터에는 여러 종류가 있습니다.<br>
1, 2, 3... 과 같은 자연수 뿐만 아니라 -1, -2.. 와 같은 음수를 포함한 정수의 개념도 있고.. 0.123, -2.532 외 같은 소수점을 가진 실수도 있습니다.<br>
점점 들어가면 제곱했을때 음수의 값을 가지는 허수를 포함한 복소수라는 것도 있죠.<br>
수치 데이터를 벗어나 a, b, c, d... 가, 나, 다, 라.. 와 같은 문자로 구성된 데이터도 있습니다.<br><br>

- 파이썬에서는 데이터의 형태를 직접 선언하지 않아도 됩니다.

    ```python
    a = 1               # 자연수(=양의 정수)
    b = -2              # 음의 정수
    c = 0.2             # 실수
    d = 3+5j            # 복소수 → 파이썬에서는 복소수 표현 시 i가 아니라 j를 사용함
    e = "Hello"         # 문자열(영어)
    f = "안녕하세요"     # 문자열(한글)
    ```

    ```python
    print(a)
    print(b)
    print(c)
    print(d)
    print(e)
    print(f)
    ```

    ```python
    print(a, ':', type(a))
    print(b, ':', type(b))
    print(c, ':', type(c))
    print(d, ':', type(d))
    print(e, ':', type(e))
    print(f, ':', type(f))
    ```

- 그런데 a, b, c, d, e.... 변수 명이 단조롭죠.<br>
프로그램이 점점 커지고 변수의 이름을 정의한 곳과 변수를 사용한 곳의 거리가 멀어질수록, 그리고 변수의 개수가 많아질수록 헷갈리기 시작합니다.<br>
그래서 변수의 명은 가능하면 쉽게 알아볼 수 있는 단어를 사용하시는 것이 좋습니다.<br><br>

- 변수의 이름은 기억하기 쉽고 구분하기 쉽게 작성하시면 됩니다.<br>
변수의 이름을 정할 때 반드시 따라야 하는 규칙같은 것은 없지만 각 언어에 따라, 또는 팀에 따라 권장하는 형태는 있습니다.<br>
혼자만 작성하고 보고 사용할 코드가 아니라면 언어별, 팀별로 권장하는 규칙을 따라주는 것이 협업에 도움이 되겠죠.

    ```python
    int_data_1 = 1
    int_data_2 = -2
    float_data = 0.2
    complex_data = 3+5j
    string_data_eng = "Hello"
    string_data_kor = "안녕하세요"
    ```
    ```python
    print(int_data_1)
    print(int_data_2)
    print(float_data)
    print(complex_data)
    print(string_data_eng)
    print(string_data_kor)
    ```

<br>

## 2. 집합 자료형

- 다음으로 지금까지 사용해 본 변수들이 하나가 아니라 여러 개가 모여서 구성된 데이터의 형태가 있습니다.<br>
리스트, 튜플, 딕셔너리가 그것입니다.

- **리스트(List)**

    - 리스트(List)는 대부분의 프로그래밍 언어에서 <span style="color: #C00">배열, Array라고 표현하는 것과 비슷</span>합니다.<br>
    - 배열은 동일한 형태(실수끼리, 문자열끼리... 등)의 데이터 여러 개가 순서대로 모여 있는 것을 말하지만 파이썬의 List는 꼭 <span style="color: #C00">동일한 형태가 아니어도 관계없습니다.</span><br>
    예를 들면 Java의 Collection 이란 것과 비슷하다고 볼 수 있습니다.(Collection이 무엇인지 몰라도 상관없습니다. 그냥 참고만 하세요.)<br><br>

    - 리스트의 데이터는 대괄호 [ ]로 둘러싸서 표시하며 내부의 데이터는 콤마( , )로 구분합니다.

        ```python
        list_1 = [1, 3, 5, 7, 9]
        list_2 = ['hello', 'good morning', 'a', 'b', 'c']
        list_3 = [2, 4, 'bye', [6, 8, 10], ['see', 'you', 'later']]
        ```

    - list_1에는 숫자만, list_2에는 문자열과 문자, list_3에는 숫자, 문자열, 또다른 리스트들이 들어가 있죠.<br>
    각각을 출력해보면 다 잘 인식되고, 처리되고 있습니다.

        ```python
        print(list_1)
        print(list_2)
        print(list_3)
        ```

    - 리스트 안의 데이터를 하나씩 지정하고 싶을때는 [x] 와 같은 형태로 사용하시면 됩니다.<br>
    [x]에서 x에는 리스트 안의 몇 번째 데이터를 사용할 것인지 지정하는 숫자가 들어가는데 이 때 숫자, 즉 인덱스는 0부터 시작합니다.<br>
    리스트 안의 리스트를 지정하여 그 안의 데이터를 사용하려면 한 단계 더 지정해 주시면 됩니다.

        ```python
        print(list_1[0])
        print(list_2[1])
        print(list_3[4][1])
        ```

    - print(list_3[4][1]) 의 의미는 list_3 변수에서 0, 1, 2, 3, 4에서 4, 즉 다섯 번째의 값인 ['see', 'you', 'later']를 지정하고, 그 안에서 0, 1 즉 두 번째의 데이터인 'you'를 지정한 것입니다.

- **튜플(Tuple)**

    - 튜플(Tuple)은 리스트와 비슷한데 리스트는 안에 들어있는 값을 바꿀 수 있는 반면에 튜플은 <span style="color: #C00">바꿀 수 없다</span>는 차이가 있습니다.<br>
    튜플의 데이터는 괄호 ( ) 로 둘러싸서 표시하며 안에 있는 데이터는 콤마( , )로 구분합니다.

        ```python
        list_4 = [1, 2, 3, 4, 5]
        tuple_1 = (1, 2, 3, 4, 5)

        print(list_4)
        list_4[2] = 10
        print(list_4)
        ```

        ```python
        print(tuple_1)
        tuple_1[2] = 10
        print(tuple_1)
        ```

    - 리스트와 달리 튜플에서는 안에 있는 값을 바꾸려고 하니 오류가 발생하는 것을 확인할 수 있습니다.


- **딕셔너리(Dictionary)**

    - 마지막으로 사전, 딕셔너리(Dictionary)라고 부르는 데이터의 형태가 있습니다.<br><br>

    - 딕셔너리의 데이터는 중괄호 { } 로 둘러싸서 표시하며 내부의 데이터는 콤마( , )로 구분합니다.
    - 딕셔너리의 데이터는 "키:값"의 형태를 가진 한 쌍의 요소로 구성되어 있습니다.
    - 리스트, 튜플과 달리 <span style="color: #C00">딕셔너리는 데이터에 인덱스가 지정되어있지 않습니다.</span>
    - "키:값"으로 구성된 데이터 쌍에서 "키"를 [ ] 안에 입력하여 원하는 데이터를 지정하고 사용합니다.<br><br>

    - <span style="color: #C00">딕셔너리의 키와 값에는 어떤 데이터라도 사용할 수 있습니다.</span><br>
    딕셔너리의 값에는 리스트, 튜플, 딕셔너리가 들어갈 수도 있습니다.<br>
    그런데 "키"라는 것은 단 하나를 지칭하기 위한 것이니까 여기에는 리스트와 같은 것을 지정하시면 안되겠죠.<br>
    그리고 리스트와 마찬가지로 딕셔너리도 내부의 값을 바꿀 수 있습니다.

        ```python
        dictionary_1 = {0:'False', 'a':"small A", "b":"small B", 'three':3, 'four':4, 1:['a', 'b']}
        print(dictionary_1)
        ```

        ```python
        print(dictionary_1[1])
        print(dictionary_1["a"])
        print(dictionary_1['four'])
        ```

        ```python
        dictionary_1["b"] = "alphabet small B"
        print(dictionary_1["b"])
        ```
