---
layout: page
lang: kr
permalink: /kr/materials/d01-02-11_function_beginner
title: "함수"
description: >-
    자주 쓰는 계산이나 검사를 한 이름으로 묶어 만들고, 인자를 넘겨 결과를 돌려받는 방법을 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 6. 함수

- **함수(Function) 개요**

    - **함수의 개념**
        - 함수(Function)는 특정 작업을 수행하는 코드 블록을 말합니다. 
        - 프로그래밍에서의 함수는 마치 수학의 함수처럼, 입력을 받아서 정해진 연산을 수행한 후 결과를 반환하는 역할을 합니다.
        - 함수는 프로그래밍에서 코드의 효율적인 관리, 재사용, 구조화 및 유지보수를 위한 핵심적인 도구입니다.

    - **핵심 아이디어**
        - 코드의 묶음: 여러 줄의 코드를 하나의 의미 있는 단위로 묶어 놓은 것
        - 재사용성: 한번 정의된 함수는 필요할 때마다 여러 번 호출하여 동일한 코드를 반복해서 작성할 필요가 없음
        - 모듈화 및 가독성 향상: 복잡한 프로그램을 여러 개의 작은 함수로 나누어 작성하면 코드의 구조가 명확해지고 이해하기 쉬워짐
        - 유지보수 용이성: 특정 기능에 대한 코드가 함수 안에 격리되어 있어, 해당 기능을 수정해야 할 때 함수 내부만 변경하면 됨

    - **함수의 주요 구성 요소**
        - 정의(Definition)
            - 함수를 만들고 그 기능을 정의하는 부분
            - 함수 이름, 입력(매개변수), 수행할 코드 블록, 출력(반환 값) 등을 포함
        - 호출(Call)
            - 정의된 함수를 실제로 실행하는 행위
            - 함수 이름과 필요한 입력 값(인수)을 전달하여 함수를 실행
        - 매개변수(Parameter)
            - 함수를 정의할 때 입력으로 받을 값을 나타내는 변수
        - 인수(Argument)
            - 함수를 호출할 때 실제로 전달하는 값
        - 반환 값(Return Value)
            - 함수가 작업을 수행한 후 호출한 곳으로 돌려주는 결과 값
            - 반환 값이 없을 수도 있음

    > - 비유하자면...
    >   - 함수: 요리 레시피
    >   - 매개변수: 레시피에 필요한 재료
    >   - 인수: 실제로 사용하는 재료의 양
    >   - 반환 값: 완성된 요리
    {: .common-quote}

- **함수의 예시 (Python 기준)**

    ```python
    def add(a, b):  # 함수 정의: 이름은 'add', 매개변수는 a, b
    result = a + b
    return result  # 결과 값 반환

    sum_result = add(5, 3)  # 함수 호출: 인수 5와 3을 전달
    print(sum_result)  # 출력: 8
    ```

- **함수 실습 예제**

    - **함수의 선언 방법**

        ```python
        def 함수이름(인자1, 인자2, ...):
            코드들
            return 결과값
        ```

    - **함수 선언과 사용**

        ```python
        # 함수 선언
        def add_number(n1, n2):
            result = n1 + n2
            return result

        def add_text(t1, t2):
            print(t1 + t2)

        # 함수 사용
        answer = add_number(5, 10)
        print(answer)

        text1 = '안녕하세요~'
        text2 = '만나서 반갑습니다.'
        add_text(text1, text2)
        ```

    - **함수 호출 시 인자의 전달 순서 및 전달 인자 지정방법**

        ```python
        add_text(text2, text1)
        add_text(t2=text2, t1=text1)
        ```

    - **함수 선언 시 인자의 기본값 설정방법**

        - 함수 선언 시 인자의 기본값 설정할 때, 기본값이 설정된 인자는 뒤쪽에 위치해야 합니다.

            ```python
            def add_number(n1=100, n2=200):
                result = n1 + n2
                return result

            result = add_number(30)
            print(result)

            result = add_number(20, 30)
            print(result)

            result = add_number()
            print(result)            
            ```

            ```python
            # 잘못된 기본값 설정의 예
            def add_number(n1=100, n2):
                result = n1 + n2
                return result
            ```

            ```python
            # 올바른 기본값 설정의 예
            def add_number(n1, n2=100):
                result = n1 + n2
                return result

            result = add_number(30)
            print(result)
            ```

    - **함수의 결과값의 다중 반환**

        ```python
        def reverse(x, y, z):
            return z, y, x

        a, b, c = reverse(10, 20, 30)
        print(a, b, c)
        ```

        ```python
        result = reverse(10, 20, 30)
        print(result)
        print(type(result))
        ```

        ```python
        print(result[0])
        print(result[1])
        print(result[2])
        ```

        ```python
        r1, r2, r3 = reverse(1, 2, 3)
        print(r1)
        print(r2)
        print(r3)
        ```
