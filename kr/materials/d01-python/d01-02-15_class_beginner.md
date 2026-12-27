---
layout: page
lang: kr
permalink: /kr/materials/d01-02-15_class_beginner
title: "클래스"
description: >-
    데이터(속성)와 동작(메서드)을 하나로 묶어 객체(인스턴스)를 만들고 다루는 기초를 학습합니다.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 7. 클래스

- **클래스(Class) 개요**

    - **클래스의 개념**
        - 클래스(Class)는 객체(Object)를 만들기 위한 설계도 또는 틀입니다. 객체를 선언하기 위한 자료구조로서의 틀이라고 생각할 수 있습니다.
        - 클래스는 객체를 선언하기 위한 틀이므로 그 자체로는 사용할 수 없으며, 인스턴스 객체를 생성하여 사용합니다.
        - 현실 세계의 사물이나 개념을 프로그램 내에서 표현하기 위해 사용되며, 데이터(속성)와 기능(메서드)을 하나의 단위로 묶습니다.<br><br>
        - 클래스는 객체 지향 프로그래밍의 핵심 개념으로, 데이터와 기능을 묶어 현실 세계를 프로그램 내에 효과적으로 모델링하고, 코드의 재사용성과 유지보수성을 높이는 데 중요한 역할을 합니다.

    - **핵심 아이디어**
        - 객체 지향 프로그래밍(OOP)의 핵심: 클래스는 객체 지향 프로그래밍의 중요한 구성 요소입니다.
        - 데이터와 기능의 캡슐화: 관련된 데이터와 해당 데이터를 조작하는 기능을 하나의 클래스 안에 묶어 관리합니다.
        - 코드의 재사용성 및 확장성: 한번 정의된 클래스를 기반으로 여러 개의 객체를 생성할 수 있으며, 상속 등의 기능을 통해 코드를 확장하고 재사용하기 용이합니다.
        - 추상화: 복잡한 시스템을 단순화하여 모델링하고 이해하기 쉽게 만들어줍니다.

    - **클래스의 주요 구성 요소**
        - 속성(Attribute)
            - 클래스가 가지는 데이터 또는 상태를 나타내는 변수
            - 객체의 특징이나 정보를 저장(예: 자동차 클래스의 속성 - 색상, 모델, 속도)
            - 프로그래밍 언어에 따라 멤버(멤버변수, 클래스멤버)라고 표현하기도 함

        - 메서드(Method)
            - 클래스 내부에 정의된 함수
            - 객체의 행위 또는 기능을 나타냄
            - 객체의 속성을 조작하거나 특정 작업을 수행함
                - 예: 자동차 클래스의 메서드 → 가속하다, 멈추다, 경적을 울리다

        - 생성자(Constructor)
            - 클래스의 객체가 생성될 때 자동으로 호출되어 객체의 초기 상태를 설정하는 특별한 메서드
            - 일반적으로 '__ init__'이라는 이름을 사용함

        - 인스턴스(Instance)
            - 클래스를 기반으로 실제로 생성된 객체
            - 클래스는 설계도이고, 인스턴스는 그 설계도에 따라 만들어진 실체라고 생각할 수 있음

    > - 비유하자면...
    >   - 클래스: 자동차 설계도
    >   - 속성: 설계도에 명시된 차량의 색상, 모델, 엔진 종류 등
    >   - 메서드: 설계도에 명시된 가속 기능, 제동 기능 등
    >   - 객체(인스턴스): 설계도에 따라 실제로 만들어진 특정 자동차 (예: 빨간색 소나타)
    {: .common-quote}

- **클래스의 예시 (Python 기준)**

    ```python
    class Dog:
        def __init__(self, name, breed):
            self.name = name  # 속성
            self.breed = breed  # 속성

        def bark(self):  # 메서드
            print("멍멍!")

    my_dog = Dog("해피", "푸들")  # Dog 클래스의 인스턴스 생성
    print(my_dog.name)   # 객체의 속성에 접근
    my_dog.bark()      # 객체의 메서드 호출
    ```

- **클래스 실습 예제**

    - **클래스의 선언과 사용**

        ```python
        class MyClass:
            var = '안녕하세요'

            def sayHello(self):
                print(self.var)
        ```

        ```python
        obj = MyClass()
        print(obj.var)
        obj.sayHello()
        ```

    - **생성자와 소멸자**

        - **생성자**

            ```python
            class MyClass2:
                def __init__(self):
                    self.var = "안녕하세요"
                    print("MyClass2 인스턴스 객체가 생성되었습니다.")

            obj = MyClass2()
            print(obj.var)
            ```

        - **소멸자**

            ```python
            class MyClass3:
                def __init__(self):
                    self.var = "안녕하세요"
                    print("MyClass3 인스턴스 객체가 생성되었습니다.")

                def __del__(self):
                    print("MyClass3 인스턴스 객체가 메모리에서 제거됩니다.")

            obj = MyClass3()
            del obj
            ```

    - **클래스의 상속**

        ```python
        class Add:
            def add(self, n1, n2):
                return n1 + n2

        class Calculator(Add):
            def sub(self, n1, n2):
                return n1 - n2

        calc = Calculator()
        print(calc.add(1, 2))
        print(calc.sub(1, 2))
        ```

        ```python
        class Add:
            def add(self, n1, n2):
                return n1 + n2

        class Multiply:
            def multiply(self, n1, n2):
                return n1 * n2

        class Calculator(Add, Multiply):
            def sub(self, n1, n2):
                return n1 - n2

        calc = Calculator()
        print(calc.add(1, 2))
        print(calc.multiply(3, 2))
        print(calc.sub(1, 2))
        ```
