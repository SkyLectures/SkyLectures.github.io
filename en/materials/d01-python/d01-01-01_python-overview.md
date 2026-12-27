---
layout: page
lang: en
permalink: /en/materials/d01-01-01_python-overview
title: "Python Overview"
description: >-
    Learn what Python is, how it started, and what makes it unique.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
- toc
{:toc}


## 1. Origins of Python

- Created in 1990 in Amsterdam, Netherlands, by Guido van Rossum
- An interpreted language released in 1991
- Why was it created?
    > - **(2008, at the Google Developer Conference)**
    > - In December 1989, I was looking for a **"hobby"** project to keep me occupied during Christmas week.
    > - In 1999, I submitted a funding proposal to DARPA called *Computer Programming for Everybody* to define my goals for Python.
    > - Naturally, it is free and open source, so anyone can contribute to it.
    > - With readable, plain-English code, a good fit for everyday tasks, and fast development times, Python became a widely used<br> programming language.
    {: .yellow-quote}

<br>

## 2. Characteristics of Python

<div class="insert-image" style="text-align: center;">
    <img style="width: 900px;" src="/assets/images/contents/d01/{{page.lang}}/d01-01-01_python-overview-01.jpg">
    <span style="width: 800px;" class="caption">Key features of Python, generally speaking (Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

### 2.1 Who Actually Said Python Is Easy?

<div class="insert-image" style="text-align: center;">
    <img style="width: 900px;" src="/assets/images/contents/d01/{{page.lang}}/d01-01-01_python-overview-02.jpg">
    <span style="width: 800px;" class="caption">Who said Python was easy? (Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

### 2.2 For Beginners, Python Can Feel Like...

- A dynamic language—one of Python's signature strengths 🡪 <span style="color: #C33">a concept that makes little sense to newcomers</span>
- No need to worry about data types upfront 🡪 <span style="color: #C33">a mess you cannot easily untangle once things get complicated</span>
- Support for object-oriented, procedural, and functional styles 🡪 <span style="color: #C33">having to juggle habits from C, C++, C#, or Java</span>
- Strict indentation, tabs, and spaces… 🡪 <span style="color: #C33">much tighter code-formatting rules than people expect</span><br><br>

> **Why start with a reality check?**
> - Even so, Python is still <span style="color: #C33">**easier to get into than**</span> most other languages.
> - <span style="color: #C33">If a lesson does not click right away, you are not alone—**what you do not know, others do not know either.**</span>
> - No need to panic! Once you try it, it is still simpler than the alternatives.
{: .yellow-quote}


### 2.3 Taking Another Look at Python's Language Traits

- **Platform-independent language**
  - Designed to run across operating systems 🡪 <span style="color: #C33">well, mostly…</span>

- **Interpreted language**
  - Executes source code directly rather than requiring a separate compile step first 🡪 <span style="color: #C33">slower at runtime, but quick to test and use</span>

- **Object-oriented language**
  - Breaks a problem into components, defines each part's behavior and properties, and combines them into a program<br>
      🡪 <span style="color: #C33">in plain terms, a language with classes</span>

- **Dynamically typed language**
  - Resolves variable types at runtime 🡪 <span style="color: #C33">at least while typing code, you rarely have to babysit types</span>

<br>

## 3. Where Python Shines

> **Why is Python so common in AI and data science?**
{: .yellow-quote}

### 3.1 Adoption in South Korea

<span style="color: #383">( This section describes the situation in South Korea at the time. )</span>

- Released in 1991, yet it barely drew attention locally for years

    > An old Python book pulled from my shelf (published Jan 17, 1998)—bought in college and rarely opened<br><br>
    >   &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    >   <img src="/assets/images/contents/d01/d01-01-01_python-overview-03.jpg" style="height: 400px;">
    >   &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    >   <img src="/assets/images/contents/d01/d01-01-01_python-overview-04.jpg" style="height: 400px;">
    {: .gray-quote}

- Eventually, <span style="color: #C33">**after AlphaGo in 2016, interest in AI surged and local adoption largely followed global trends**</span>
- So why did it take off **abroad** in the first place?

### 3.2 Strengths in Data Science and AI

- Fast turnaround, approachable syntax, and practical ergonomics
- <span style="color: #C33">Built-in arbitrary-precision integers (beyond 64-bit) → widely useful in science and engineering</span>
- Rich ecosystem of libraries (especially strong for scientific and numerical work)
  - NumPy, Pandas, SciPy, scikit-learn, Matplotlib, and more<br>
        Covering heavy math, data visualization, and large datasets out of the box
- In science and engineering workflows
  - Teams repeatedly train models, run experiments on large datasets, and verify results
  - Interpreted execution plus mature libraries → lowers friction during research
- Together, these traits drove widespread adoption

### 3.3 Drawbacks of Python

- <span style="color: #C33">**It is slow**</span>
  - Because it is interpreted, code is read, parsed, and run step by step<br>
        → CPython extension modules: speed up hot paths by calling C/C++ routines<br>
        → Cython: a compiled superset that makes building CPython extensions easier
- **Weak native GUI support + limits in UI polish and environment setup**
  - Active community libraries aim to close the gap
  - Toolkits such as QtPy and Tkinter help fill in the blanks

- <span style="color: #C33">**Interpreted execution: a strength and a trade-off at once**</span>