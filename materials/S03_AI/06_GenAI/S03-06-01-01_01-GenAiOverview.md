---
layout: page
title: "생성형 AI 개요"
subtitle: 
permalink: /materials/S03-06-01-01_01-GenAiOverview
description: 
categories:
    - materials
    - AI
tags:
    - 생성형AI
    - GenAI
    - Generative AI
related_posts:
    - /materials/S03-06-02-01_01-GenAiPrinciple
    - /materials/S03-06-03-01_01-GenAiUseCases
    - /materials/S03-06-04-01_01-TextGeneration
qna: true
---
* toc
{:toc}



## 1. 생성형 AI (Generative AI)란?

- **정의**
    - 단순히 데이터를 분류하거나 예측하는 기존의 AI와 달리
    - 기존의 데이터를 학습하여 🡪 학습된 패턴과 정보를 바탕으로 
    - 사용자의 프롬프트(지시어)에 따라 🡪 텍스트, 이미지, 코드, 오디오 등 <span style="color: #C33;">**새로운 콘텐츠를 확률적으로 생성**</span>해내는 인공지능 기술<br><br>

- **성장 배경**

    - **압도적인 컴퓨팅 파워(GPU)의 발전**
        - 게임 그래픽을 처리하던 GPU(그래픽 처리 장치)가 인공지능의 복잡한 연산을 빠르고 효율적으로 처리할 수 있게 발전
        - 거대한 AI 모델을 학습시킬 수 있는 물리적 기초 체력이 갖춰짐

    - **학습을 위한 인터넷 데이터의 축적**
        - 스마트폰/인터넷의 대중화 🡪 전 세계 사람들이 웹사이트, 블로그, 책, 뉴스 등에 쌓아놓은 방대한 텍스트와 이미지 데이터가
        - AI가 똑똑해지기 위해 필요한 엄청난 양의 '교재'가 됨

    - **트랜스포머 알고리즘의 등장**
        - 2017년 구글이 발표한 '트랜스포머(Transformer)' 아키텍처가 결정적 역할
        - 문장을 단어 단위로 순서대로 읽던 과거의 방식에서 벗어나, 문장 전체의 '맥락'을 단번에 파악할 수 있게 됨
        - AI의 언어 이해와 생성 능력이 비약적으로 상승

    - **누구나 쓰기 쉬운 대화형 인터페이스(UX)의 결합**
        - 거대한 AI 기술을 '메신저처럼 대화하는 채팅창(ChatGPT)' 형태로 출시
        - 코딩을 모르는 일반 대중과 실무자들도 일상 업무에 AI를 쉽게 도입할 수 있게 됨<br><br>

- **기존 일반 AI와의 비교**

    | 구분               | 분석형 AI (Analytical / Discriminative)                                                  | 생성형 AI (Generative)                                                   |
    |:-------------------|:-----------------------------------------------------------------------------------------|:-------------------------------------------------------------------------|
    | **핵심 목적**      | 데이터의 **분류, 판별, 예측**                                                            | 새로운 콘텐츠의 **생성 및 요약**                                         |
    | **주요 알고리즘**  | 의사결정나무, 랜덤 포레스트, 선형 회귀 등                                                | 트랜스포머(Transformer), 확산(Diffusion) 모델 등                         |
    | **현업 활용 예시** | - 공정 데이터 기반 설비 고장 예측 (예지보전)<br>- 센서 데이터를 통한 수율 불량 원인 탐지 | - 회의록 요약, 이메일 초안 작성<br>- 자연어를 통한 엑셀 매크로 코드 생성 |
    | **결과물의 특징**  | 수치, 확률, O/X (정답이 존재하는 경우가 많음)                                            | 문장, 이미지 (정답이 없고 맥락에 따라 다름)                              |
        
<br>

## 2. 생성형 AI의 주요 특징

- **대규모 데이터 의존성**
    - 고품질의 결과물을 생성하기 위해서 방대한 양의 학습 데이터가 필수
        - 데이터는 생성하고자 하는 콘텐츠의 유형에 따라 텍스트 문서, 이미지, 음악 파일, 비디오 데이터 등 다양할 수 있음

    - 잠재적인 편향성
        - 학습 데이터에 내재된 편향이 생성 결과물에 반영될 수 있음<br><br>

- **패턴 인식**
    - 학습 과정에서 AI 모델은 데이터 내의 복잡한 패턴, 구조, 규칙 등을 파악함
        - 텍스트 데이터 🡪 단어의 순서, 문법 규칙, 의미론적 관계 등을 학습
        - 이미지 데이터 🡪 시각적 특징, 스타일 등을 학습<br><br>

- **새로운 콘텐츠 생성**
    - 학습된 패턴을 기반으로, 사용자의 지시(프롬프트)나 특정 조건에 따라 완전히 새로운 콘텐츠를 생성함
    - 이는 단순히 기존 데이터를 복사하거나 변형하는 것이 아니라 학습한 내용을 바탕으로 창의적인 결과물을 만들어내는 것<br><br>

- **다양한 형태의 결과물 생성**
    - 텍스트, 이미지, 오디오, 비디오, 3D 모델, 소프트웨어 코드에 이르기까지 다양한 형태의 콘텐츠를 생성<br><br>

- **지속적인 발전**
    - 현재도 활발하게 연구 개발이 진행 중
    - 성능과 활용 범위가 꾸준히 확장되고 있음

<br>

## 3. 생성형 AI의 종류 (생성결과의 형태에 따름)

- **텍스트 생성 AI**
    - 자연스러운 문장, 소설, 시, 번역, 요약, 챗봇 대화 등을 생성함
    - 예: ChatGPT, Gemini, Claude

- **이미지 생성 AI**
    - 텍스트 설명을 기반으로 새로운 이미지를 생성하거나, 기존 이미지를 편집 및 변형함
    - 예: DALL-E, Midjourney, Stable Diffusion

- **오디오 생성 AI**
    - 음악, 음성 합성, 음향 효과 등을 생성함
    - 예: MuseNet, Jukebox, ElevenLabs

- **비디오 생성 AI**
    - 텍스트나 이미지를 기반으로 새로운 비디오를 생성하거나, 기존 비디오를 편집함
    - 예: [Google Gemini(Web)](https://gemini.google.com/app){: target="_blank"} (동영상 생성 기능 이용)

        > **프롬프트**<br><br>맑고 높은 파란 가을하늘과 울긋불긋 멋지게 물든 단풍으로 가득한 산속의 절의 모습을 표현해줘. 절의 형태는 한국 사찰의 모습을 기준으로 하고, 사찰을 방문한 젊은 여인이 절의 대웅전 앞에서 스님과 마주쳐 가벼운 합장으로 인사하는 모습을 영상으로 표현해줘.
        {: .yellow-quote}

        <div class="insert-image" style="width: 1060px;">
            <video width="100%" controls>
                <source src="{{ '/materials/S03_AI/videos/gemini_generated_video_20261118_001_web.mp4' | relative_url }}" type="video/mp4">            
            </video>
            <span class="caption">(Source: Sky Lectures / AiDALab)</span>
        </div>

- **코드 생성 AI**
    - 자연어 설명을 기반으로 프로그래밍 코드를 생성
    - 예: [Google AI Studio](https://aistudio.google.com/apps){: target="_blank"}

        <div class="insert-image" style="width: 1100px;">
            <img src="/materials/S03_AI/images/S03-06-01-01_01-002.png">
            <span class="caption">(Source: Sky Lectures / AiDALab)</span>
        </div>

- **3D 모델 생성 AI**
    - 텍스트나 이미지를 기반으로 3차원 모델을 생성

- **단백질 구조 예측 AI**
    - 생물학적 데이터를 기반으로 새로운 단백질 구조를 예측
    - 예: 단백질구조 예측 AI 알파폴드<br>
        ![단백질구조 예측 AI 알파폴드](https://image.dongascience.com/Photo/2021/07/0aaa6b7312638967d3ccd5b59b3e804f.JPG){:width="500"}<br>
        ('알파폴드2'가 예측한 단백질 구조의 모습. 딥마인드 제공)

## 4. 생성형 AI의 활용 분야

<div class="info-table">
<table style="width: 860px">
    <thead>
        <th style="width: 120px;">분야</th>
        <th style="width: 800px;">적용 사례</th>
    </thead>
    <tbody>
        <tr>
            <td><b>콘텐츠 제작</b></td>
            <td class="td-left">
                마케팅/광고 문구, 블로그 게시물, 소셜 미디어 콘텐츠 등 다양한 텍스트 콘텐츠를 자동 생성, 효율화<br><br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>텍스트 생성:</b> GPT, ChatGPT, Claude, Gemini, Perplexity 등 <b>🡪 이메일 작성, 시나리오, 기사 생성</b><br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>이미지 생성:</b> DALL·E, Midjourney, Stable Diffusion, Imagen 등 <b>🡪 그림, Typographic, 디자인</b><br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>음악 생성:</b> Fugato, V2A, JASCO, Suno, Udio 등 <b>🡪 AI가 작곡, 음악 편집</b><br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>영상 생성:</b> SORA, Runway, Synthesia 등 <b>🡪 AI 영상 편집, 가상 아바타 생성</b><br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>3D 모델링:</b> NVIDIA GET3D <b>🡪 게임, 가상현실용 3D 모델 생성</b><br>
            </td>
        </tr>
        <tr>
            <td>디자인</td>
            <td class="td-left">새로운 로고, 광고 이미지, 제품 디자인 등을 생성하여 디자이너에게 영감을 제공하고 작업 속도를 향상</td>
        </tr>
        <tr>
            <td>엔터테인먼트</td>
            <td class="td-left">영화 시나리오, 게임 에셋, 음악 등을 생성하여 창작 과정 지원</td>
        </tr>
        <tr>
            <td>소프트웨어개발</td>
            <td class="td-left">
                코드 자동 완성, 새로운 코드 스니펫 생성 등을 통해 개발 생산성을 향상<br><br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>코드 생성:</b> GitHub Copilot, CodeWhisperer <b>🡪 프로그래밍 보조, 자동 코드 생성</b>
            </td>
        </tr>
        <tr>
            <td>교육</td>
            <td class="td-left">맞춤형 학습 콘텐츠, 퀴즈, 설명 자료 등을 생성하여 학습 효과를 높임</td>
        </tr>
        <tr>
            <td>의료</td>
            <td class="td-left">신약 개발, 질병 진단 보조 등에 활용될 가능성 연구 중</td>
        </tr>
        <tr>
            <td>금융</td>
            <td class="td-left">금융 시장 예측, 위험 관리 등에 활용될 수 있음</td>
        </tr>
    </tbody>
</table>
</div>

<br>

## 6. 생성형 AI 활용의 장점

- **생산성 향상:** 콘텐츠 제작 시간을 대폭 단축
- **창의성 보완:** 아이디어 생성, 다양한 스타일 실험 가능
- **개인화 가능:** 사용자의 취향/데이터에 맞춘 결과 생성
- **비용 절감:** 사람의 개입 없이 대량 콘텐츠 생산 가능

<br>

## 7. 생성형 AI의 한계 및 윤리적 문제

- **신뢰성 부족:** 가짜 정보(할루시네이션) 생성 가능성
- **저작권 문제:** 기존 콘텐츠를 학습했을 경우 표절/도용 논란
- **악용 가능성:** 딥페이크, 허위정보 생성 등
- **편향 문제:** 훈련 데이터의 편향성이 결과물에 반영될 수 있음

<br>

## 8. 생성형 AI의 미래 전망

- 인간의 창작 보조 도구로 자리잡고 있음
- <span style="color: red;">창의적 직업군(작가, 디자이너, 개발자)과의 협업</span>이 더욱 활발해질 것으로 예상
- 다양한 산업(교육, 헬스케어, 엔터테인먼트 등)에 통합되어 <span style="color: red;">초개인화된 서비스</span>를 제공하게 될 것으로 예상