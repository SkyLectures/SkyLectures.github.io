---
layout: page
lang: en
permalink: /en/materials/a01-05-01_generative-ai-overview
title: "Overview of Generative AI"
description: 
categories: [materials, ai]
tags: [generative-ai]
related_posts:
- /materials/S03-06-02-01_01-GenAiPrinciple
- /materials/S03-06-03-01_01-GenAiUseCases
- /materials/S03-06-04-01_01-TextGeneration
qna: true
---
- toc
{:toc}



## 1. What Is Generative AI?

- **Definition**
  - Unlike conventional AI that simply classifies or predicts data 
  - Learns from existing data 🡪 builds on learned patterns and information 
  - Responds to user prompts (instructions) 🡪 <span style="color: #C33;">**probabilistically generates new content**</span> such as text, images, code, and audio<br><br>

- **Key Drivers Behind Its Growth**

- **Major Advances in Computing Power (GPUs)**
  - GPUs (Graphics Processing Units), originally designed for rendering game graphics, evolved to process complex AI computations quickly and efficiently
  - Provided the physical compute foundation needed to train massive AI models

- **Accumulation of Internet Data for Training**
  - Widespread smartphone and internet adoption 🡪 vast volumes of text and images shared worldwide across websites, blogs, books, and news
  - Served as the massive "textbook" required for AI models to become capable

- **Emergence of the Transformer Architecture**
  - The Transformer architecture, introduced by Google in 2017, played a decisive role
  - Moved beyond reading sentences sequentially word-by-word, allowing models to capture full sentence context at once
  - Dramatically improved AI language understanding and generation capabilities

- **Integration of Intuitive Conversational Interfaces (UX)**
  - Released powerful AI technologies inside a familiar, messenger-style chat interface (e.g., ChatGPT)
  - Enabled non-coding general users and practitioners to adopt AI easily in daily workflows<br><br>

- **Comparison with Conventional AI**

    | Category | Analytical / Discriminative AI | Generative AI |
    |:-------------------|:-----------------------------------------------------------------------------------------|:-------------------------------------------------------------------------|
    | Core Objective | **Classification, detection, and prediction** of data | **Generation and summarization** of new content |
    | Key Algorithms | Decision Trees, Random Forests, Linear Regression, etc. | Transformers, Diffusion Models, etc. |
    | Workplace Examples | - Equipment failure prediction from process data (PdM)<br>- Root-cause detection of yield defects from sensor data | - Summarizing meeting notes, drafting emails<br>- Generating Excel macro code from natural language |
    | Output Characteristics | Numbers, probabilities, binary pass/fail<br>(usually has a ground-truth answer) | Text, images<br>(no single fixed answer; depends on context) |
        
<br>

## 2. Key Characteristics of Generative AI

- **Dependence on Large-Scale Data**
  - Massive volumes of training data are essential for producing high-quality outputs
    - Data types vary by target modality, including text documents, images, music files, and video data

- **Potential Bias**
  - Biases embedded in training data may be reflected in generated outputs<br><br>

- **Pattern Recognition**
  - During training, AI models capture complex patterns, structures, and rules within data
    - Text data 🡪 learns word order, grammar rules, and semantic relationships
    - Image data 🡪 learns visual features, textures, and styles<br><br>

- **Creation of New Content**
  - Generates entirely new content based on learned patterns, guided by user prompts or specific conditions
  - Rather than merely copying or modifying existing data, it produces novel outputs derived from learned representations<br><br>

- **Multi-Format Output Generation**
  - Produces diverse content formats spanning text, images, audio, video, 3D models, and software code<br><br>

- **Continuous Evolution**
  - Active research and development continue rapidly
  - Capabilities and practical applications are steadily expanding

<br>

## 3. Types of Generative AI (by Output Modality)

- **Text Generation AI**
  - Generates natural prose, stories, poetry, translations, summaries, and chatbot conversations
  - Examples: ChatGPT, Gemini, Claude

- **Image Generation AI**
  - Creates new images from text descriptions or edits and transforms existing images
  - Examples: DALL-E, Midjourney, Stable Diffusion

- **Audio Generation AI**
  - Generates music, synthesized speech, and sound effects
  - Examples: MuseNet, Jukebox, ElevenLabs

- **Video Generation AI**
  - Generates new videos from text or images, or edits existing video footage
  - Example: [Google Gemini (Web)](https://gemini.google.com/app){: target="_blank"} (using video generation)

    > **Prompt**<br><br>Depict a mountain temple surrounded by vivid autumn foliage under a crisp, deep-blue autumn sky. Base the architecture on a traditional Korean temple, and show a young woman visiting the temple greeting a monk with a gentle bowed palm salute in front of the main hall (Daeungjeon).
    {: .yellow-quote}

    <div class="insert-image" style="width: 1000px;">
        <video width="100%" controls>
            <source src="{{ '/assets/videos/gemini_generated_video_20261118_001_web.mp4' | relative_url }}" type="video/mp4">            
        </video>
        <span class="caption">(Source: Sky Lectures / AiDALab, Generated by AI (Gemini))</span><br>
    </div>

- **Code Generation AI**
  - Generates programming code from natural-language descriptions
  - Example: [Google AI Studio](https://aistudio.google.com/apps){: target="_blank"}

    <div class="insert-image" style="width: 1100px;">
        <img src="/assets/images/contents/a01/a01-05-01_generative-ai-overview-01.png" style="border: 1px solid lightgray;">
        <span class="caption">(Source: Sky Lectures / AiDALab, Captured the screen directly worked on in Google AI Studio)</span><br>
    </div>

- **3D Model Generation AI**
  - Generates 3D models from text or image inputs

- **Protein Structure Prediction AI**
  - Predicts novel protein structures from biological data
  - Example: AlphaFold (protein structure prediction AI)<br><br>
        ![Protein structure prediction AI AlphaFold](https://image.dongascience.com/Photo/2021/07/0aaa6b7312638967d3ccd5b59b3e804f.JPG){:width="700"}<br>
        (The appearance of the protein structure predicted by 'AlphaFold 2'. Courtesy of DeepMind.)

<br>

## 4. Application Domains of Generative AI

<div class="info-table">
<table style="width: 1000px">
    <thead>
        <th style="width: 190px;">Domain</th>
        <th style="width: 810px;">Use Cases</th>
    </thead>
    <tbody>
        <tr>
            <td><b>Content Creation</b></td>
            <td class="td-left">
                <span style="line-height: 1.8rem;">
                Automates and streamlines text and media production such as marketing copy, blog posts, and social media content<br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>Text Generation:</b> GPT, ChatGPT, Claude, Gemini, Perplexity, etc. <b>🡪 Email drafting, scripts, article generation</b><br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>Image Generation:</b> DALL·E, Midjourney, Stable Diffusion, Imagen, etc. <b>🡪 Illustrations, typography, design</b><br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>Music Generation:</b> Fugato, V2A, JASCO, Suno, Udio, etc. <b>🡪 AI composition, music editing</b><br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>Video Generation:</b> Sora, Runway, Synthesia, etc. <b>🡪 AI video editing, virtual avatars</b><br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>3D Modeling:</b> NVIDIA GET3D <b>🡪 3D assets for games and VR</b><br>
                </span>
            </td>
        </tr>
        <tr>
            <td>Design</td>
            <td class="td-left">Generates new logos, ad visuals, and product concepts to inspire designers and speed up workflows</td>
        </tr>
        <tr>
            <td>Entertainment</td>
            <td class="td-left">Supports creative production by generating film scripts, game assets, and music</td>
        </tr>
        <tr>
            <td>Software Development</td>
            <td class="td-left">
                <span style="line-height: 1.8rem;">
                Improves developer productivity through code autocompletion and snippet generation<br>
                &nbsp;&nbsp;&nbsp;&nbsp;🞄 <b>Code Generation:</b> GitHub Copilot, CodeWhisperer <b>🡪 Coding assistance, automated code generation</b>
                </span>
            </td>
        </tr>
        <tr>
            <td>Education</td>
            <td class="td-left">Generates personalized learning materials, quizzes, and explanations to enhance learning outcomes</td>
        </tr>
        <tr>
            <td>Healthcare</td>
            <td class="td-left">Being actively researched for drug discovery and diagnostic assistance</td>
        </tr>
        <tr>
            <td>Finance</td>
            <td class="td-left">Applicable to financial market forecasting and risk management</td>
        </tr>
    </tbody>
</table>
</div>

<br>

## 5. Advantages of Using Generative AI

- **Higher Productivity:** Dramatically reduces content production time
- **Enhanced Creativity:** Enables brainstorming and rapid experimentation across styles
- **Personalization:** Tailors outputs to individual user preferences and data
- **Cost Reduction:** Supports large-scale content production with minimal manual intervention

<br>

## 6. Limitations and Ethical Challenges

- **Reliability Issues:** Potential to generate inaccurate or fabricated information (hallucinations)
- **Copyright Concerns:** Disputes over plagiarism or unauthorized reuse when models train on existing content
- **Risk of Misuse:** Deepfakes, disinformation, and automated abuse
- **Bias:** Biases present in training data can carry over into generated outputs

<br>

## 7. Future Outlook

- Becoming established as a core creative assistant for humans
- <span style="color: red;">Collaboration with creative professionals (writers, designers, developers)</span> is expected to grow further
- Expected to integrate across diverse industries (education, healthcare, entertainment, etc.) to deliver <span style="color: red;">hyper-personalized services</span>