---
layout: page
lang: en
permalink: /en/materials/a01-01-04_ai-development-process
title: "End-to-End Development Process for AI Systems"
description: >-
    Explore the structured engineering lifecycle of AI/ML systems—from MLOps/LLMOps pipelines and foundation model adaptation to serving optimization, drift mitigation, and AI governance.
hide_description: false
categories: [materials, ai]
tags: [ai, llm]
recommended_posts: []
qna: true
---
* toc
{:toc}


> Unlike the traditional Waterfall model, this is a **Continuous Feedback Loop** process where **data, model, and operations pipelines work together organically**.
{: .yellow-quote}

<div class="insert-image">
    <img style="width: 700px;" src="/assets/images/contents/a01/{{page.lang}}/a01-01-04_ai-development-process-01.jpg">
    <span style="width: 760px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>


## 1. Problem Definition and Feasibility Assessment

- **Problem Formulation**
  - Translate ambiguous business requirements into measurable machine learning or deep learning tasks (classification, regression, ranking, generation, etc.)
  - Design a hybrid architecture combining models with rule-based engines and domain logic rather than relying on a model alone<br><br>

- **Diversifying Evaluation Metrics**
  - **Technical Metrics**:
    - **Accuracy**:
      - The proportion of correct predictions out of all predictions made
      - Intuitive, but can be distorted by majority-class bias on imbalanced datasets
    - **F1-score**:
      - The harmonic mean of Precision and Recall
      - Evaluates overall model performance on imbalanced datasets with very few positive or minority-class samples, such as defect detection or medical diagnosis
    - **NDCG (Normalized Discounted Cumulative Gain)**:
      - Used in search engines and recommendation systems
      - Measures ranking quality by assigning higher weights to relevant items appearing higher in the result list
    - **ROUGE / BLEU**:
      - Used primarily in translation (BLEU) and text summarization (ROUGE)
      - Evaluates generation quality based on n-gram overlap between reference texts and model outputs
    - **Perplexity (PPL)**:
      - A measure of uncertainty (effective branching factor) a language model experiences when predicting the next token
      - Lower values generally indicate stronger contextual prediction and fluency
    - **p99 Latency**:
      - Response time of the slowest 1% of inference requests
      - Identifies tail bottlenecks hidden by averages to help ensure real-time service reliability
    - **Throughput (TPS / Tokens per Second)**:
      - The number of requests or tokens the system processes successfully per unit of time
      - Evaluates serving infrastructure capacity under high-traffic loads<br><br>

- **Business Metrics**:
  - **ROI (Return on Investment)**:
    - The ratio of financial benefit generated (revenue growth or cost reduction) to total cost invested in AI models, infrastructure, and operations
  - **CVR (Conversion Rate)**:
    - The percentage of users exposed to AI outputs (such as recommendations or search results) who complete a target action, such as a purchase, click, or sign-up
  - **Task Time Reduction Rate**:
    - The percentage reduction in task completion time after adopting AI automation tools
    - Measures workforce productivity gains and manual effort savings
  - **Defect Detection Rate**:
    - The proportion of actual defective items in manufacturing or quality inspection that the AI vision or anomaly detection model correctly identifies
    - Directly tied to yield and quality risk management
  - **GPU Cost / Infrastructure Cost Cap**:
    - The upper cost limit for cloud or hardware resources used for model serving and periodic retraining
    - Controls operating expenses so AI systems do not erode business profitability<br><br>

- **Feasibility and PoC Design**
  - Review data availability, licensing, and privacy risks (such as GDPR or PII) upfront
  - Validate practical value early by building a baseline (heuristic or simple model) before investing in complex architectures

<br>

## 2. Data Engineering: A Data-Centric Approach

- Modern AI engineering has shifted toward **Data-Centric AI**: keeping code relatively stable while systematically improving data quality.

- **Data Ingestion and Pipelines**
  - Build ingestion pipelines for structured data (databases, sensors, ERP, MES) and unstructured data (text, logs, images, audio)
  - Separate real-time streaming pipelines (e.g., Kafka, Spark) from batch pipelines<br><br>

- **Data Cleaning and Data Quality**
  - Handle missing values and outliers, and apply feature scaling and encoding
  - Prevent Data Leakage by strictly enforcing a Temporal Split when dividing training and validation sets<br><br>

- **Feature Store and Version Control**
  - Adopt a Feature Store to prevent Training-Serving Skew
  - Track dataset and feature snapshot versions using tools such as DVC (Data Version Control)<br><br>

- **Labeling and Synthetic Data**
  - Prioritize labeling uncertain samples using Active Learning
  - Generate Synthetic Data with LLMs or diffusion models to address specialized domains and class imbalance

<br>

## 3. Model Development and Paradigm Selection

- Select the modeling approach that best fits the problem characteristics:
  - **Classical ML / Ensemble Models**: Tabular data, workflows requiring interpretability/explainability, and low-latency inference
  - **Deep Learning / Vision & Sequence Models**: High-dimensional unstructured data such as visual inspection, audio/signal processing, and time-series analysis
  - **Foundation Model (LLM / VLM) Adaptation**: Progressively apply prompt engineering, RAG (Retrieval-Augmented Generation), and fine-tuning (e.g., LoRA, QLoRA)<br><br>

- **Experiment Tracking and Hyperparameter Tuning**
  - Log code revisions, dataset versions, hyperparameters, and evaluation metrics systematically (e.g., MLflow, Weights & Biases)
  - Improve performance iteratively through Cross-Validation and Error Analysis

<br>

## 4. Model Validation and Packaging

- **Offline Evaluation and Regression Testing**
  - Evaluate generalization on a hold-out test set and domain-specific benchmarks
  - Run Regression Tests to verify there is no performance degradation against the current production model
  - Assess subgroup bias, Hallucination rates, and safety risks<br><br>

- **Model Packaging and Model Registry**
  - Package trained weights, pre/post-processing logic, and runtime dependencies into standardized artifacts (e.g., ONNX, TensorRT engines, container images)
  - Register model versions, metadata, and approval records in a Model Registry, then verify them in a Staging environment

<br>

## 5. Serving and Inference Optimization

- **Serving Architecture Selection**
  - Match the architecture to workload requirements: real-time online inference (REST/gRPC APIs with low latency and high concurrency), near-real-time streaming, or batch inference
  - For LLM and agent systems, integrate vector databases, Guardrails, and rate limiting<br><br>

- **Latency and Cost Optimization**
  - Reduce memory footprint and compute cost using Quantization, Pruning, and Knowledge Distillation
  - Apply Dynamic Batching, KV Cache optimization, and specialized inference engines (e.g., vLLM, TensorRT-LLM, Triton Inference Server)
  - Use Canary Deployment or Blue-Green Deployment for zero-downtime rollouts and rapid rollback

<br>

## 6. Monitoring, Drift Mitigation, and Continuous Improvement (MLOps / LLMOps Loop)

- **Operational Monitoring**
  - Monitor infrastructure metrics (GPU/CPU memory, p99 Latency, TPS, error rates) alongside model and business metrics (prediction distributions, user feedback, KPIs)
  - For LLM systems, track response quality, retrieval relevance (RAG), token usage, and inference costs<br><br>

- **Handling Data Drift and Concept Drift**
  - **Data Drift**: Shifts in input feature distributions compared to training data
  - **Concept Drift**: Changes in the underlying relationship (decision boundary) between inputs and targets
  - Trigger alerts when thresholds are exceeded, collect and label new data, and run automated or semi-automated retraining pipelines<br><br>

- **Human-in-the-Loop and Governance**
  - Incorporate Human-in-the-Loop review and approval for low-confidence predictions or high-stakes decisions
  - Integrate access control, data security, audit logs, and regulatory compliance across the entire lifecycle