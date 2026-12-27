---
layout: page
lang: jp
permalink: /jp/materials/a01-01-01_ai-overview
title: "AI 概要"
description: >-
    「AIとは何か」から始めて、AIの基本的な考え方を学びます。
hide_description: false
categories: [materials]
tags: [ai]
recommended_posts: []
qna: true
---
* toc
{:toc}


## 1. AIとは何か？

> - **よくイメージされるAIとは？**
>   - コンピューターを使って人間の知能を再現した仕組みのこと？
>   - 人間よりずっと高い能力を持ち、人類に大きな助けになることもあれば、大きな脅威にもなり得る存在？
> - とはいえ……「シンギュラリティ（技術的特異点）」が起きた後の未来の超AIならともかく、
>   - そうしたAIは<span style="color: #C33;">**今のところ実現できていません**</span>。
{: .yellow-quote}

### 1.1 AI 概要

<div class="insert-image" style="text-align: center;">
    <img style="width: 700px;" src="/assets/images/contents/a01/{{page.lang}}/a01-01-01_ai-overview-01.jpg">
    <span style="width: 760px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

> あいまいなイメージのままAIを捉えると、かえって仕事や現場で使いにくくなります。<br>
> 本やSFに出てくるような<span style="color: #C33;">**想像上のAIのイメージは、いったん脇に置いておきましょう**</span>。
{: .yellow-quote}

<br>

- **AIとは……**
    - 機械や電子機器、コンピューターなどの技術を使って、<span style="color: #C33;">**人が行う作業をまねて処理できる仕組み**</span>のことです。
        - **定義があいまいになりやすい理由**
            - **知能**そのものの定義がはっきりしていないため 🡨 まだ<span style="color: #C33;">**人間の知能について分かっていないことが多い**</span>ため、明確に言い切れないからです。
            - 何を指すかがはっきりしていないものを、そのまま作ることはできません。
        
        - そこで、**AIを作るアプローチ**は「**知能らしく見える動きをまねしてみよう！**」<span style="color: #C33;">**🡪 「人間の動きや振る舞いをまねしよう！」**</span>という方向へ向かいました。

    - 人間をまねるための方向性
        - 機械的・物理的な部分をまねる
        - それ以外の部分も…………なんとか工夫してまねてみる<br><br>

### 1.2 これまでに研究されてきたAI技術

- **今、身近によく見かけるAI技術は……**
    - ひとりの人間が持つ生得的・機械的な働きをまねたものです。

    <div class="insert-image" style="text-align: center;">
        <img style="width: 900px;" src="/assets/images/contents/a01/{{page.lang}}/a01-01-01_ai-overview-02.jpg">
        <span style="width: 840px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
    </div>

- **では、機械的ではない部分（考えるプロセス）はどうするのか？**
    - まだ確実な作り方は見つかっていません。
    - 知能とは何かも分からないのに、いきなり作れるわけがありません。
    - そのため、<span style="color: #C33;">**考えるプロセスについては別のやり方でう回するアプローチ**</span>がとられてきました。
    <br>
    - 考える中で起きている働きを細かく分ける
        - データ処理、判断・意思決定、予測、やり取り（言葉・コミュニケーション）、文章やコンテンツの作成など
    - それぞれの分野ごとに研究が進められてきました。
    - その中で近年とくに注目されているのが、Natural Language処理をベースにした<span style="color: #C33;">**LLM（Large Language Model）**</span>です。<br><br>


### 1.3 Natural Language処理技術とLLM
    
- ここで大切なのは、<span style="color: #C33;">**➜ 人間は社会的な生き物である**</span>ということです。
    - 人は小さな集まりから大きな社会や組織まで、世代を超えて知識や知恵を積み重ねることで文明をつくり、本能とは異なる知性を育ててきました。
    - その過程では、人と人とのやり取りや意思疎通が欠かせません。
    - そうしたコミュニケーションのために生まれたのが言葉、つまり<span style="color: #C33;">**Natural Language**</span>です。<br><br>

- **言葉（Natural Language）が生まれたことで……**
    - 人は自分の知識を整理してまとめる力をつけ、<span style="color: #C33;">**➜ 人間の考える営みそのものが言葉（Natural Language）を軸に形づくられるようになりました**</span>。
    - 言葉が生まれた意味
        - 生物としての進化はとてもゆっくり進みます ➜ 言葉が生まれたことで、人の歩みは一気に加速しました。
        - 言葉がなかった頃の考え方 ➜ 生き物の単純な反応に近いレベルにとどまります。
        - 言葉を使うようになって ➜ 知識を整理できるようになり、今のようなコミュニケーションが可能になりました。
    - <span style="color: #C33;">**人間の考える力は、体の仕組みをまねるだけでは実現できず、言葉をもとに成り立っています。**</span>

    - さらに、人間の知能や知性はいくつもの要素が重なっています。
        - ひとりの人が考え、身につける知能・知性
        - 人の集まりや社会の中で生まれる集合知
    - これら<span style="color: #C33;">**すべてをつなぐ要が言葉（Natural Language）**</span>です。
    - <span style="color: #C33;">**言葉（Natural Language）をコンピューターやAIが扱えるようになったことで、これまで計算や作業、予測が中心だった仕組みに、人が積み上げてきた文明や文化が反映され始めました。**</span>

    <div class="insert-image" style="text-align: center;">
        <img style="width: 900px;" src="/assets/images/contents/a01/{{page.lang}}/a01-01-01_ai-overview-03.jpg">
        <span style="width: 840px;" class="caption">(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
    </div>

<br>

> - AIは長い歴史を持っていますが、ここ数年の急拡大の中で、<span style="color: #C33;">**誤解や、抽象的・観念的すぎる捉え方**</span>も広まりがちです。
> - <span style="color: #C33;">**自分の仕事や目的に合う形で向き合うことこそが、AIを正しく理解し、使いこなす力や応用力を伸ばす近道**</span>です。
> - AIを専門的に研究する予定がないなら、<span style="color: #C33;">**全体の流れをつかむにとどめ、自分の業務でどう活かせるかを学ぶのがおすすめ**</span>です。
>   - 実際のAI分野は思われているより歴史が長く、研究テーマも今よく話題になる範囲よりずっと広がっています。
>   - 個人でそのすべてを追い切るのは大変なので、自分に必要な範囲にしぼって学ぶのがよいでしょう。
{: .pink-quote}