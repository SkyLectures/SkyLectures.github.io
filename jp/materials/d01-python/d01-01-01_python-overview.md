---
layout: page
lang: jp
permalink: /jp/materials/d01-01-01_python-overview
title: "Pythonの概要"
description: >-
    Pythonがどのような言語か、どのように生まれたか、どんな特徴があるかを分かりやすく解説します。
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
- toc
{:toc}


## 1. Pythonの成り立ち

- 1990年、オランダ・アムステルダムでグイド・ヴァンロッサム（Guido van Rossum）が開発を開始
- 1991年に公開されたインタプリタ型言語
- なぜ作られたのか？
    > - **（2008年、Googleデベロッパーカンファレンスにて）**
    > - 1989年12月、クリスマス休暇中に取り組める**「趣味」**のプログラムを探していました。
    > - 1999年、DARPAに「Computer Programming for Everybody」という資金提案書を出し、Pythonの目標をまとめました。
    > - もちろん無料かつオープンソースなので、誰でも開発や改善に参加できます。
    > - 英語に近い読みやすいコード、日常業務との相性の良さ、開発スピードの速さなどから、広く使われる<br> プログラミング言語になりました。
    {: .yellow-quote}

<br>

## 2. Pythonの特徴

<div class="insert-image" style="text-align: center;">
    <img style="width: 900px;" src="/assets/images/contents/d01/{{page.lang}}/d01-01-01_python-overview-01.jpg">
    <span style="width: 800px;" class="caption">一般的に言われるPythonの主な特徴 (Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

### 2.1 「Pythonは簡単」って誰が言ったの？

<div class="insert-image" style="text-align: center;">
    <img style="width: 900px;" src="/assets/images/contents/d01/{{page.lang}}/d01-01-01_python-overview-02.jpg">
    <span style="width: 800px;" class="caption">Pythonが簡単だなんて、誰が言ったんだ？ (Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span><br>
</div>

### 2.2 初心者にとってのPythonは…

- Pythonの強みである動的言語 🡪 <span style="color: #C33">始めたばかりの頃はピンとこない特徴</span>
- 型を気にしなくてよい 🡪 <span style="color: #C33">複雑になって絡まると収拾がつかなくなることも</span>
- オブジェクト指向・手続き型・関数型の要素に対応 🡪 <span style="color: #C33">C / C++ / C# / Javaなどの感覚まで気になりがち</span>
- インデントやタブ、スペースが厳しい… 🡪 <span style="color: #C33">うわさとは違い、コードの見た目をかなり厳しく管理</span><br><br>

> **最初にちょっと脅かす理由は？**
> - それでもPythonの入りやすさは<span style="color: #C33">**他の言語より**</span>ずっとマシです。
> - <span style="color: #C33">授業がうまく腑に落ちなくても、自分だけではありません。**自分が分からないことは、他の人も分かりません。**</span>
> - 身構えなくて大丈夫！やってみれば、それでも他よりは簡単です。
{: .yellow-quote}


### 2.3 改めて見るPythonの言語的な特徴

- **プラットフォーム非依存の言語**
  - OSを問わず使える言語 🡪 <span style="color: #C33">うーん、まあ場合によるかな…</span>

- **インタプリタ型言語**
  - コンパイル型と違い、ソースコードをそのまま動かせる言語 🡪 <span style="color: #C33">実行は遅めだが、手軽に試せる</span>

- **オブジェクト指向言語**
  - 課題を部品ごとに分け、それぞれの動きや性質を決めて組み合わせる考え方<br>
      🡪 <span style="color: #C33">要するに「クラス」が使える言語</span>

- **動的型付け言語**
  - 実行時に変数の型が決まる言語 🡪 <span style="color: #C33">少なくとも書いている最中は、型をそこまで意識しなくて済む</span>

<br>

## 3. Pythonが強い分野

> **AIやデータサイエンスでPythonがよく使われるのはなぜ？**
{: .yellow-quote}

### 3.1 韓国での広まり方

<span style="color: #383">( この段落は、当時の韓国の状況について述べています。 )</span>

- 1991年に登場したものの、国内では長い間あまり注目されませんでした。

    > 本棚から出てきた古いPythonの本（1998年1月17日発行）。大学生の頃に買ったものの、ほぼ読まずに保管<br><br>
    >   &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    >   <img src="/assets/images/contents/d01/d01-01-01_python-overview-03.jpg" style="height: 400px;">
    >   &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
    >   <img src="/assets/images/contents/d01/d01-01-01_python-overview-04.jpg" style="height: 400px;">
    {: .gray-quote}

- その後、<span style="color: #C33">**2016年のAlphaGoをきっかけにAIへの関心が急上昇し、海外の流れに追随する形で広まりました。**</span>
- では、**海外ではなぜ**ここまで定着したのでしょうか？

### 3.2 データサイエンス・AI分野での強み

- 開発スピードや書きやすさなど、扱いやすい要素が多いこと
- <span style="color: #C33">言語仕様として64ビット超の大きな整数演算を扱いやすい → 理工系分野で重宝</span>
- ライブラリが豊富（特に理工系・数値計算向けが強力）
  - NumPy、Pandas、SciPy、scikit-learn、Matplotlibなど<br>
        数値計算、可視化、大容量データ向けのライブラリが充実
- 理工系の現場では
  - 大量データをもとにモデルを試し続け、性能を検証することが不可欠
  - インタプリタの手軽さ＋豊富なライブラリ → 試行錯誤の手間を減らせる
- こうした理由が重なり、定番として選ばれるようになりました。

### 3.3 Pythonの弱点

- <span style="color: #C33">**遅い**</span>
  - インタプリタ型のため、処理を追いながら実行するコストがかかる<br>
        → CPython拡張モジュール：C/C++の処理を呼び出して高速化<br>
        → Cython：拡張モジュールを作りやすくするコンパイル寄りの言語
- **GUI周りが弱く、見た目や環境面の制約がある**
  - 改善に向けたライブラリが継続的に開発中
  - QtPyやTkinterなどのツールキットで補うケースが多い

- <span style="color: #C33">**インタプリタ型：強みであると同時に弱点でもある**</span>