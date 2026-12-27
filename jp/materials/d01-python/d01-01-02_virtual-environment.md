---
layout: page
lang: jp
permalink: /jp/materials/d01-01-02_virtual-environment
title: "Python仮想環境の設定"
description: >-
    Python仮想環境の必要性と設定手順をわかりやすく解説します。
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
- toc
{:toc}


## 1. 実行環境の設定

### 1.1 Pythonのインストール

- **インストーラーのダウンロード**
    - Python公式サイトから、使用しているOSに合ったインストーラーをダウンロードします。
    - [https://www.python.org/downloads/](https://www.python.org/downloads/){: target="_blank"}

    <div class="insert-image">
        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-02.png">
    </div>
    <div class="insert-image">
        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-03.png">
        <span style="width: 880px; color: #C33;" class="caption">※ Linuxはインストーラーが提供されていません（OSに標準で含まれています）</span>
    </div>

<br>

- **インストーラーの実行（Windows基準）**

    <div class="insert-image">
        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-04.png">
        <span style="width: 880px; color: #C33;" class="caption">※ 選択されている2つの項目にチェックを入れることを推奨します</span>
    </div>

    <br>

    - **最新バージョンのWindowsの場合**
        - 「Windows Terminal」／「PowerShell」／「コマンドプロンプト」で `python` を実行します。

            <div class="insert-image">
                <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-05.png">
                <span style="width: 880px; color: #C33;" class="caption">※ Pythonがインストールされていない場合は自動で起動します</span>
            </div>

    <br>

    - **Pythonのバージョンを選びたい場合**

        <div class="insert-image">
            <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-06.png">
            <span style="width: 880px; color: #C33;" class="caption">※ カスタム表示からバージョンを選択します</span>
        </div>

<br>

### 1.2 仮想環境の設定

> - **仮想環境を使う理由**
>   - Pythonプロジェクトは…
>       - プロジェクトの内容によって必要な環境がさまざま
>       - プロジェクトごとに異なるバージョンのPythonやモジュールを使うことが多い
>       - オープンソースの性質上、ライブラリ・モジュール・バージョンごとに開発者や方針が異なることが多い
>       - そのため、多くのPythonライブラリやモジュールで <span style="color: #C33;">**バージョン間の互換性問題が起こります**</span>
> 
>   <div class="insert-image">
>       <img src="/assets/images/contents/d01/{{page.lang}}/d01-01-02_virtual-environment-01.png" style="width: 600px;"><br>
>       <span style="width: 700px;" class="caption">Pythonが置かれている環境的な特徴 (Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span>
>   </div>
>   - このような理由から、<span style="color: #C33;">**Pythonプロジェクトは仮想環境での開発が推奨されています**</span>
{: .yellow-quote}

<br>

- **Python仮想環境を自分で構築する**

    - **仮想環境に対応する主なツール**
        - Virtualenv：古いバージョンのPythonから広く使われてきたツール
        - `Venv`：Python 3.4から標準で搭載されているツール（推奨）
        - Anaconda：近年もっとも人気のあるPythonディストリビューション<br><br>

    - **仮想環境の設定手順（Windows基準）**

        1. 作業用フォルダ（ディレクトリ）を作成する

            - 作業用フォルダ（ディレクトリ）の作成は必須ではなく推奨です。
            - `mkdir` コマンドで作業用フォルダを作成します（`mkdir`：make directory）。
                - エクスプローラーで作成しても構いません。
                - 作成したフォルダの中で作業を進めることを推奨します。

                <div class="insert-image">
                    <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-07.png">
                    <span style="width: 880px; color: #C33;" class="caption">※ ls：そのフォルダ内のファイルやサブフォルダの一覧（List）を表示するコマンド</span>
                </div>

            <br>

        2. 仮想環境を作成する

            - `python -m venv [作成したい仮想環境の名前]`

                <div class="insert-image">
                    <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-08.png">
                </div>

            <br>

        3. 仮想環境を有効化（アクティベート）する

            - `.\Scripts\activate` コマンドで仮想環境を有効化します。
                - プロンプトの先頭に **(仮想環境名)** が表示されれば成功です。

                    <div class="insert-image">
                        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-09.png">
                    </div>

<br>

- **Linux / Macの場合：**
    - **$ source ./bin/activate** で有効化します。
        - 仮想環境のフォルダ内にいる場合は `source ./bin/activate` を使います。
        - そうでない場合は `source [仮想環境名]/bin/activate` を使います。

<br>

- **有効化エラーが出た場合の対処法**
    - WindowsでPowerShellを使っていると、次のようなエラーがよく出ます。

        <div class="insert-image">
            <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-10.png">
        </div>

        <br>

    - ほとんどの場合、権限不足が原因です。
        - PowerShellを `管理者として実行` してから、

            <div class="insert-image">
                <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-11.png">
            </div>

        <br>

        - **Set-ExecutionPolicy RemoteSigned** を実行します。
            - 変更確認のプロンプトで **Y（または A）** を選択します。

                <div class="insert-image">
                    <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-12.png">
                    <span style="width: 840px; color: #C33;" class="caption">※ このコマンドはどのフォルダから実行しても問題ありません</span>
                </div>

<br>

- **仮想環境構築コマンドのまとめ**

    <div class="insert-image">
        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-13.png">
        <span style="width: 880px; color: #C33;" class="caption">※ MacもLinuxとほぼ同じ手順なので参考にしてください</span>
    </div>

    - **Linux / Macの場合**

        ```bash
        cd workspace
        python -m venv myenv
        cd fab
        source ./bin/activate

        pip install numpy pandas matplotlib jupyter
        jupyter notebook

        deactivate
        ```

    - **Windowsの場合**

        ```bash
        cd workspace
        python -m venv myenv
        cd fab
        ./Scripts/activate

        pip install numpy pandas matplotlib jupyter
        jupyter notebook

        deactivate
        ```

<br>

> - 仮想環境の名前を「プロジェクト名」にするか、`venv` のような統一された名前にするかは、開発者やチームの方針に従います。
>   - **「プロジェクト名」にする場合**
>       - 複数のプロジェクトを扱うとき、どれがどの環境か分かりやすい
>       - 作成されるフォルダ名がプロジェクト名になり、必要なファイルがすべてその中に入る
>       - 環境ファイルを含む各フォルダが、これから書くソースコードと同じ階層に並ぶ
>       - ファイルではなくフォルダなので、中身が混ざる心配はない
>   - **`venv`または`.venv`にする場合**
>       - 別にプロジェクトフォルダを作ってから、その中に `venv` という名前で仮想環境を作る
>       - プロジェクトフォルダ自体が分かれているため、どのプロジェクトでも同じ設定を使える
>       - これから書くソースコード以外の必要なファイルは、すべて `venv` フォルダの中に入る
>       - ただし、フォルダの階層が1段深くなる
{: .yellow-quote}

<br>

## 2. Google Colaboratory（Colab）

### 2.1 仮想環境を自分で構築する場合の課題

- **一般プロジェクトの場合**
    - 1人で作業するとき
        - 特に大きな問題はない<br><br>

    - 複数人で共同作業するとき
        - メンバーごとにPCのスペックが異なると、開発環境に差が出ることがある
        - 同じ仮想環境を作っていても、実際にはトラブルが起きることがある
            - 例：同じ仮想環境なのに、CPU／RAMの違いで性能差が出る（特に同期処理などで起きやすい）<br><br>

- **学習・教育の場合**
    - 受講者ごとに環境が違うと、サンプルコードが動かなかったり結果が変わったりする可能性がある<br><br>

- **データ分析・AI関連プロジェクトの場合**
    - 最大の課題はコスト
    - ディープラーニング（またはデータ分析）用のPC／サーバーを自前で組むには高性能なGPUが必要
        - NVIDIA H199 80GB（ハイエンド）：約4,565万ウォン（2025年3月時点）
        - NVIDIA RTX 5090（個人向け）：約705万ウォン（2025年3月時点）
        - NVIDIA RTX 4090 Ti 24G（個人向け）：約475万ウォン（2025年3月時点）<br>
            <span style="color: #C33;">**🡪 こうした理由から、Googleが提供するColabの利用を推奨します**</span>

<br>

### 2.2 Colabの特徴

- **Colabの対応環境**
    - Python / R に対応
    - Jupyter Notebookに似たクラウドベースの開発環境
    - ブラウザベースなのでスマートフォンからも利用可能
    - GPU / TPU に対応<br><br>

- **他の類似サービスとの違い**
    - 他の類似サービス：1日の無料枠を超えると自動的に課金される
    - Colab：1日の無料枠を超えても、その日のGPU利用が制限されるだけで課金されない

<br>

### 2.3 Colabの使い方

- Gmailアカウントを作成（無料）
    - 他のメールアカウントも使えますが、一部機能に制限がかかる場合があります。<br><br>

- Google Drive（G-Drive）を確認
    - Colabは無料である代わり、12時間経つとメモリ上の作業内容が消去されます。
    - 作業内容やデータファイルをGoogle Driveと連携して保存すれば解決できます。
    - 無料容量：最大15GB<br><br>

- Colab環境の設定
    - Google Drive上で右クリックし、`Google Colaboratory` を選択します。

        <div class="insert-image">
            <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-14.png" style="border: 1px solid lightgray;">
        </div>

        <br>

    - コーディングを開始します

        <div class="insert-image">
            <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-15.png" style="border: 1px solid lightgray;">
        </div>

        <br>

    > **Colaboratoryメニューが表示されない場合**
    {: .yellow-quote}

    <div class="insert-image">
        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-17.png" style="border: 1px solid lightgray;">
    </div>

    <br>
    
    - `https://colab.research.google.com` にアクセス 🡪 「ノートブックを新規作成」ボタンをクリックします。

        <div class="insert-image">
            <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-16.png" style="border: 1px solid lightgray;">
        </div>

    <br>

    - ファイルが自動生成され、そのまま作業を始められます。
    - 保存して閉じると、
        - `Colab Notebooks` フォルダが作成されており、
        - 右クリックメニューにも `Google Colaboratory` が追加されています。

<br>

## 3. 外部ライブラリ

- **NumPy**
    - Pythonで多次元配列（ndarray）を効率よく扱い、高速な数値計算を可能にする中核ライブラリ
    - 大規模な行列・ベクトル演算に最適化されている
    - 機械学習の学習処理で行われる大量の数値計算の土台となる
    - 教材ではバージョン 1.16.6 を使用しています
    - インストールコマンド：<span style="color: #C33;">pip install numpy==1.16.6</span><br><br>

- **Pandas**
    - データ分析・操作のための強力なライブラリ
    - 表形式のデータ構造「DataFrame」を中心に、データの読み込み・整理・抽出・統計分析を効率よく行える
    - データ前処理に欠かせず、AIモデルへ入力するデータの加工にも非常に便利
    - 教材ではバージョン 1.1.2 を使用しています
    - インストールコマンド：<span style="color: #C33;">pip install pandas==1.1.2</span><br><br>

- **Matplotlib**
    - Pythonでデータを可視化する際にもっとも広く使われているライブラリ
    - シンプルな折れ線グラフから複雑な3Dプロットまで、さまざまなグラフを作成できる
    - データの傾向やパターン、外れ値の分析やモデル性能の評価を支援する
    - 教材ではバージョン 3.3.2 を使用しています
    - インストールコマンド：<span style="color: #C33;">pip install matplotlib==3.3.2</span>

- このほかにも数多くのライブラリが存在します。