---
layout: page
lang: en
permalink: /en/materials/d01-01-02_virtual-environment
title: "Setting Up a Python Virtual Environment"
description: >-
    Learn why Python virtual environments are necessary and how to set them up.
hide_description: false
categories: [materials, python]
tags: [basic]
recommended_posts: []
qna: true
---
- toc
{:toc}


## 1. Setting Up the Runtime Environment

### 1.1 Installing Python

- **Download the Installer**
    - Download the installer for your OS from the official Python website.
    - [https://www.python.org/downloads/](https://www.python.org/downloads/){: target="_blank"}

    <div class="insert-image">
        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-02.png">
    </div>
    <div class="insert-image">
        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-03.png">
        <span style="width: 880px; color: #C33;" class="caption">※ No separate installer is provided for Linux (it is already included with the OS).</span>
    </div>

<br>

- **Run the Installer (Windows)**

    <div class="insert-image">
        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-04.png">
        <span style="width: 880px; color: #C33;" class="caption">※ Checking both selected options is recommended.</span>
    </div>

    <br>

    - **On Recent Versions of Windows**
        - Run `python` in **Windows Terminal**, **PowerShell**, or **Command Prompt**.

            <div class="insert-image">
                <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-05.png">
                <span style="width: 880px; color: #C33;" class="caption">※ If Python is not installed, it will launch automatically.</span>
            </div>

    <br>

    - **To Choose a Specific Python Version**

        <div class="insert-image">
            <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-06.png">
            <span style="width: 880px; color: #C33;" class="caption">※ Select the version from the custom view.</span>
        </div>

<br>

### 1.2 Setting Up a Virtual Environment

> - **Why Use a Virtual Environment?**
>   - Python projects...
>       - Have different environments depending on project requirements
>       - Often rely on different versions of Python and modules for each project
>       - Because they are open source, different libraries, modules, and versions are often maintained by different developers with different policies
>       - As a result, many Python libraries and modules suffer from <span style="color: #C33;">**version compatibility issues**</span>
> 
>   <div class="insert-image">
>       <img src="/assets/images/contents/d01/{{page.lang}}/d01-01-02_virtual-environment-01.png" style="width: 600px;"><br>
>       <span style="width: 700px;" class="caption">Environmental characteristics surrounding Python<br>(Source: Sky Lectures / AiDALab, Redrawing with AI (Gemini))</span>
>   </div>
>   - For these reasons, <span style="color: #C33;">**developing Python projects inside a virtual environment is recommended.**</span>
{: .yellow-quote}

<br>

- **Building a Python Virtual Environment Manually**

    - **Tools That Support Virtual Environments**
        - virtualenv: A widely used tool since older versions of Python
        - `Venv`: A built-in tool included since Python 3.4 (recommended)
        - Anaconda: One of the most popular Python distributions today

    - **Creating a Virtual Environment (Windows)**

        1. Create a working folder (directory)

            - Creating a working folder (directory) is recommended, not required.
            - Use the `mkdir` command to create a working folder (`mkdir`: make directory).
                - You can also create it in Windows File Explorer.
                - Working inside the folder you created is recommended.

                <div class="insert-image">
                    <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-07.png">
                    <span style="width: 880px; color: #C33;" class="caption">※ `ls`: Lists files and subfolders inside the current directory.</span>
                </div>

            <br>

        2. Create the virtual environment

            - `python -m venv [name of the virtual environment to create]`

                <div class="insert-image">
                    <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-08.png">
                </div>

            <br>

        3. Activate the virtual environment

            - Activate it with `.\Scripts\activate`.
                - When **(virtual_env_name)** appears at the front of the prompt, activation succeeded.

                    <div class="insert-image">
                        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-09.png">
                    </div>

<br>

- **On Linux/Mac:**
    - Activate with **$ source ./bin/activate**
        - If you are already inside the virtual environment folder, run `source ./bin/activate`.
        - Otherwise, run `source <env_name>/bin/activate`.

<br>

- **Fixing activation errors**
    - When using PowerShell on Windows, the following error occurs frequently:

        <div class="insert-image">
            <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-10.png">
        </div>

        <br>

    - In most cases, this is caused by insufficient permissions.
        - Open PowerShell as `Administrator`, then

            <div class="insert-image">
                <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-11.png">
            </div>

        <br>

        - Run **Set-ExecutionPolicy RemoteSigned**
            - Enter **Y (or A)** when prompted to confirm the change.

                <div class="insert-image">
                    <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-12.png">
                    <span style="width: 840px; color: #C33;" class="caption">※ This command can be run from any directory.</span>
                </div>

<br>

- **Summary of Virtual Environment Commands**

    <div class="insert-image">
        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-13.png">
        <span style="width: 880px; color: #C33;" class="caption">※ Note that Mac follows a similar process to Linux.</span>
    </div>

    - **On Linux / Mac**

        ```bash
        cd workspace
        python -m venv myenv
        cd fab
        source ./bin/activate

        pip install numpy pandas matplotlib jupyter
        jupyter notebook

        deactivate
        ```

    - **On Windows**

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

> - Whether you name the virtual environment after the **project name** or use a standard name like **`venv`** depends on your developer or team policy:
>   - **Using the project name**
>       - Makes it easy to tell environments apart when working on multiple projects
>       - The created folder takes the project name and holds all environment files
>       - Each environment folder sits alongside the source code you will write
>       - Because they are separate folders rather than loose files, they will not mix together
>   - **Using `venv` or `.venv`**
>       - Create a separate project folder first, then create a virtual environment named `venv` inside it
>       - Because each project folder is separate, you can use the exact same setup command across all projects
>       - Everything except your source code lives inside the `venv` folder
>       - The only downside is one extra level of folder nesting
{: .common-quote}

<br>

## 2. Google Colaboratory (Colab)

### 2.1 Challenges of Building Local Virtual Environments

- **General Projects**
    - Working solo
        - Usually not much of a problem

    - Working in a team
        - Differences in each member's hardware can lead to environment differences
        - Even with identical virtual environments, issues still pop up from time to time
            - Example: Performance differences caused by CPU/RAM discrepancies—especially likely during synchronization tasks

- **Learning and Education**
    - If learners have different setups, example code may fail or produce different results

- **Data Analysis and AI Projects**
    - The biggest hurdle is cost
    - Building your own PC or server for deep learning (or data analysis) requires high-end GPUs
        - NVIDIA H199 80GB (high-end): approx. KRW 45.65 million (as of March 2025)
        - NVIDIA RTX 5090 (consumer): approx. KRW 7.05 million (as of March 2025)
        - NVIDIA RTX 4090 Ti 24G (consumer): approx. KRW 4.75 million (as of March 2025)<br>
            <span style="color: #C33;">**🡪 For these reasons, using Google Colab is recommended.**</span>

<br>

### 2.2 Features of Colab

- **Supported Environment**
    - Supports Python and R
    - Provides a cloud-based environment similar to Jupyter Notebook
    - Runs in the browser → usable even from a smartphone
    - Supports GPU and TPU<br><br>

- **How Colab Differs from Similar Services**
    - Other similar services: automatically charge you once you exceed the free daily quota
    - Colab: once you exceed the free daily quota, GPU access is simply paused for the day with no charges

<br>

### 2.3 Getting Started with Colab

- Create a Gmail account (free)
    - Other email accounts can be used, though some features may be restricted.<br><br>

- Check Google Drive (G-Drive)
    - Because Colab is free, runtime memory is cleared after 12 hours of use.
    - Connect Google Drive to save your work and data files safely.
    - Free storage: up to 15GB<br><br>

- Set Up Colab
    - Right-click in Google Drive and select `Google Colaboratory`.

        <div class="insert-image">
            <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-14.png" style="border: 1px solid lightgray;">
        </div>

        <br>

    - Start coding

        <div class="insert-image">
            <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-15.png" style="border: 1px solid lightgray;">
        </div>

        <br>

    > **If the Colaboratory Menu Does Not Appear**
    {: .yellow-quote}

    <div class="insert-image">
        <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-17.png" style="border: 1px solid lightgray;">
    </div>

    <br>

    - Visit `https://colab.research.google.com` 🡪 click the **"New notebook"** button.

        <div class="insert-image">
            <img src="/assets/images/contents/d01/d01-01-02_virtual-environment-16.png" style="border: 1px solid lightgray;">
        </div>

    <br>

    - A new notebook is created automatically so you can start working right away.
    - Once you save and exit:
        - A `Colab Notebooks` folder is created automatically.
        - `Google Colaboratory` will now appear in the right-click menu as well.

<br>

## 3. External Libraries

- **NumPy**
    - A core library for working efficiently with multidimensional arrays (`ndarray`) and performing fast numerical calculations in Python
    - Optimized for large matrix and vector operations
    - Forms the foundation for the heavy math behind machine learning training
    - This textbook uses version 1.16.6
    - Install command: <span style="color: #C33;">pip install numpy==1.16.6</span>

- **Pandas**
    - A powerful library for data analysis and manipulation
    - Built around the table-like `DataFrame` structure to read, clean, filter, and analyze data efficiently
    - Essential for data preprocessing and preparing inputs for AI models
    - This textbook uses version 1.1.2
    - Install command: <span style="color: #C33;">pip install pandas==1.1.2</span>

- **Matplotlib**
    - The most widely used library for data visualization in Python
    - Creates everything from simple line charts to complex 3D plots
    - Helps visualize patterns, trends, and outliers, as well as evaluate model performance
    - This textbook uses version 3.3.2
    - Install command: <span style="color: #C33;">pip install matplotlib==3.3.2</span>

- Countless other libraries are also available.