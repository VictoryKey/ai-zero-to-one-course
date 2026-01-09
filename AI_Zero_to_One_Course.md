# 从0到1：AI开发入门到实战（面向小白到进阶）
> 作者视角：10年AI开发/研究工程师转型培训导师  
> 更新时间：2026-01-09（Asia/Singapore）

## 你将获得什么
- 一套**可落地的学习路线**：从编程/数学基础 → 机器学习 → 深度学习 → Transformer/LLM → 部署与MLOps → 综合项目
- 一套**可运行的源码工程**：每章配套示例代码与练习，附带可直接复用的项目脚手架
- 一套**从“会跑”到“会改”再到“会做项目”的方法**：以“最小可行闭环”为主线

> 本仓库内容已打包为 zip：包含本教程 Markdown + 章节源码 + 项目源码。  
> 建议学习方式：**先跑通，再理解，再改造，再复盘**。

---

## 目录
- [0. 学习方式与路线图](#0-学习方式与路线图)
- [1. 必备基础：计算机与工程素养](#1-必备基础计算机与工程素养)
- [2. Python从零到能写工程代码](#2-python从零到能写工程代码)
- [3. 数学与统计：AI真正的“地基”](#3-数学与统计ai真正的地基)
- [4. 机器学习：从直觉到可复现](#4-机器学习从直觉到可复现)
- [5. 深度学习（PyTorch）：从张量到模型](#5-深度学习pytorch从张量到模型)
- [6. Transformer与LLM：理解、调用、微调、RAG](#6-transformer与llm理解调用微调rag)
- [7. 部署与MLOps：把模型变成产品](#7-部署与mlops把模型变成产品)
- [8. 实战项目（逐步升级）](#8-实战项目逐步升级)
- [9. 常见坑位与排障清单](#9-常见坑位与排障清单)
- [10. 附录：速查表与学习资源建议](#10-附录速查表与学习资源建议)

---

## 0. 学习方式与路线图
### 0.1 适用人群
- 0基础：没有写过代码/没学过线代概率
- 初学者：会写一点Python，但没做过完整项目
- 转行者：想用“工程化方式”学AI，不想停留在概念与课程demo

### 0.2 最小可行闭环（强烈推荐）
你学习任何一项AI技能，都不要只“看懂”，要走完 4 步：
1) **跑通**：能在本地或云端复现结果  
2) **解释**：能用自己的话说明每一步在做什么  
3) **改造**：替换数据/特征/模型/超参/评估方式  
4) **交付**：把结果包装成可调用服务或可复用脚本

### 0.3 12周路线（可按你的节奏拉伸）
- 第1-2周：环境 + Python + Git + Linux基础
- 第3-4周：Numpy/数据处理 + 线代/概率统计
- 第5-6周：机器学习基础 + sklearn工程化
- 第7-9周：PyTorch深度学习（MLP/CNN/训练套路）
- 第10周：Transformer/LLM使用与原理
- 第11周：RAG检索增强 + 评测
- 第12周：部署与MLOps + Capstone项目

> 如果你时间更紧：优先保证 **第2/4/5/7/8章**（能做项目）。

---

## 1. 必备基础：计算机与工程素养
### 1.1 你必须掌握的工具（不会也没关系，这里会带你上手）
- **命令行**：cd/ls/cat/grep/pipe/重定向
- **Git**：clone/commit/branch/merge/pull request（最小够用）
- **编辑器**：VS Code（推荐）+ Python插件 + Jupyter
- **虚拟环境**：conda 或 venv（避免“装坏环境”）
- **调试**：print调试 → 断点调试 → 日志

### 1.2 AI项目的典型工作流（先有整体观）
1) 明确问题：分类/回归/排序/生成/检索
2) 数据：收集→清洗→划分→探索→特征
3) 建模：baseline → 改进 → 消融
4) 评估：指标 + 误差分析 + 偏差/方差
5) 交付：脚本化训练、导出权重、推理服务、监控

### 1.3 机器学习的三个核心问题
- **拟合什么**：模型族（线性、树、神经网络、Transformer）
- **如何学习**：损失函数 + 优化算法 + 正则化
- **怎么评估**：指标 + 验证策略 + 数据漂移

---

## 2. Python从零到能写工程代码
> 对小白来说，Python不是“语法”，而是“把想法变成可复现结果”的工具。

### 2.1 环境搭建（Windows / macOS / Linux）
请先看：`00_getting_started/quickstart.md`  
- Windows推荐：Miniconda + VS Code  
- 有NVIDIA显卡再考虑CUDA（先CPU也完全可以学）

### 2.2 你必须掌握的Python能力（按重要性排序）
1) 变量、条件、循环、函数（必会）
2) 列表/字典/集合/元组（必会）
3) 文件读写、路径、异常处理（工程必会）
4) 模块与包、虚拟环境、依赖管理（工程必会）
5) 面向对象（会读就行，先不强求写复杂类）

### 2.3 小白第一套练习
见：`01_python_foundations/exercises.py`  
建议：先自己写，再对照 `solutions.py`。

---

## 3. 数学与统计：AI真正的“地基”
> 你不需要成为数学家，但必须具备：能看懂公式、能用代码验证直觉、能判断“是不是在胡扯”。

### 3.1 线性代数（会用更重要）
- 向量/矩阵/张量：形状（shape）与广播（broadcast）
- 点积、矩阵乘法：为什么神经网络离不开它
- 范数：L1/L2 与正则化
- 特征值/特征向量：PCA/谱分解背后的直觉

配套代码：`02_math_and_stats/linear_algebra_demo.py`

### 3.2 概率统计（AI里最常用的部分）
- 概率分布与期望：均值/方差
- 条件概率与贝叶斯：为什么“先验”很重要
- 抽样与大数定律：为什么要验证集
- 常见分布：Bernoulli/Normal/Binomial/Poisson

配套代码：`02_math_and_stats/probability_simulations.py`

### 3.3 损失函数的直觉（你必须懂）
- 回归：MSE/MAE/Huber
- 分类：交叉熵（Cross-Entropy）
- 排序：pairwise/listwise的直觉
- 正则化：L2、dropout、早停（early stopping）

---

## 4. 机器学习：从直觉到可复现
### 4.1 先写“从零实现”再用库
原因：你写过一次，才能真正理解“训练”到底在做什么。

#### 4.1.1 线性回归（从零实现）
源码：`03_ml_from_scratch/linear_regression_scratch.py`  
你会学到：
- 正规方程 vs 梯度下降
- 学习率、收敛、可视化
- 标准化为什么重要

#### 4.1.2 逻辑回归（从零实现）
源码：`03_ml_from_scratch/logistic_regression_scratch.py`  
你会学到：
- Sigmoid与概率解释
- 二分类交叉熵
- 决策边界与阈值

#### 4.1.3 KMeans（从零实现）
源码：`03_ml_from_scratch/kmeans_scratch.py`  
你会学到：
- 迭代优化思想
- 初始化敏感性
- 无监督评估的困难

### 4.2 sklearn工程化（真正工作里用得最多）
源码：
- `04_ml_with_sklearn/tabular_pipeline.py`
- `04_ml_with_sklearn/model_eval.py`
- `04_ml_with_sklearn/feature_engineering.py`

你会学到：
- Pipeline与ColumnTransformer
- 交叉验证与数据泄露
- 指标：AUC/F1/PR曲线
- 模型选择与调参：GridSearch/RandomSearch

### 4.3 误差分析（决定你能否“变强”的关键）
不要只看分数，必须：
- 找出错误最多的样本类型
- 分桶统计（按人群/类别/场景）
- 做消融：去掉某特征/换模型，看变化
- 记录实验：参数、数据版本、随机种子

---

## 5. 深度学习（PyTorch）：从张量到模型
> 深度学习的难点不在“模型结构”，而在训练套路与工程细节。

### 5.1 PyTorch基础
源码：`05_deep_learning_pytorch/pytorch_basics.py`  
你会学到：
- Tensor与Autograd
- Dataset/DataLoader
- 训练循环：forward → loss → backward → step

### 5.2 训练一个MLP（手写数字）
源码：`05_deep_learning_pytorch/mlp_mnist.py`  
你会学到：
- 训练/验证划分
- 学习率与batch size
- 过拟合与正则化

### 5.3 CNN图像分类（CIFAR10）
源码：`05_deep_learning_pytorch/cnn_cifar10.py`  
你会学到：
- 卷积层的直觉：局部感受野与权重共享
- 数据增强
- Top-1准确率与混淆矩阵

### 5.4 你必须掌握的训练“套路清单”
- 归一化：输入标准化、BatchNorm/LayerNorm
- 优化器：SGD/Adam，什么时候用哪个
- 学习率策略：warmup/cosine/step
- mixed precision（可选）：省显存、加速
- checkpoint与复现实验：seed、日志、配置文件

---

## 6. Transformer与LLM：理解、调用、微调、RAG
> 目标：你至少要能说清楚“注意力在干什么”，并能做一个可用的RAG Demo。

### 6.1 Transformer最小实现（帮助你理解注意力）
源码：`06_transformers_and_llms/transformer_from_scratch.py`  
你会学到：
- Self-Attention的矩阵计算
- 位置编码的作用
- 为什么Transformer能并行

### 6.2 调用开源模型（Hugging Face）
源码：`06_transformers_and_llms/hf_text_generation.py`  
你会学到：
- tokenizer、max_new_tokens、temperature
- prompt结构与输出控制
- 生成质量与安全边界（生产必须考虑）

### 6.3 轻量微调（LoRA/PEFT思路）
源码：`06_transformers_and_llms/hf_finetune_lora.py`  
你会学到：
- 数据格式：instruction / response
- 微调目标与灾难性遗忘
- 简单评测：人工+自动指标

> 注意：微调依赖较多、显存要求更高；本教程提供“可运行脚手架”，你可在有GPU环境下执行。

### 6.4 RAG（检索增强生成）最小闭环
源码：`06_transformers_and_llms/rag_local.py`  
你会学到：
- 文本切分（chunking）
- 向量化（embedding）
- 检索（top-k）
- 组装prompt（检索片段 + 用户问题）
- 评测：命中率、引用一致性

---

## 7. 部署与MLOps：把模型变成产品
### 7.1 一个“可调用”的推理服务（FastAPI）
源码：`07_deployment_mlop/fastapi_app/main.py`  
你会学到：
- HTTP接口设计（/health /predict）
- 输入校验（Pydantic）
- 模型加载与缓存
- 日志与基本监控

### 7.2 Docker化（可选但推荐）
文件：`07_deployment_mlop/docker/Dockerfile`  
你会学到：
- 镜像分层与依赖
- 端口映射
- 生产部署的基本思路

### 7.3 实验管理与可复现（建议）
- 配置文件：yaml/json
- 随机种子：numpy/torch/python
- 指标记录：csv / tensorboard / mlflow
- 数据版本：文件hash/数据快照

---

## 8. 实战项目（逐步升级）
> 每个项目都遵循：需求 → 数据 → baseline → 评估 → 改进 → 交付。

### 8.1 项目1：表格数据二分类（从零到sklearn）
目录：`08_projects/project1_tabular_classification/`  
亮点：
- 数据清洗与特征工程
- 评估与阈值选择
- 最小可用API接口

### 8.2 项目2：图像分类（PyTorch）
目录：`08_projects/project2_image_classifier/`  
亮点：
- 数据增强与过拟合处理
- 训练曲线与错误样本分析
- 模型导出与推理脚本

### 8.3 项目3：RAG问答（本地文档）
目录：`08_projects/project3_rag_qa/`  
亮点：
- 文档切分策略
- 向量索引与召回
- 可解释输出（附引用片段）

### 8.4 Capstone：端到端AI应用（训练→评估→部署→监控）
目录：`08_projects/capstone_end_to_end/`  
亮点：
- 统一配置、日志、实验记录
- FastAPI + Docker
- 回归测试（简单版）
- 基本漂移监控（统计分布变化）

---

## 9. 常见坑位与排障清单
- 依赖冲突：先新建环境；不要在系统Python里装一堆包
- CUDA装不上：先CPU跑通；GPU只是加速，不是门槛
- 训练不收敛：学习率太大/数据没标准化/标签错位
- 分数虚高：数据泄露（特别是时间序列/同一用户多样本）
- 线上效果差：训练与线上分布不一致；缺少监控与回滚策略

---

## 10. 附录：速查表与学习资源建议
### 10.1 命令行速查
- 查看目录：`ls`
- 进入目录：`cd path`
- 查找文本：`grep -R "pattern" .`
- 管道：`cmd1 | cmd2`
- 输出重定向：`> file.txt`

### 10.2 Git速查
- 初始化：`git init`
- 提交：`git add . && git commit -m "msg"`
- 分支：`git checkout -b feature_x`
- 合并：`git merge feature_x`

### 10.3 Python/ML速查
- 虚拟环境：`python -m venv .venv`
- 安装依赖：`pip install -r requirements.txt`
- 运行脚本：`python path/to/script.py`

### 10.4 建议你用“项目驱动”学习
- 每一章只学能支撑下一个项目的部分
- 每完成一个项目，写一篇复盘：问题、方案、结果、下一步

---

## 如何使用本仓库（强烈建议照做）
1) 先阅读：`00_getting_started/quickstart.md`
2) 新建环境并安装依赖（CPU版即可）
3) 按章节顺序运行示例脚本
4) 进入 `08_projects/` 做项目，边做边补基础

> 你可以把本教程当“主线”，也可以当“查阅手册”。  
> 下一步：从 `00_getting_started/quickstart.md` 开始。
