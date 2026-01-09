# Windows 环境搭建（详细版）
## 目标
- 让你拥有一个“可控、不乱”的Python开发环境
- VS Code可运行脚本与Jupyter
- 能跑通：Numpy、sklearn、PyTorch（CPU版）

## 1) 安装 Miniconda
- 下载并安装 Miniconda（Python 3.11）
- 安装时建议勾选“Add to PATH”（或之后手动配置）

## 2) 创建并激活环境
```bash
conda create -n ai101 python=3.11 -y
conda activate ai101
```

## 3) 安装 VS Code 与插件
- 安装 VS Code
- 插件：Python、Jupyter、Pylance

## 4) 安装依赖
```bash
pip install -r requirements.txt
```

## 5) （可选）GPU与CUDA
- 小白建议先跳过，CPU先跑通
- GPU版涉及：驱动、CUDA、cuDNN、torch对应版本匹配
