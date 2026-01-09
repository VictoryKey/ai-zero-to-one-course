# 快速开始（建议先跑通）
## 1) 推荐环境（小白友好）
- Python 3.10 ~ 3.12（推荐 3.11）
- Windows/macOS/Linux 均可
- CPU即可完成 80% 学习内容；有NVIDIA GPU可加速深度学习/微调

## 2) 安装方式A：Miniconda（推荐）
1. 安装 Miniconda
2. 新建环境
   ```bash
   conda create -n ai101 python=3.11 -y
   conda activate ai101
   ```
3. 安装依赖（CPU）
   ```bash
   pip install -r requirements.txt
   ```

## 3) 安装方式B：venv（纯Python）
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 4) 运行第一个脚本
```bash
python 01_python_foundations/exercises.py
```

## 5) 常见问题
- pip很慢：换国内镜像或使用 `pip -i` 指定镜像
- torch安装失败：先删掉环境重建；Windows注意VS运行库；优先CPU版
- 版本冲突：不要在同一个环境里混装多个深度学习框架
