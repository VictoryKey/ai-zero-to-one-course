# macOS / Linux 环境搭建（详细版）
## 1) 安装 Miniconda 或系统Python+venv
推荐 Miniconda（环境更可控）

## 2) 创建环境
```bash
conda create -n ai101 python=3.11 -y
conda activate ai101
```

## 3) 安装依赖
```bash
pip install -r requirements.txt
```

## 4) 命令行小技巧
- `which python` 查看当前python路径
- `python -c "import sys; print(sys.executable)"` 确认解释器是否正确
