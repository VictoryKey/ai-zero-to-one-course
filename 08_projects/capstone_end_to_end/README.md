# Capstone：端到端AI应用（训练→评估→部署→监控）
## 目标
把“会训练模型”升级为“能交付一个可用系统”。

## 组件（最小闭环）
- scripts/train.py：训练并保存模型
- scripts/eval.py：离线评估 + 误差分析
- service/main.py：FastAPI推理服务
- docker/Dockerfile：容器化
- monitoring/drift_check.py：简单漂移检查（统计分布变化）

## 如何推进（建议）
1) 先跑通（CPU即可）
2) 把合成数据换成真实数据（你自己的业务数据/公开数据）
3) 增加日志与实验记录（CSV或MLflow）
4) 加入自动化测试与CI
