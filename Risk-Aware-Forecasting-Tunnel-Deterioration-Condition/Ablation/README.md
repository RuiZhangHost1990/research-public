# 第四章表 11 与时间变化分支对照

表 11 包含 TT-ordinal、TVT（A0）、TVT+RHAL（R3）和 TVT–RCEAL。第 4.5 节另报告以 A0 为对照、移除时间变化分支的 A2。各组按年使用 2023、2024 和 2025 年相同的 412 条记录，其中五条回退记录沿用最近一次有效观测等级。各模型先平均不同种子的四等级概率，再取概率最大的等级。

## 从归档重算表 11 和 A2

在《新方案》目录执行，指定尚不存在的输出目录。

```powershell
python -B chapter4/ablation/run.py replay --output outputs/ablation_replay
```

入口核验训练材料和冻结概率的 SHA-256，复算 `ablation.json` 和逐条结果 `ablation_predictions.csv`。文件中的 `TVT_no_temporal_change` 是 A2。`run_chapter4.py replay` 将 A0、A2 及其差值单独输出到 `report/temporal_change_ablation.csv`。默认读取主包 `results` 的完整融合冻结预测。可用 `--fusion-results <目录>` 读取第 35 组的另一次运行结果。

## 重新训练四个对照

先安装主包依赖以及 `requirements-tt.txt` 中的 Excel 读取依赖。TT-ordinal 正式实验使用 8 个 CPU 线程。A0、R3 和 A2 的正式日志记录使用一张 NVIDIA A100-SXM4-80GB 和 PyTorch 2.2.0。选择 `--device cuda` 时使用 CUDA 版 PyTorch。不同硬件或版本重训的数值可能存在差异。

```powershell
python -B chapter4/ablation/run.py train --kind all --device cuda --output outputs/ablation_training
python -B chapter4/ablation/run.py replay --tt-results outputs/ablation_training/tt --tvt-results outputs/ablation_training/tvt --output outputs/ablation_retrained_scores
```

使用 `--device cpu` 可在 CPU 上训练 TVT 三组。`--kind tt` 仅训练 TT-ordinal，`--kind tvt` 训练 A0、R3 和 A2。正式默认配置覆盖三年，每组使用 `20260923–20260927` 五个种子，每次训练 10 轮。可用 `--years 2024 --epochs 1 --seeds 20260923 --tt-threads 1 --device cpu` 做短测试。短测试使用的轮数和种子数与正式结果不同。

## 资料位置

- `archive/tt` 保存 TT 最长窗口（2018 年至各目标年的前一年）的五种子集成概率、逐条等级及种子指标。归档源的校验值保存在 `manifest.json`。
- `archive/tvt` 保存 A0、R3、A2 各 15 次正式训练的四等级概率、方向概率和训练日志。A2 由原服务器归档逐文件核验复制，校验值和原归档凭据哈希见 `manifest.json`。
- `tt_source/inputs` 含 TT 需要的四份已处理工作簿。训练使用固定四年基准窗口拟合预处理和类别权重，并使用完整历史窗口训练与预测。
- `../../bundle/data/tvt` 含 A0、R3 和 A2 共用的三年冻结输入及独立评分标签。模型定义从 `../../bundle/model_code` 加载。
- `source_archive` 保存原始训练与汇总代码。当前稿的直接入口为 `run.py`。
