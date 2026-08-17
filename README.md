# GOAI 虚拟细胞：精简 Baseline 与三分支模型

这是 GOAI AI for Research 虚拟细胞赛题的轻量复现仓库。任务是根据菌株、化合物、培养条件和测量信息，预测处理后的酵母 `log2` 蛋白质组。

仓库只保留四个便于理解和比较的 Baseline，以及我们最初设计的三分支模型。官方数据、训练权重和提交文件不纳入 Git。

## 模型一览

| 入口 | 模型 | 核心思路 |
|---|---|---|
| `b0_mean` | 蛋白均值 | 每个蛋白都预测训练集均值，用来检查数据、尺度和评测流程。 |
| `b1_matched_control` | 匹配对照 | 寻找实验条件完全一致的 Water/DMSO 对照，作为“没有额外处理响应”的参照。 |
| `p0_onehot` | 条件 MLP | 将菌株、化合物、培养基、温度和时间编码后，用两层 MLP 直接预测蛋白质组。 |
| `p4_hash` | 特征增强 MLP | 在条件 MLP 上逐步加入训练统计先验、条件交叉、连续时间和确定性名称编码。 |
| `initial_three_branch` | 三分支模型 | 将预测拆成生物背景、实验校准和处理响应三部分，再相加得到最终结果。 |

P1-P3 仍保留在代码中作为 P4 的内部消融阶段，但不作为主入口展示。

### 进一步成品改进（在三分支架构之上）

在三分支架构上继续迭代的成品模型与完整实现，请前往 [Go-AI-Optimal](https://github.com/Chemit797/Go-AI-Optimal) 查看。

## 三分支模型

直接回归完整蛋白质组时，模型容易把基础丰度、测量偏差和药物响应混在一起。三分支模型显式拆开这三类信号：

```text
background(strain, medium, temperature, time)
+ calibration(data_source, instrument, plate)
+ I[treatment] * response(strain, chemical, medium, temperature, time)
= predicted log2 proteome
```

- 背景分支学习细胞在未处理状态下的蛋白表达底座。
- 校准分支只接收数据来源、仪器和实验板信息，用来吸收测量环境差异。
- 响应分支学习处理样本相对匹配对照的变化量；低秩输出让不同蛋白共享信息。

训练目标与最初手稿一致：

```text
loss = 0.25 * absolute_loss
     + 1.00 * background_loss
     + 1.00 * response_loss
```

其中 `absolute_loss` 约束最终蛋白质组，`background_loss` 只在真实对照上约束背景与校准之和，`response_loss` 用匹配处理与对照的差值监督响应分支。该模型是可复现的结构原型，不等同于已经获得官方榜单提升。

详细说明见 [docs/branch_model.md](docs/branch_model.md)。

## 数据

将三个官方文件放在仓库根目录：

```text
WAYB_WAYC_metadata_train_val.csv
WAYB_WAYC_proteome_raw_train_val.csv
WAYB_WAYC_metadata_test.csv
```

预处理会按 `sample_ID` 对齐数据，只使用训练集计算缺失率并保留缺失率低于 `0.80` 的蛋白，然后将正强度转换到 `log2` 空间。缺失值通过 mask 排除，不会被当作零参与训练。

## 安装

```bash
git clone https://github.com/Chemit797/Go-AI_AIVC.git
cd Go-AI_AIVC
python -m pip install -e ".[dev]"
```

要求 Python 3.10+、NumPy、Pandas、PyYAML、PyTorch 和 pytest。

## 运行 Baseline

```bash
# 无训练 Baseline
python -m goai_baseline.evaluate --config configs/baseline.yaml --variant b0_mean
python -m goai_baseline.evaluate --config configs/baseline.yaml --variant b1_matched_control

# 两个主要 MLP Baseline
python -m goai_baseline.train --config configs/baseline.yaml --variant p0_onehot
python -m goai_baseline.train --config configs/baseline.yaml --variant p4_hash
```

## 运行三分支模型

```bash
python -m goai_baseline.branch_train --config configs/baseline.yaml
python -m goai_baseline.branch_predict \
  --config configs/baseline.yaml \
  --run-dir runs/initial_three_branch-YYYYMMDD-HHMMSS
```

每次训练都会保存 checkpoint、训练曲线、验证指标、特征契约和运行 manifest。预测脚本还会检查样本顺序、蛋白列顺序、重复 ID 与非有限值。

## 验证

```bash
pytest
```

四个冻结验证场景分别评估新化合物、新菌株、双未知和时间外推。请勿把本地代理指标表述为官方 GOAI 分数。

## 目录

```text
configs/                 运行配置
docs/baseline_method.md  Baseline 细节
docs/branch_model.md     三分支模型说明
src/goai_baseline/       训练、推理与评测代码
tests/                   小数据单元与端到端测试
```

License: MIT
