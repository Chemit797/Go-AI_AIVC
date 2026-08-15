# 初版三分支模型

## 为什么拆分

观测到的蛋白丰度同时包含细胞本身的基础状态、实验平台带来的系统差异，以及化合物处理造成的生物响应。单个 MLP 直接拟合绝对值时，三类信号容易互相替代，模型也可能只学到占比更大的背景丰度。

因此初版模型采用加性分解：

```text
y_hat = background + calibration + I[treatment] * response
```

## 三个输入块

| 分支 | 输入 | 不允许看到的内容 | 作用 |
|---|---|---|---|
| Background | 菌株、培养基、温度、时间 | 化合物、仪器与板号 | 学习未处理细胞的基础蛋白状态 |
| Calibration | data source、instrument、plate | 生物处理标签 | 学习观测平台的系统偏移 |
| Response | 菌株、化合物、培养基、温度、时间 | 测量平台字段 | 学习相对匹配对照的处理变化 |

校准输入在训练集上做中心化，并通过低秩映射输出到蛋白空间。响应分支也使用低秩解码，使 4,000 多个蛋白共享有限的响应因子。

## 三项监督

```text
absolute_loss   = MSE(y_hat, observed_proteome)
background_loss = MSE(background + calibration, real_control)
response_loss   = MSE(response, treatment - matched_control)

total = 0.25 * absolute_loss + background_loss + response_loss
```

所有 MSE 都只计算目标非缺失的位置。Water/DMSO 对照的 response 目标为零；处理样本只有在训练集中存在实验条件完全一致的对照时，才加入 response loss。

这是一版强调可解释分工的结构原型。它适合用于讨论和消融，但任何“提升”结论都必须在相同数据切分、相同指标口径和重复种子下重新验证。
