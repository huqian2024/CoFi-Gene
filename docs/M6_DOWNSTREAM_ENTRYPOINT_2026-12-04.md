# M6 下游入口（2026-12-04 在 main 实现）

问题背景：M6 报告（[`M6_ROLE_EXPERIMENT_2026-11-30.md`](M6_ROLE_EXPERIMENT_2026-11-30.md)、
[`M6_ABC_MULTIVIEW_RESULTS_2026-12-03.md`](M6_ABC_MULTIVIEW_RESULTS_2026-12-03.md)）给出了结论，
但本仓库一直没有下游入口（D-035 卡在"等 `codex/m6-downstream`"），无法复核任何一条下游数字。
本次按 `AGENTS.md` §4.4 把入口补齐，并把报告暴露的三个问题直接做进程序：

1. **历史 DE 频率基线强于所有神经表示**（每目标 AP 0.3239 vs B6/B0 0.3171）；
2. **目标端与响应端的角色不对称**（B6 放目标端 +0.0225，放响应端 −0.0260）；
3. **"到底用没用目标表示"** 需要置零与目标置换两个对照才能回答。

## 入口

```bash
# 角色对照：目标端用冻结的上游表示，响应端用原始特征（服务器口径）
python scripts/run_downstream_de.py --dataset data/processed/real_v1_1 \
    --config configs/data.yaml \
    --checkpoint runs/m5_1/stage1/s1_b6_xfer_drop00_adj_seed42/model.pt \
    --target-source checkpoint --response-source b0 --seed 42 \
    --out-dir runs/m6/role/b6_target_b0_response

# 置零对照（训练与评估都把 128 维目标向量置零）
python scripts/run_downstream_de.py ... --target-source zero --out-dir runs/m6/role/zero_target

# 只看计划，不加载数据、不训练
python scripts/run_downstream_de.py ... --dry-run
```

`--checkpoint` 可以是任意 B0–B7 的 `model.pt`；`--response-checkpoint` 允许两端用不同表示；
`--de CONTEXT=PATH` 与 `--config`（读 `de_tables`）二选一。

## 协议（与 `AGENTS.md` §4.4 一致）

| 项 | 实现 |
| --- | --- |
| 输入 | `[目标基因表示; 响应基因表示; ref_mean; 细胞系 one-hot]`；真实数据 128+128+1+4 = **261 维**，维度由数据算出，不写死 |
| 标签 | `cofi_gene.pie_io.de_labels` 的**唯一**规则（默认 `p_adj < 0.05`，无 log2FC 门槛） |
| 划分 | 直接用 `dataset.json` 记录的 `target_splits`；**按扰动目标分组**，训练前断言三组互斥 |
| 冻结 | 上游权重不参与训练，`model.encode` 只做一次前向；只有 MLP 可训练 |
| MLP | `261→128→64→1`、Adam lr 1e-3、batch 65536、≤12 epoch、patience 3、按**验证集每目标 AP**选权重 |
| 评估 | 测试集只评一次（选完 epoch 之后） |

## 指标（三层一起报）

| 指标 | 定义 | 用途 |
| --- | --- | --- |
| **每目标 macro AP** | 每个未见扰动目标内的 AP，再对目标等权平均；**无阳性目标不计入均值但计数** | 主指标（`metric: "macro_target_ap"`） |
| 目标×细胞系 AP | 每个 `(目标, 细胞系)` 组内 AP 等权平均；**无阳性组按 0 计** | 与报告同口径 |
| 整体 AP | 测试集全部行合并的 AP | 与主指标可能给出不同排序，必须一起报 |
| 阳性率 | 测试行正例比例 | 解释 AP 的基线 |

## 三个对照（都不是可选项）

| 对照 | 实现 | 回答的问题 |
| --- | --- | --- |
| `frequency` | 训练目标的 `(细胞系 × 响应基因)` DE 频率，两条伪计数向该细胞系阳性率收缩；**只用训练目标拟合** | 神经表示是否超过"不看目标基因"的历史基线 |
| `--target-source zero` | 训练与评估都把目标向量置零（报告口径的置零对照） | 增益是否来自目标表示而非响应基因+细胞系+对照表达 |
| `--controls zero-target` | 同一个训练好的 MLP，评估时把目标块置零 | 模型对目标块的依赖程度（诊断） |
| `--controls permuted-target` | 同一个模型，测试目标的目标向量按无不动点置换互换（默认 3 次取均值） | 是否真的用到了**正确**的跨图对应 |

## 本地验证（合成数据，1–2 epoch，仅证明管线）

```
tests/test_downstream.py ................................ 18 passed
pytest -q .............................................. 426 passed, 1 skipped
```

端到端（`tests/test_downstream.py::test_cli_end_to_end_on_the_synthetic_dataset`）产出的 `metrics.json`
包含：`metric`、`dataset.dataset_sha256`、`embeddings.target/response` 来源、`coverage`（丢弃行计数）、
`target_split`、`mlp`（预算 + 最优 epoch + 参数量）、`val`/`test` 三层指标、`baselines.frequency`、
`baselines.permuted_target`、`comparisons.test_vs_frequency`、`notes`。

## 与服务器 M6 结果的关系（重要）

- 本入口是 **main 上的独立实现**，与服务器 `codex/m6-downstream`（`8ff31f8`）**不是同一份代码**，
  两者的数字**不能互换引用**；要复现服务器表格必须拿到那份代码或按其脚本重跑。
- 服务器 M6 用的输入是"目标表示 + 响应表示 + 细胞系 + 对照表达"；本实现的细胞环境用 **one-hot**，
  `ref_mean` 未做标准化。若团队确认服务器用了连续细胞系特征或标准化，需要改一行并在报告中说明。
- 历史数字（B0 macro 0.2946、B4 micro 0.3471 等）来自旧上游权重与旧负样本；新版上游权重（11-30 复测）
  下的下游数字仍需用本入口重跑。

## 已知限制

- 本机没有 PIE parquet 与 `real_v1_1`，因此**没有真实数据结果**；合成用例只是代码证据。
- 频率基线的收缩强度（2 条伪计数）与服务器报告一致，但未做敏感性分析。
- 目标置换默认 3 次（报告用 3 次 MLP 种子 × 3 次置换 = 9 次评估）；`--permutations` 可调。
