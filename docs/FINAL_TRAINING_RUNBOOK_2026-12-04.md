# 最终训练 Runbook（2026-12-04）

> 目标：在服务器上按顺序跑完「数据审计 → M5.1 Stage 1/2/3/4/5 → Week 7 聚合与三类图 → M6 下游」，
> 每一步都有可核验的产物。细节命令在 `docs/M5_1_SERVER_TRAINING_GUIDE.md`（Stage 0–5）与
> `docs/WEEK7_SERVER_TRAINING_GUIDE.md`（聚合/出图/下游），本文只给**顺序、判据和故障处理**。

## 0. 前置（10 分钟）

```bash
git pull --ff-only origin main
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch  # 按服务器驱动选 wheel
python -m pip install -e '.[dev,data]'
python scripts/check_environment.py          # 必须看到 CUDA available
python -m pytest -q                          # 期望 426 passed, 1 skipped
```

判据：`pytest` 无 failed。若 CUDA 相关用例失败，先解决环境问题，**不要**用 CPU 跑正式矩阵。

## 1. 数据（先做，做不通不要往下走）

```bash
# 1.1 填 configs/data.yaml 的 string_links / string_info / gene_text / gene_order / de_tables
python scripts/build_dataset.py --config configs/data.yaml --out data/processed/real_v1_1
python scripts/audit_dataset.py --dataset data/processed/real_v1_1 --out runs/m5_1/audit.json

# 1.2 困难负样本版本（Stage 3 用；与 real_v1_1 同划分、只换负样本）
python scripts/build_dataset.py --config configs/data.yaml --out data/processed/real_v1_1_deg
python scripts/audit_dataset.py --dataset data/processed/real_v1_1_deg --out runs/m5_1/audit_deg.json
```

判据：两份审计 `status=PASS`、`failed_ids=[]`，并记下每通道的 `visible_in_other_encode` 与比例
（报告必须写这两个数）。**审计 FAIL 时停止**：`--audit warn` 只用于诊断，不能用于正式训练。

## 2. 冒烟（5 分钟，先证明链路通）

```bash
python scripts/run_experiments.py --stage 0 --dataset data/processed/real_v1_1 --out-dir runs/smoke/stage0
python scripts/run_experiments.py --stage 1 --dataset data/processed/real_v1_1 \
    --only-models b1 --epochs 2 --out-dir runs/smoke/stage1
python scripts/run_experiments.py --stage 3 --dataset data/processed/real_v1_1_deg \
    --only-models b1 --frozen-from runs/smoke/stage1 --out-dir runs/smoke/stage3
python scripts/run_downstream_de.py --dataset data/processed/real_v1_1 --config configs/data.yaml \
    --checkpoint runs/smoke/stage1/s1_b1_xfer_drop00_adj_seed42/model.pt \
    --target-source checkpoint --response-source b0 --epochs 1 --max-rows 20000 \
    --out-dir runs/smoke/m6
```

判据：四步都返回 0；`stage1/.../metrics.json` 有 `status=complete`、`audit.status=PASS`、`dataset.dataset_sha256`；
`stage3/.../eval.json` 有 `identity` 与 `reproduces_checkpoint: true`；`m6/.../metrics.json` 同时含
`test`（三层指标）、`baselines.frequency`、`baselines.permuted_target`。冒烟产物放 `runs/smoke/`，不要复用。

## 3. 正式上游矩阵（M5.1）

```bash
# Stage 1：B0–B7，Protocol A、均匀负样本、0% 删边（8 格）
python scripts/run_experiments.py --stage 1 --dataset data/processed/real_v1_1 --device cuda --resume
# Stage 2：B1/B2/B4/B5，严格遮蔽（4 格）
python scripts/run_experiments.py --stage 2 --dataset data/processed/real_v1_1 --device cuda --resume
# Stage 3：冻结 Stage 1 检查点，在困难负样本上评分（8 格，不训练）
python scripts/run_experiments.py --stage 3 --dataset data/processed/real_v1_1_deg \
    --frozen-from runs/m5_1/stage1 --device cuda --resume
# Stage 4：监督感知删边 0%/50%（12 格）
python scripts/run_experiments.py --stage 4 --dataset data/processed/real_v1_1 --device cuda --resume
# Stage 5：三种子 42/43/44（24 格）
python scripts/run_experiments.py --stage 5 --dataset data/processed/real_v1_1 --device cuda --resume
```

`--resume` 只在**记录可核验**时跳过：`status=complete` + 模型/种子/比例/数据目录与 sha256 + `model.pt`/`config.json`
+ `audit.status=PASS`。看到 `not reused (<原因>)` 说明该格会重跑，这是预期行为。中断后重跑同一条命令即可。

判据：每个 stage 打印 `N/N complete`；`stage<k>_summary.json` 的 `diagnostics.duplicate_observations == []`。
Stage 4 的 Markdown 必须把 0% 与 50% 分成两列（`A@drop00` / `A@drop50`）；若出现单列且 `n` 翻倍，说明是旧代码。

## 4. 聚合与三类图（Week 7）

```bash
python scripts/aggregate_seeds.py --runs runs/m5_1/stage5 --out-dir runs/week7/aggregate
python scripts/make_figures.py --kind upstream \
    --input runs/week7/aggregate/seed_aggregate.json --out figures/week7/fig1a_upstream.svg
python scripts/make_figures.py --kind robustness \
    --input runs/m5_1/stage4/stage4_summary.json --channel A \
    --out figures/week7/fig2_robustness_A.svg
python scripts/make_figures.py --kind robustness \
    --input runs/m5_1/stage4/stage4_summary.json --channel A --metric roc_auc \
    --out figures/week7/fig2_robustness_A_auroc.svg
python scripts/export_feedback_case.py \
    --checkpoint runs/m5_1/stage1/s1_b7_xfer_drop00_adj_seed42/model.pt \
    --dataset data/processed/real_v1_1 --channel A --top-k 12 \
    --out runs/week7/cases/case_b7_A.json
python scripts/make_figures.py --kind feedback \
    --input runs/week7/cases/case_b7_A.json --out figures/week7/fig3_feedback_A.svg
```

判据：`seed_aggregate.json` 的 `integrity.blocking` 必须为 `false`（同一条件、无重复 seed）；
`budget.n_saturated` 必须写进报告；鲁棒性图 AP 与 AUROC 各一张，纵轴与数值必须一致。
`make_figures` 拒绝出图时先看 `warnings`（混了数据集/协议/比例），**不要**直接 `--allow-warnings`。

## 5. 下游 DE（M6，主指标 = 未见扰动目标的每目标 macro AP）

矩阵模式一条命令跑完 8 个上游表示 × 3 个 MLP 种子（DE 表只加载一次）：

```bash
python scripts/run_downstream_de.py --dataset data/processed/real_v1_1 \
    --config configs/data.yaml \
    --models b0 b1 b2 b3 b4 b5 b6 b7 --seeds 42 43 44 \
    --frozen-from runs/m5_1/stage1 \
    --target-source checkpoint --response-source b0 --device cuda --resume \
    --out-dir runs/m6/role/b7_b0_matrix
# 置零对照（训练与评估都把目标向量置零）单独跑一次
python scripts/run_downstream_de.py --dataset data/processed/real_v1_1 \
    --config configs/data.yaml \
    --checkpoint runs/m5_1/stage1/s1_b6_xfer_drop00_adj_seed42/model.pt \
    --target-source zero --response-source b0 --device cuda \
    --out-dir runs/m6/role/zero_target
```

判据：`runs/m6/role/<matrix>/downstream_summary.json` 里有每个模型的 `n / mean / std / per_seed`，
以及 `baselines.frequency`、`baselines.permuted_target`；`failures` 必须为空（有失败会返回码 1 并列出）。
每份单跑 `metrics.json` 还要有 `test.target_context_ap`、`test.overall_ap`、`test.positive_rate`。
**报告必须同时给频率基线与置换对照**：只报神经模型的绝对 AP 无法判断"表示是否有用"。
`--response-source b0` 要求 `dataset.X` 与上游表示同宽（真实数据都是 128）；若宽度不同，用
`--response-source checkpoint` 或 B0 检查点。

## 6. 报告表格（Week 8 交付物，脚本生成，禁止手抄）

```bash
python scripts/run_baselines.py --dataset data/processed/real_v1_1 --out-dir runs/m5_1/baselines
python scripts/make_report_tables.py \
    --baselines runs/m5_1/baselines/real_v1_1.json \
    --stage5 runs/m5_1/stage5 --stage4 runs/m5_1/stage4 \
    --downstream runs/m6 --out-dir runs/report/tables
python scripts/make_figures.py --kind downstream \
    --input runs/report/tables/downstream_table.json \
    --out figures/week7/fig1b_downstream_de.svg
```

产出：`tables.json`（含输入清单与 `missing`）、`tables.md`（四张表：基线 / 上游三种子 + 配对差 /
鲁棒性分比例 / 下游三层指标 + 两个对照）、`downstream_table.json`（图 1b 的输入）。
返回码 2 表示有表缺失——先补齐对应 Stage，不要手填数字进报告。


## 7. 交付前自检

- [ ] `runs/m5_1/stage*/stage*_summary.json` 全部 `complete`，没有 `incomplete` 行（有就带原因贴出来）
- [ ] 审计 PASS 的 `visible_in_other_encode` 与比例已记录（Protocol A 的结论只能表述为"跨证据迁移"）
- [ ] Stage 5 的 `budget.n_saturated` 已写进报告（预算仍是硬约束）
- [ ] 三种子给 `mean ± 样本标准差`，并写成对差值（同 seed 先差再平均）
- [ ] 下游同时给频率基线、置零与置换对照，三个指标层级都报
- [ ] `runs/report/tables/tables.json` 的 `missing` 为空（返回码 0），且 `tables.md` 四张表齐全
- [ ] 图 1a/2/3/1b 都由脚本生成（无手抄数字）
- [ ] 没有把测试集用于选 epoch、选模型或选超参

## 8. 常见故障

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `--resume` 报 `not reused (other dataset)` | 目录里是另一份数据的旧结果 | 换 `--out-dir`，或确认后删除该格目录 |
| 审计 `A06` FAIL | 数据目录与脚本解析的目录不一致 | 用同一个 `--dataset` 路径；本版已修复，若仍出现请贴命令 |
| Stage 3 报 `missing frozen checkpoint` | Stage 1 未完成或 `--frozen-from` 指错 | 先跑完 Stage 1，或显式传 `--frozen-from` |
| 下游 `no DE row survives the graph-coverage filter` | DE 基因与图节点交集为空 | 检查 `configs/data.yaml` 的 `de_tables` 与 `gene_order` 是否同一批基因 |
| 下游宽度不一致报错 | 两端表示宽度不同（如 16 维特征 + 128 维 GCN） | 两端用同一来源，或响应端改用 B0 检查点（128 维） |
| `aggregate_seeds` 的 `blocking=true` | 目录里混了不同比例/协议/数据集 | 按 `integrity.reasons` 分组重跑或分表 |

## 9. 需要回传

`runs/m5_1/stage*/`（逐格 `metrics.json` / `eval.json` / `audit.json` / `model.pt`）、`runs/week7/aggregate/`、
`figures/week7/*.svg`、`runs/week7/cases/*.json`、`runs/m6/**/metrics.json`，以及每个 stage 的 `*.md` 汇总。
数据、权重、日志按 `AGENTS.md` 约定**不入库**。

