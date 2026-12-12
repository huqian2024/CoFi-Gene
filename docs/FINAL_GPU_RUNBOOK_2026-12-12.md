# 期末汇报的 GPU 执行清单（2026-12-12）

> 面向：负责服务器/GPU 的同学。代码侧已就绪并推送到 `main`，本文件是**唯一执行顺序**。
> 全部命令都在仓库根目录、`main` 分支上执行；每一步都有判据，判据不过不要进入下一步。

## 0. 先读：本轮口径（三条决定，不要各自发挥）

| 项 | 取值 | 为什么 |
| --- | --- | --- |
| 上游主线版本 | **`source_specific_v2`**（B4–B7） | 12-09 的 v3 试跑显示：导出门控只影响下游导出、bank 在单种子下无收益；v2 是三种子最干净的主线，v3 只作消融 |
| 训练预算 | `--lr-schedule cosine --record-budget`，**所有模型统一** | 中期报告发现 17/24 格顶到 200 轮上限；换预算必须全员一起换，否则不可比 |
| 下游主线 | `--downstream-mode frequency_residual --residual-features neighbor` | 12-09 单种子：+0.0250(v2) / +0.0276(v3)，是"只用残差"(+0.006) 的 3–4 倍 |
| 主指标 | 每目标 macro AP（不变） | `AGENTS.md` §4.4 |

**B0–B3 与实现版本无关**（没有 per-source read-out），所以 B0–B3 用默认（legacy）配置、
B4–B7 用 `--model-implementation source_specific_v2`，但**两者必须同一预算**（都带 cosine）。

## 1. 前置检查（约 10 分钟）

```bash
git fetch origin && git checkout main && git pull --ff-only
git log --oneline -1          # HEAD 应包含本文件对应的提交
python -m pip install -e '.[dev,data,train]'
python -m pytest -q           # 期望 476 passed, 1 skipped（CUDA 用例按机器 skip）
python scripts/audit_dataset.py --dataset data/processed/real_v1_1     --out runs/final/audit.json
python scripts/audit_dataset.py --dataset data/processed/real_v1_1_deg --out runs/final/audit_deg.json
```

判据：两个审计都 `PASS`；否则停下（数据身份变了，后面全部不可比）。

## 2. 上游消融：B0–B7 × 3 seeds（约 20 分钟）

```bash
DATASET=data/processed/real_v1_1

# 0) v2 语义的配置副本：configs/b5.yaml、b6.yaml 的 attention_residual 是 false
#    （legacy 语义），而 v2/v3 必须为 true。仓库里的这两份不能改（会改 hash），
#    所以复制一份到 runs/final/configs_v2/ 并只改这两行。
mkdir -p runs/final/configs_v2 && cp configs/*.yaml runs/final/configs_v2/
sed -i 's/attention_residual: false/attention_residual: true/' \
    runs/final/configs_v2/b5.yaml runs/final/configs_v2/b6.yaml
grep -n attention_residual runs/final/configs_v2/b5.yaml runs/final/configs_v2/b6.yaml
# 期望两行都是 attention_residual: true

# 2a) B0–B3（实现版本无关，用仓库原配置）
python scripts/run_experiments.py --stage 5 --dataset $DATASET \
  --only-models b0 b1 b2 b3 --lr-schedule cosine --record-budget \
  --device cuda --resume --out-dir runs/final/stage5_base

# 2b) B4–B7（v2 语义，run 名带 _v2 后缀；用上面的配置副本）
python scripts/run_experiments.py --stage 5 --dataset $DATASET \
  --only-models b4 b5 b6 b7 --model-implementation source_specific_v2 \
  --config-dir runs/final/configs_v2 \
  --lr-schedule cosine --record-budget \
  --device cuda --resume --out-dir runs/final/stage5_v2
```

判据：两目录各 12 格（4 模型 × 3 种子）且 `stage5_summary.json` 完整；
记录 `budget.saturated` 的个数（**期望 0–4**，若仍 ≥10 要在报告里说明预算仍紧）。

## 3. 冻结 checkpoint（Stage 1）与困难负样本（Stage 3）（约 10 分钟）

下游矩阵和 Stage 3 都读 **Stage 1** 的 checkpoint：`s1_<model>_xfer_drop00_adj_seed42[_v2]`。

```bash
python scripts/run_experiments.py --stage 1 --dataset $DATASET \
  --only-models b0 b1 b2 b3 --lr-schedule cosine --record-budget \
  --device cuda --out-dir runs/final/stage1_base

python scripts/run_experiments.py --stage 1 --dataset $DATASET \
  --only-models b4 b5 b6 b7 --model-implementation source_specific_v2 \
  --config-dir runs/final/configs_v2 \
  --lr-schedule cosine --record-budget \
  --device cuda --out-dir runs/final/stage1_v2

DEG=data/processed/real_v1_1_deg
python scripts/run_experiments.py --stage 3 --dataset $DEG \
  --only-models b0 b1 b2 b3 --frozen-from runs/final/stage1_base \
  --device cuda --out-dir runs/final/stage3_base

python scripts/run_experiments.py --stage 3 --dataset $DEG \
  --only-models b4 b5 b6 b7 --model-implementation source_specific_v2 \
  --frozen-from runs/final/stage1_v2 --device cuda --out-dir runs/final/stage3_v2
```

判据：8 份 `eval.json` 齐全，且都记录 `reproduces_checkpoint: true`。
Stage 3 只读 checkpoint 自带的 config（不需要 `--config-dir`），但要看 `--model-implementation`
才能拼出 `_v2` 的 run 名。

## 4. 实验二（缺边 10/30/50%）与实验三（错位）（约 1 小时）

```bash
for SEED in 42 43 44; do
  python scripts/run_robustness.py --dataset $DATASET \
    --models b0 b1 b2 b3 --ratios 0 0.1 0.3 0.5 --seed $SEED \
    --lr-schedule cosine --record-budget --device cuda \
    --out-dir runs/final/robust_base --summary-name summary_seed$SEED

  python scripts/run_robustness.py --dataset $DATASET \
    --models b4 b5 b6 b7 --ratios 0 0.1 0.3 0.5 --seed $SEED \
    --model-implementation source_specific_v2 --config-dir runs/final/configs_v2 \
    --lr-schedule cosine --record-budget --device cuda \
    --out-dir runs/final/robust_v2 --summary-name summary_seed$SEED
done

# 实验三：只打乱跨图对应（B3 + B4–B7），ratio 0
for SEED in 42 43 44; do
  python scripts/run_robustness.py --dataset $DATASET --models b3 \
    --ratios 0 --misalign-cross-view --seed $SEED \
    --lr-schedule cosine --record-budget --device cuda \
    --out-dir runs/final/misalign_base --summary-name summary_seed$SEED

  python scripts/run_robustness.py --dataset $DATASET --models b4 b5 b6 b7 \
    --ratios 0 --misalign-cross-view --seed $SEED \
    --model-implementation source_specific_v2 --config-dir runs/final/configs_v2 \
    --lr-schedule cosine --record-budget --device cuda \
    --out-dir runs/final/misalign_v2 --summary-name summary_seed$SEED
done
```

判据：鲁棒性 96 格 + 错位 15 格，每格一份 summary；每个 summary 顶部的
`model_implementation` / `lr_schedule` 与命令一致（既是防串台标记，也是图注要写的内容）。

## 5. 下游：频率先验 + 邻居检索 + 残差 × 3 个 MLP 种子（半天，长杆）

DE 表只读一次，因此一个目录一次调用跑 4 个模型 × 3 个种子；B0–B3 与 B4–B7 的 checkpoint
模板不同（后者带 `_v2`），分两次。

```bash
DE="--de K562=<path>/K562.parquet --de RPE1=<path>/RPE1.parquet \
    --de HepG2=<path>/HepG2.parquet --de Jurkat=<path>/Jurkat.parquet"

# 5a) B0–B3
python scripts/run_downstream_de.py --dataset $DATASET $DE \
  --models b0 b1 b2 b3 --frozen-from runs/final/stage1_base \
  --target-source checkpoint --response-source b0 \
  --downstream-mode frequency_residual --residual-features neighbor \
  --seeds 42 43 44 --device cuda --resume --out-dir runs/final/m6_nbr_base

# 5b) B4–B7（模板带 _v2）
python scripts/run_downstream_de.py --dataset $DATASET $DE \
  --models b4 b5 b6 b7 --frozen-from runs/final/stage1_v2 \
  --frozen-run-template 's1_{model}_xfer_drop00_adj_seed42_v2' \
  --target-source checkpoint --response-source b0 \
  --downstream-mode frequency_residual --residual-features neighbor \
  --seeds 42 43 44 --device cuda --resume --out-dir runs/final/m6_nbr_v2

# 5c) S 对照（只跑 B0 与 B6；同参数，只把检索查询换成 derangement）
python scripts/run_downstream_de.py --dataset $DATASET $DE \
  --models b0 --frozen-from runs/final/stage1_base \
  --target-source checkpoint --response-source b0 \
  --downstream-mode frequency_residual --residual-features neighbor \
  --residual-neighbor-swap --seeds 42 43 44 --device cuda --resume \
  --out-dir runs/final/m6_nbrswap_base

python scripts/run_downstream_de.py --dataset $DATASET $DE \
  --models b6 --frozen-from runs/final/stage1_v2 \
  --frozen-run-template 's1_{model}_xfer_drop00_adj_seed42_v2' \
  --target-source checkpoint --response-source b0 \
  --downstream-mode frequency_residual --residual-features neighbor \
  --residual-neighbor-swap --seeds 42 43 44 --device cuda --resume \
  --out-dir runs/final/m6_nbrswap_v2
```

判据：

- 5a/5b 各 12 格，`downstream_summary.json` 每模型 `n=3`；
- **S 对照必须明显低于真实特征块**（12-09 单种子：0.3481 → 0.3325、0.3507 → 0.3399）；
  若两者几乎相同，"检索用的是正确目标"这句话不能写；
- 每格 `metrics.json` 的 `residual_features.kind` 分别是 `neighbor_prior` /
  `neighbor_prior_swapped`，且 `baselines.frequency`、`comparisons.test_vs_frequency` 都在；
- 目录名自带 `_nbr` / `_nbrswap`，两者不会互相覆盖。

## 6. 交付表用的 Stage 4 与三种子曲线合并（约 15 分钟）

`make_report_tables.py` 的表 3 读 **Stage 4** 的 summary（0% 与 50% 两档），而图 2 的曲线读
`run_robustness` 的 summary；两者格式不同，各自出、各自引用。

```bash
# 6a) Stage 4（0/50，三种子）——交付表 3 用
python scripts/run_experiments.py --stage 4 --dataset $DATASET \
  --only-models b0 b1 b2 b3 --only-seeds 42 43 44 \
  --lr-schedule cosine --record-budget --device cuda --resume \
  --out-dir runs/final/stage4_base

python scripts/run_experiments.py --stage 4 --dataset $DATASET \
  --only-models b4 b5 b6 b7 --only-seeds 42 43 44 \
  --model-implementation source_specific_v2 --config-dir runs/final/configs_v2 \
  --lr-schedule cosine --record-budget --device cuda --resume \
  --out-dir runs/final/stage4_v2

# 6b) 把三种子的鲁棒性 summary 合并成一条曲线（Format A，make_figures 直接读）
python scripts/merge_robustness_summaries.py \
  --inputs runs/final/robust_v2/summary_seed42.json \
           runs/final/robust_v2/summary_seed43.json \
           runs/final/robust_v2/summary_seed44.json \
  --out runs/final/robust_v2/summary_3seed.json
# 期望 stdout: seeds=[42, 43, 44]；`.md` 里每格是 mean ± std
```

判据：`summary_3seed.json` 的 `missing` 为空（有缺格会打印并**不画那个点**）；
`stage4_*/stage4_summary.json` 的 `rows` 覆盖 8 模型 × 2 档 × 3 种子。

## 7. 出表出图（约 20 分钟，禁止手抄）

```bash
python scripts/aggregate_seeds.py --runs runs/final/stage5_base --out-dir runs/final/agg_base
python scripts/aggregate_seeds.py --runs runs/final/stage5_v2   --out-dir runs/final/agg_v2

python scripts/make_report_tables.py \
  --baselines runs/m5_1/baselines/real_v1_1.json \
  --stage5 runs/final/stage5_v2 --stage4 runs/final/stage4_v2 \
  --downstream runs/final/m6_nbr_v2 --out-dir runs/final/tables

python scripts/make_figures.py --kind upstream \
  --input runs/final/agg_v2/seed_aggregate.json --out runs/final/figures/fig1a_upstream.svg
python scripts/make_figures.py --kind downstream \
  --input runs/final/tables/downstream_table.json --out runs/final/figures/fig1b_downstream.svg
python scripts/make_figures.py --kind robustness \
  --input runs/final/robust_v2/summary_3seed.json --channel A \
  --out runs/final/figures/fig2_robustness_A.svg
python scripts/export_feedback_case.py \
  --checkpoint runs/final/stage1_v2/s1_b7_xfer_drop00_adj_seed42_v2/model.pt \
  --dataset $DATASET --channel A --top-k 10 --out runs/final/figures/case_b7_A.json
python scripts/make_figures.py --kind feedback \
  --input runs/final/figures/case_b7_A.json --out runs/final/figures/fig3_feedback_A.svg
```

判据：`runs/final/tables/tables.json` 的 `missing` 为空（缺表返回码 2）；五个产物都生成。

## 8. 回传清单（只回传 `runs/final/` 下的汇总，不要 checkpoint）

| 回传 | 说明 |
| --- | --- |
| `audit.json`、`audit_deg.json` | 数据身份 |
| `stage5_base/stage5_summary.json`、`stage5_v2/stage5_summary.json`、`agg_*/seed_aggregate.json` | 上游三种子 |
| `stage3_base/`、`stage3_v2/` 的 `eval.json` | 困难负样本 |
| `stage4_*/stage4_summary.json`、`robust_*/summary_3seed.json(.md)`、`misalign_*/summary_seed*.json` | 实验二/三 |
| `m6_nbr_*/downstream_summary.json`、`m6_nbrswap_*/downstream_summary.json` | 下游 + S 对照 |
| `tables/{tables.md,tables.json,downstream_table.json}`、`figures/*.svg`、`case_b7_A.json` | 交付表与三类图 |

## 9. 常见问题

1. **`attention_residual` 报错**：说明你在 v2 下用了仓库原版 `configs/b5.yaml` 或 `b6.yaml`
   （它们写着 `false`）。用第 2 步做的 `runs/final/configs_v2/` 副本，并确认 `--config-dir` 指过去。
2. **S 对照报 "targets overlap"**：不该出现（S 模式内部放行重叠）。若出现，说明手改过代码。
3. **下游跑太久**：先只跑 `--models b0 b6` 确认链路，再补其余；`--resume` 会跳过已核验的格子。
4. **内存**：邻居特征每个目录只算一次，峰值约 `n_folds + 1` 张 `[n_train_targets, n_genes]` 表；
   24M 行数据建议 ≥32 GB RAM。
5. **`--resume` 不认旧格子**：`_v2` / `_nbr` / `_nbrswap` / cosine 预算都是身份的一部分，改名或换参数等于换实验。
6. **别把 `runs/final/configs_v2/` 当成新配置入库**：它只是服务器上的运行副本（`runs/` 不入库），
   仓库里 `configs/b5.yaml`、`b6.yaml` 保持 legacy 语义不动。


