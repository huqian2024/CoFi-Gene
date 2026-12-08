# selective_v3：视图选择读头、注意力候选池、训练预算与残差检索（2026-12-08）

本文件记录本轮**只增不改**的代码变更：目标、公式、开关、等价性证据、运行方式与边界。
代码判据全部来自中期报告（`docs/MIDTERM_REPORT_2026-12-08.md`）的四条实测结论，
决策记录见 `docs/DECISIONS.md` 的 **D-047 / D-048 / D-049**。

## 1. 改动边界（先说没改什么）

| 未改 | 说明 |
| --- | --- |
| 模型编号 | 仍是 **B0–B7**（`AGENTS.md` §5）。新内容只是 `model.implementation` 的第三个取值，不是 B8。 |
| `legacy` / `source_specific_v2` | 数学、`state_dict` 键、run 名 hash、checkpoint 语义全部保留；`configs/b0–b7.yaml` 的 resolved hash 实测未变（`bd7bb75ec0f2`/`f3160ec62e2d`/`0ea7242eb7f9`/`f2ebde49513f`/`eb0a3fe0c5a8`/`29ee907107e4`/`a4456156d5fd`/`5df6a41740ac`）。 |
| 优化器/预算默认值 | `lr=0.01`、`epochs=200`、`eval_every=10`、`patience=50`、`grad_clip=5` 不变；`lr_schedule` 默认 `none`。 |
| 数据协议 | 划分、负采样、可见性协议、审计、冻结评估、`--resume` 身份规则不变。 |
| 严格装载 | 所有 checkpoint 仍走 `strict=True`（不使用 `strict=False` 掩盖结构差异）。 |

新增文件：

| 文件 | 作用 |
| --- | --- |
| `src/cofi_gene/models/export_gate.py` | `ViewSelectionReadout`（A1） |
| `tests/test_selective_v3.py` | 23 个用例：逐模型等价、门控初始化、梯度来源、候选池、配置校验、训练集成 |
| `tests/test_downstream_residual_features.py` | 9 个用例：设计矩阵加列、折外邻居特征、训练/打分宽度一致、CLI 校验 |
| `configs/{b4,b5,b6,b7}_v3.yaml` | 四个可直接运行的 v3 配置 |

追加（未改写原逻辑）：`models/attention.py`（`candidate_mode`）、`models/__init__.py`（`selective_v3` 分支
+ `forward_with_export`）、`config.py`（新实现版本 + 5 个可选键）、`train.py`（schedule / 导出辅助损失 /
budget 块）、`downstream.py`（`extra_features` + `neighbor_prior_features`）、`scripts/run_downstream_de.py`
（`--residual-features`）。

## 2. A1 视图选择读头（`model.export_gate`）

问题：`v2` 的导出是**固定 1:1** 的 `E_A + E_B`。B7 在 A/B 上 0.9593 / 0.9619，而 B1/B2 是 0.9612 / 0.9669——
当某基因对在一个视图里更清楚时，固定等权必然把另一个视图的噪声一起加进去。

    s        = tanh(W_g [Z_A ; Z_B] + b_g)        # [N, fusion_dim]，零初始化
    E_export = (1 + s) ⊙ E_A + (1 − s) ⊙ E_B

- `s = 0`（初始化）→ `E_export = E_A + E_B`，与 v2 **逐位相同**；`s → +1` → `2E_A`；`s → −1` → `2E_B`。
- 只替换导出；`E_A`/`E_B` 仍分别是 A/B 通道 BCE 的打分对象 ⇒ **门控不改变监督**。
- 参数代价：`Linear(2·hidden → fusion_dim)`，真实规模 128/128 时为 **32,896**。
- 梯度：门控零初始化 ⇒ 通道 loss 对它的梯度为 0。它只从 `optim.export_loss_weight` 的辅助项得到梯度：

      L_export = mean_c BCE( head_c(E_export), 训练边_c ∪ neg_train_c )

  即"导出向量必须同时解释两个通道观测到的训练边"。这条辅助项只读 `part.train` / `neg_train`，
  永不接触 val/test 边（`CoFiGene` 的泄漏防线不受影响）。默认权重 **0**，此时门控保持恒等。
- 分析与报告：`model.export_view_weights(x, adj)` 返回 `{A: 1+s, B: 1−s}`（inspection only，重跑一次编码，
  与 `fusion_representations` 同一约定）。

## 3. A2 注意力候选池（`model.attention_candidates`）

问题：2 候选 softmax 只有 1 个自由度；B5 参数翻倍仍低 0.016–0.026。

    two :  candidates = [ h_A , h_B ]
    bank:  candidates = [ h_A , h_B , (h_A+h_B)/2 , h_A−h_B ]

`h` 形状 `[N,2,d]`；bank 时 K/V 为 `[N,4,H,d_head]`，softmax 落在 4 个候选上（`candidate_names` 命名该轴）。
`own`/`cross` 复用来源特异投影，`mean`/`diff` 各有独立 K/V（唯一新增参数：4 × `Linear(d,d)`；d=128 时
**66,048**）。`"two"` 模式**不构造** `extra_key`/`extra_value`，因此旧 checkpoint 的 `state_dict` 键完全一致。
`model.attention_candidates=bank` 只对 B5/B6 合法（gate 路线没有注意力）。

## 4. A3 反馈顺序

不变：`v2`/`v3` 都是「编码 → 融合 → 来源读出打分 → 调权 → 重编码 → 再融合 → 最终监督/导出」，
`alpha=0` 在额外编码前短路。这一条是 12-06 服务器单种子看到 `B6 > B5` 的配置，v3 原样保留。

## 5. B 训练预算与记录（D-048）

| 键 | 默认 | 行为 |
| --- | --- | --- |
| `optim.lr_schedule` | `none` | `cosine`：`lr_t = lr·0.5·(1+cos(π·(t−1)/(epochs−1)))`，第 1 轮等于基础 lr，最后一轮到 0（`scheduled_lr` 纯函数，有单调性/端点用例）。仅此模式往 history 写 `lr`。 |
| `optim.export_loss_weight` | `0` | 导出辅助 BCE 的权重；>0 时要求 `export_gate=true`（配置层与训练层双重校验）。 |
| `optim.record_budget` | `false` | 写 `metrics.json.budget = {lr_schedule, base_lr, epochs, epochs_used, best_epoch, saturated, final_lr, export_loss_weight}`；`saturated = (best_epoch == epochs)` 就是中期报告缺的那个标志。 |

`budget` 块仅在 `record_budget`、`lr_schedule≠none`、`export_loss_weight>0` 三者之一成立时出现，
所以未开启的运行键集与历史一致（有用例断言"没有 budget 键"）。

## 6. C 残差 × 检索（D-049）

    --downstream-mode frequency_residual --residual-features neighbor

设计矩阵从 `[e_target; e_response; ref_mean; context]` 变为 `[..., p, n, n−p, supported]`：

- `p/n` 与 `neighbor_frequency` 同一实现（`build_neighbor_reference` + `score_neighbor_rows`，k=16、τ=4）；
- 训练行 **折外**（按扰动目标分组，折与 `--prior-folds/--prior-fold-seed` 一致），验证/测试用全训练库；
  单折被拒绝（否则会检索到自己），`score_neighbor_rows` 本身也会拒绝目标重叠；
- 未测邻居 → `n=p`、`supported=0`，不产生 NaN 列；
- `n_folds + 1` 次参考表构建（每次 `[n_targets, n_genes]` × 细胞系）是这条路的成本，已在 docstring 写明；
- `--resume` 身份包含 `kind/k/tau/smoothing/n_folds/fold_seed`，换参数不会复用旧格子。

## 7. 等价性与测试证据（本机 CPU，2026-12-08）

```
python -m compileall -q src scripts        # OK
python -m pytest -q                        # 462 passed, 1 skipped（430 → 462，+32）
python -m pytest -q tests/test_selective_v3.py                 # 23 passed
python -m pytest -q tests/test_downstream_residual_features.py # 9 passed
```

关键断言：

1. `selective_v3` 两开关默认时对 **B4/B5/B6/B7** 与 `source_specific_v2` 的 `state_dict` 键完全相同、
   可 `strict` 互相装载、`forward` 与 `encode` 输出 `torch.equal`。
2. 端到端同种子两次训练（b4，v2 vs v3）`history.train_loss` 与 `test` 完全相等。
3. 门控零初始化时 `encode` 与 v2 相等、`export_view_weights` 全为 1；`s→+1` 时导出为 `2E_A`。
4. 只对通道张量求 loss 时门控梯度为 0；对导出张量求 loss 时门控梯度非 0。
5. bank 模式注意力权重 `[N,2,H,4]` 且最后一个轴和为 1；`"two"` 模式不新增任何 `extra_*` 键。
6. `design_matrix(..., extra_features=None)` 与旧签名 `array_equal`；加列后前 `canonical` 列不变。
7. `neighbor_prior_features` 覆盖全部行、无 NaN、`n−p` 列严格成立、`support=0` 时 `n=p`、`n_folds<2` 报错。

## 8. 怎么跑

```bash
# 上游（四个 v3 配置已放在 configs/，不改 b0–b7.yaml）
python -m cofi_gene.train --config configs/b4_v3.yaml --seed 42   # gate + export gate
python -m cofi_gene.train --config configs/b5_v3.yaml --seed 42   # attention bank
python -m cofi_gene.train --config configs/b6_v3.yaml --seed 42   # bank + 反馈 + export gate
python -m cofi_gene.train --config configs/b7_v3.yaml --seed 42   # gate + 反馈 + export gate

# 等价性自检（不需要 GPU）：v3 默认开关注释掉后应与 v2 完全一致
python -m cofi_gene.train --config configs/b4.yaml --model-implementation source_specific_v2 --seed 42
python -m cofi_gene.train --config configs/b4.yaml --model-implementation selective_v3    --seed 42

# 下游：频率先验 + 残差 + 检索列
python scripts/run_downstream_de.py --dataset data/processed/<name> --de K562=... \
    --checkpoint runs/<...>/model.pt --target-source checkpoint --response-source b0 \
    --downstream-mode frequency_residual --residual-features neighbor --seed 42 \
    --out-dir runs/m6/residual_neighbor/<run>
```

CLI 覆盖开关：`--export-gate`、`--attention-candidates {two,bank}`、`--lr-schedule {none,cosine}`、
`--export-loss-weight`、`--record-budget`、`--residual-features {none,neighbor}`。

## 9. 已知边界（不要当成已验证结论）

1. **本轮没有在真实数据上训练**：所有证据来自合成数据的等价性/形状/梯度用例。v3 的真实 AP、`s` 的分布、
   bank 是否真的解决注意力落后，都还没有数字。
2. **v3 与 v2/legacy 不可混用**：新增参数（gate 32,896 / bank 66,048）与新的语义意味着必须重训才能比较，
   不能把 v3 的 checkpoint 当 v2 用（装载会失败，这是设计意图）。
3. **`b5.yaml`/`b6.yaml` 的 `attention_residual: false` 陷阱仍在**：这两个文件属 `legacy` 语义，改动会改 hash；
   v3 必须用 `configs/b5_v3.yaml`/`b6_v3.yaml`（它们显式置 true）。配置层会**报错**而不是静默忽略。
4. **`budget` 块要显式开启**：为了让历史 `metrics.json` 键集不变，`saturated` 不会自动出现在所有运行里。
5. **下游邻居特征是启发式输入**：k/τ 固定（与 `neighbor_frequency` 一致），未在验证集上调；成本是
   `n_folds + 1` 次参考表构建，24M 行数据上需要预留内存与时间。

