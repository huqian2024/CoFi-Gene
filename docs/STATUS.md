# 项目状态（每次合并 PR 后更新）

最后更新：2026-12-08（① 新增**中期报告草稿** [`docs/MIDTERM_REPORT_2026-12-08.md`](MIDTERM_REPORT_2026-12-08.md)
与提交版 [`MIDTERM_REPORT_2026-12-08.tex`](MIDTERM_REPORT_2026-12-08.tex)；② 新增**实现版本 `selective_v3`**
与训练预算开关、下游残差检索特征，全部默认关闭、逐位等价于旧版本，`pytest -q` → `462 passed, 1 skipped`）。
上一次工程状态：2026-12-04（**M5.2 本地工程修复 A–H 完成**，CPU 无 CUDA；
服务器 11-30 / 12-02 / 12-03 / 12-04 / 12-06 的报告已登记到下方索引，但其**源码与产物仍未入库**）。

阶段：M5.1 代码与协议在 main；Week 7 工具链在 main；服务器已用修复后权重跑完 48 次上游训练、8 次冻结评估、
一轮下游复测与三组附加实验（CollecTRI 一跳/两跳、三图交互），**这些结果的脚本不在本仓库**。

## 任务索引（唯一入口：结论来自哪份报告、哪个提交、哪个入口）

| # | 任务 | 日期 | 报告 | 代码提交 / 分支 | main 入口（相对路径均存在） | 产物归属 | 本地验证 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | B0–B7 上游首轮（seed 42） | 2026-11-19 | [`docs/ALL_MODELS_RESULTS_2026-11-19.md`](ALL_MODELS_RESULTS_2026-11-19.md) | 服务器首轮，提交未入库 | `python -m cofi_gene.train --config configs/b3.yaml` | 服务器 `runs/` | 未复算；仅管线用例通过 |
| 2 | M5.1 评估审计与协议修复 | 2026-11-28 | [`docs/M5_1_EVALUATION_AUDIT.md`](M5_1_EVALUATION_AUDIT.md) | main `c58b69c` | `scripts/run_experiments.py --stage 0/1/2` | `runs/m5_1/stage*/` | 合成数据 Stage 0/1/3 用例 |
| 3 | Week 7 聚合与三类图工具链 | 2026-11-28 | [`docs/WEEK7_IMPLEMENTATION_REPORT.md`](WEEK7_IMPLEMENTATION_REPORT.md) | main | `scripts/aggregate_seeds.py`、`scripts/make_figures.py`、`scripts/export_feedback_case.py` | `runs/week7/`、`figures/week7/` | 合成数据 6 格冒烟 |
| 4 | 真实数据重跑（审计 + 48 格 + 3 种子） | 2026-11-30 | [`docs/M5_1_WEEK7_REAL_RESULTS_2026-11-30.md`](M5_1_WEEK7_REAL_RESULTS_2026-11-30.md) | 服务器 `e3d4de3d4691b855c83d98f81ada8d80f5c6e048`（**未入库**，远端 `not our ref`） | `scripts/run_experiments.py`、`scripts/export_feedback_case.py` | 服务器 `/home/haoyang/CoFi-Gene-week7/runs/nov30/` | 未复算（本机无 `real_v1_1`） |
| 5 | 下游表示角色对照（6 种分配 + B2/B5） | 2026-11-30 | [`docs/M6_ROLE_EXPERIMENT_2026-11-30.md`](M6_ROLE_EXPERIMENT_2026-11-30.md) | 服务器提交（**未入库**） | **main 现有自研入口**：`scripts/run_downstream_de.py`（不等同服务器实现）；服务器脚本 `codex/m6-downstream` 仍未入库 | 服务器 `runs/nov30/role_experiment/` | main 入口：合成数据用例 + 端到端冒烟；**服务器数字未复算** |
| 6 | CollecTRI 一跳有向边 | 2026-12-02 | [`docs/M6_COLLECTRI_DIRECT_EDGE_2026-12-02.md`](M6_COLLECTRI_DIRECT_EDGE_2026-12-02.md) | 服务器（**未入库**） | **不在 main**：`collectri_probe.py` 缺失 | 服务器 `runs/collectri_20261202/` | 未复算 |
| 7 | CollecTRI 两跳路径 | 2026-12-02 | [`docs/M6_COLLECTRI_TWO_HOP_2026-12-02.md`](M6_COLLECTRI_TWO_HOP_2026-12-02.md) | 服务器（**未入库**） | **不在 main** | 服务器 `runs/collectri_20261202/` | 未复算 |
| 8 | 三图交互（A/B + CollecTRI）探索 | 2026-12-03 | [`docs/M6_ABC_MULTIVIEW_RESULTS_2026-12-03.md`](M6_ABC_MULTIVIEW_RESULTS_2026-12-03.md) | 服务器（**未入库**） | **不在 main**：三图模型不属于 B0–B7 范围 | 服务器 `runs/abc_20261202/` | 未复算 |
| 9 | M5.2 本地工程修复（A–H 工单） | 2026-12-04 | [`docs/CoFi-Gene-local-agent-guide.md`](CoFi-Gene-local-agent-guide.md) | 本次工作区（未提交前） | `scripts/run_experiments.py`、`scripts/run_robustness.py`、`scripts/make_figures.py`、`src/cofi_gene/{train,evaluate,gene_ids,dataset,audit,aggregate,feedback_report}.py`、`src/cofi_gene/models/{__init__,gcn}.py` | — | `python -m pytest -q` → **426 passed, 1 skipped**（CUDA 用例 skip） |
| 10 | M6 下游入口（主指标 + 三个对照） | 2026-12-04 | [`docs/M6_DOWNSTREAM_ENTRYPOINT_2026-12-04.md`](M6_DOWNSTREAM_ENTRYPOINT_2026-12-04.md) | 本次工作区（未提交前） | `scripts/run_downstream_de.py`、`src/cofi_gene/downstream.py` | `runs/m6_downstream/<run_name>/` | **合成数据 1–2 epoch + 18 个用例**；真实数据待 `real_v1_1`/PIE |
| 11 | Week 6 下游矩阵 + Week 8 交付表格 | 2026-12-04 | 本文 §「Week 6 / Week 8 补齐」 | 本次工作区（未提交前） | `scripts/run_downstream_de.py --models/--seeds`（矩阵模式）、`scripts/make_report_tables.py` | `runs/m6/<matrix>/downstream_summary.json`、`runs/report/tables/` | 合成数据 2×2 矩阵 + 四张表端到端；`tests/test_downstream.py`、`tests/test_week8_report_tables.py` |
| 12 | **中期报告草稿**（Proposal / Related Work / Preliminary Results） | 2026-12-08 | [`docs/MIDTERM_REPORT_2026-12-08.md`](MIDTERM_REPORT_2026-12-08.md)（内部版，含复现口径）与 [`MIDTERM_REPORT_2026-12-08.tex`](MIDTERM_REPORT_2026-12-08.tex)（**提交版 LaTeX，无复现细节**） | 本工作区，仓库基线 `16c1388` | 只读性汇总，正式图表仍由 `scripts/make_report_tables.py`、`scripts/make_figures.py` 生成 | — | **无新增代码/数字**：所有真实数据数字转录自上面第 1、4–8 行报告；`.tex` 版按课程结构重写，数字与 `.md` 一致 |
| 13 | **selective_v3 + 训练预算开关 + 残差检索特征**（代码） | 2026-12-08 | [`docs/SELECTIVE_V3_IMPLEMENTATION_2026-12-08.md`](SELECTIVE_V3_IMPLEMENTATION_2026-12-08.md)（决策 D-047/D-048/D-049） | 本工作区 | `python -m cofi_gene.train --config configs/b4_v3.yaml`（B5–B7 同名）、`scripts/run_downstream_de.py --downstream-mode frequency_residual --residual-features neighbor` | `runs/<v3 run>/`、`runs/m6/residual_neighbor/<run>/` | `pytest -q` → **462 passed, 1 skipped**（+32）；逐模型等价、门控梯度来源、候选池、折外特征均有用例 |
| 14 | 12-08 三种子复现（相似扰动频率 + 频率残差） | 2026-12-08 | [`docs/M6_FREQUENCY_REPLICATION_2026-12-08.md`](M6_FREQUENCY_REPLICATION_2026-12-08.md) | 服务器检出 `28df23e`（CPU） | `scripts/run_downstream_de.py --downstream-mode frequency_residual` | 服务器 `runs/dec08/` | 未本地复算；`neighbor_frequency` 与 12-06 逐目标完全一致，残差增益三种子全为正（已并入中期报告 §3.7） |
| 15 | 12-09 selective_v3 与邻居残差真实数据试跑 | 2026-12-09 | [`docs/SELECTIVE_V3_REAL_DATA_2026-12-09.md`](SELECTIVE_V3_REAL_DATA_2026-12-09.md) | 服务器检出 `46776ba`（GPU 已恢复） | `python -m cofi_gene.train --config configs/b4_v3.yaml`、`scripts/run_downstream_de.py --downstream-mode frequency_residual --residual-features neighbor` | 服务器 `runs/dec09/` | 未本地复算；该轮只跑 seed 42，结论见下方「2026-12-09」小节 |
| 16 | **期末 GPU 执行手册 + 两个执行层补口**（S 对照 / 入口开关 / 三种子曲线合并） | 2026-12-12 | [`docs/FINAL_GPU_RUNBOOK_2026-12-12.md`](FINAL_GPU_RUNBOOK_2026-12-12.md)（决策 D-050/D-051） | 本工作区 | `scripts/run_downstream_de.py --residual-neighbor-swap`、`scripts/run_robustness.py --model-implementation`、`scripts/merge_robustness_summaries.py` | 服务器 `runs/final/`（待跑） | `pytest -q` → **476 passed, 1 skipped**（+14）；S 对照/开关/合并/预算块均有用例，默认路径不变 |

**上机执行入口**：[`docs/FINAL_TRAINING_RUNBOOK_2026-12-04.md`](FINAL_TRAINING_RUNBOOK_2026-12-04.md) 是服务器端
一次跑完「数据审计 → Stage 1/2/3/4/5 → 聚合与三类图 → 下游 M6」的顺序表（含判据与故障处理）；
细节命令仍以 `docs/M5_1_SERVER_TRAINING_GUIDE.md` 与 `docs/WEEK7_SERVER_TRAINING_GUIDE.md` 为准。

**索引的两条读法**

- 第 4–8 行属于「**服务器已有报告，源码待取得**」：本仓库只能引用它们报告的数字，不能重跑；第 6/7/8 行连入口都没有，
  不能把论文式结果表反向拼装成 main 的实现。第 5 行现在有 **main 自研入口**（第 10 行的 `run_downstream_de.py`），
  但它与服务器 `codex/m6-downstream` 不是同一份代码，两边数字不可互换，必须重跑才能对齐。
- 第 9/10 行是工程与入口开发，**没有新增模型**：B0–B7 范围不变，合成用例只作代码证据，不代表真实数据结论。

## 2026-12-09 真实数据试跑（队友）：v3 门控/候选池与邻居残差（**单种子，seed 42**）

报告 [`docs/SELECTIVE_V3_REAL_DATA_2026-12-09.md`](SELECTIVE_V3_REAL_DATA_2026-12-09.md)。三条解读必须一起读：

1. **导出门控确实在动，但上游 AP 不该指望它动**。用真实 checkpoint 重算，`|w_A − 1|` 的均值在 B4/B6/B7
   分别是 0.3074 / 0.1823 / 0.2939，且每行 `w_A + w_B = 2` —— 门控做了按基因、按特征的重加权。
   但上游打分用的是 `E_A`/`E_B`（不是导出），所以 **v3 与 v2 的上游差异来自辅助损失 + 余弦预算 + 设备**，
   不是门控本身。把"上游 AP 没涨"当成门控失效是错的判据；门控的判据在下游。
2. **候选池（bank）在单种子下没有收益**：B5 v3 0.9499/0.9475、B6 v3 0.9491/0.9476，均低于 v2 的同格
   （B5 0.9510/0.9538、B6 0.9535/0.9595），且 B5 顶到 200 轮上限。中期报告里"2 候选选择空间太小"的假设
   **本轮没有得到支持**，终稿应按负面结果写（或至少写明"在该预算与单种子下未观察到收益"）。
3. **下游"先验 + 邻居特征 + 残差"是目前最强结果**：B6 v2 从 0.3288 升到 **0.3481**、v3 从 0.3281 升到
   **0.3507**（历史频率 0.3231），整体 AP 0.406 / 0.440。邻居特征在两个版本上分别贡献 +0.0193 / +0.0226，
   约是"只用残差"（+0.0056~+0.0061，12-08 三种子）的 **3–4 倍**。
   **但它只有单种子**，且 v2/v3 两列的设备与上游配置同时不同。

**必须补的一个对照（否则这条最强结论站不住）**：邻居特征由**真实扰动目标**的特征检索而来，所以现有的
"目标置换"对照（只置换 MLP 的目标 embedding）不能隔离表示的贡献 —— 置换后仍有 0.3325 / 0.3399 > 先验。
需要 S 型对照：固定标签与特征、只把**检索查询**换成 derangement 后的目标向量
（`neighbor_frequency` 的 S 已这么做，`--residual-features neighbor` 目前还没有）。
`neighbor_prior_features` 缺少 `query_target_index` 参数，属于**已知缺口**，不是已实现项。



方向来自中期报告的四条实测结论（融合未超单图 / 2 候选注意力落后 / 17-of-24 预算饱和 / 下游靠先验）。
本轮**不新增模型编号**（仍是 B0–B7），只加一个实现版本与三个默认关闭的开关；详见
[`docs/SELECTIVE_V3_IMPLEMENTATION_2026-12-08.md`](SELECTIVE_V3_IMPLEMENTATION_2026-12-08.md) 与决策 **D-047/D-048/D-049**。

| 项 | 内容 |
| --- | --- |
| 上游架构 A1 | `model.export_gate: true` → 导出改成 `(1+s)⊙E_A+(1−s)⊙E_B`，`s=tanh(W_g[Z_A;Z_B]+b_g)` **零初始化**（起点精确等于 v2 的和，`s=±1` 退化为单视图）。只改导出，不改编码器、头与监督 |
| 上游架构 A2 | `model.attention_candidates: bank` → B5/B6 候选池 2→4（`own, cross, (h_A+h_B)/2, h_A−h_B`）；只有 `mean`/`diff` 的 K/V 是新参数 |
| 训练 B | `optim.lr_schedule {none,cosine}`、`optim.export_loss_weight`（导出门控唯一的梯度来源，只读训练边）、`optim.record_budget`（写 `budget.saturated/epochs_used/final_lr`）；三者都不进 `DEFAULTS`，未开启时 `metrics.json` 键集不变 |
| 下游 C | `--downstream-mode frequency_residual --residual-features neighbor`：把检索先验做成残差头的输入列 `[p, n, n−p, supported]`，训练行**折外**、验证/测试用全训练库 |
| 新增文件 | `src/cofi_gene/models/export_gate.py`、`tests/test_selective_v3.py`、`tests/test_downstream_residual_features.py`、`configs/b4_v3.yaml`–`b7_v3.yaml` |
| 追加（未改写原逻辑） | `models/attention.py`、`models/__init__.py`、`config.py`、`train.py`、`downstream.py`、`scripts/run_downstream_de.py` |
| 等价性判据 | 两开关默认时 B4–B7 与 `source_specific_v2` 的 `state_dict` 键相同、可 strict 互装、`forward`/`encode` **`torch.equal`**；同种子端到端训练 loss 与 test 相等；`b0–b7` 的 resolved hash 实测未变 |
| 测试 | `pytest -q` → **462 passed, 1 skipped**（430 → 462，+32）；`configs/b{4,5,6,7}_v3.yaml` 逐个 build 通过 |
| **未做** | 真实数据上的 v3 训练/评估、`s` 的分布统计、bank 是否真的解决注意力落后、残差×检索的真实 AP |



- **报告已完成的运行，不等于 main 上待运行的格子。** 11-30 报告记载服务器完成了数据审计、48 次上游训练、8 次冻结评估，
  并在修正权重上复测了一轮下游；12-03 报告使用**一个上游种子 × 三个下游 MLP 种子**。这些运行都发生在服务器，脚本未入库。
- **主指标与重复层级要一起读。** 三图交互相对双图交互的「每目标 AP」均值差约 **+0.0004**，三个配对种子方向不一致；
  三图交互相对三图独立三个种子都下降（约 −0.0016）。历史 DE 频率基线（0.3239 / 0.3134）仍高于所有神经模型的目标端表示。
- **上游三种子（nov30）**：A 通道 B1 最高 0.9613±0.0005，B 通道 B2 0.9669±0.0011；B5−B4、B6−B5、B7−B4 的 A/B 差都出现方向翻转，
  预算饱和 **16/24**。困难负样本下 B1/B2 各降 0.0799/0.0904，说明旧高分主要来自候选集难度。
- **B4–B7 的主分支实现与服务器实现仍不相同**：main 的 `_fuse` 对两个通道返回同一融合向量，服务器保留了来源特异表示。
  模型编号相同不足以证明实现或 checkpoint 可互换，涉及 B4–B7 的移植需单独评审。
- **本机验证边界**：CPU + 合成数据，无 CUDA、无 `real_v1_1`、无 PIE parquet；CUDA 相关用例记为 skip。

## 2026-12-05 上游来源特异语义 + M6 频率残差模式（**仅代码；本轮未运行 pytest / 训练 / 评估**）

工单来源：本轮长任务（任务 A/B）。**没有新增模型**，B0–B7 编号与研究范围不变；新增了**模型实现版本**与**下游模式**两个显式开关。

| 项 | 内容 |
| --- | --- |
| 上游语义开关 | `model.implementation: legacy`（缺省=历史语义）/ `source_specific_v2`；CLI `python -m cofi_gene.train --model-implementation ...`、`scripts/run_experiments.py --model-implementation ...`（`v2` 的 run 名带 `_v2` 后缀） |
| `v2` 的 B4/B7 | 门控 `M = g⊙H_A+(1-g)⊙H_B` 之上保留来源残差：`Z_A=H_A+M`、`Z_B=H_B+M` |
| `v2` 的 B5/B6 | 复用 `CrossGraphAttention` 并**显式开启** `attention_residual`，得到 `Z_A`、`Z_B` |
| 来源读出 | 新 `SourceReadout`：`E_A=W_A Z_A+b/2`、`E_B=W_B Z_B+b/2`、导出 `E_export=E_A+E_B`（等价于 concat 线性投影，但两个权重块都有训练梯度；A/B 通道 BCE 各自监督本通道） |
| B6/B7 顺序 | `v2` 是「编码→融合→来源读出打分→调权→重编码→再融合→最终监督/导出」；`alpha==0` 在额外编码/dropout 之前短路回基础模型路径 |
| 错位对照 | 融合后对**被置换通道的来源输出**做一次逆置换，再按原始边索引打分与构造导出向量；边/标签/监督集合不动 |
| checkpoint | 缺 `model.implementation` 的旧 checkpoint 走 `legacy`；`state_dict` 只做**严格**装载，结构不符直接报错（不使用 `strict=False`） |
| 下游导出 | `scripts/run_downstream_de.py` 的 checkpoint 导出改用 `cofi_gene.evaluate.prepare_checkpoint_inputs`（与 Stage 3 共用协议恢复：遮蔽协议、删边模式/比例、删边通道、按训练种子复原的错位），不再自己用未处理的 `encode_edges` |
| 反馈案例 | `feedback_edge_table` 改为复用 `UpstreamModel.feedback_edge_state`（第一轮来源表示 + 原始分数 + 更新权重），不再保留独立近似公式 |
| 续跑/聚合/表格 | 上游 `--resume` 核对 `model.implementation`；M6 `--resume` 用 `resume_identity`（数据/哈希、checkpoint sha256、target/response 来源、下游模式、标签规则、预算）；`aggregate()` 把实现版本纳入条件键；交付表按 `(模型, 下游模式, 实现版本)` 分组并标记 `blocking` |
| M6 新模式 | `--downstream-mode frequency_residual`（默认 `plain_mlp`）：`final_logit = prior_logit + residual_mlp(features)`，训练行折外先验、验证/测试用全训练目标先验，残差最后一层零初始化、epoch 0 参与选模；记录先验来源/平滑/折数/折种子/裁剪区间/最佳 epoch/相对频率基线差 |
| 本轮验证边界 | **未运行 pytest、未训练、未跑 M6、未重建数据**；仅做静态阅读、`python -m compileall`、`git diff` 审阅。旧结果与旧 checkpoint 的语义保持不变，新版本必须重新训练才能产生可比较的数字 |

12-04 的两份服务器报告（`M52_MAIN_FULL_RESULTS_2026-12-04.md`、`M6_DE_SUPERVISED_GRAPH_GATE_2026-12-04.md`）
在本次 rebase 时由远端引入。它们测量的 B4–B7 仍是 **`legacy`** 语义（报告自己已核实：同一批基因对上 A/B 输出是同一张量、
B6/B7 在首次融合之前调权），因此与本轮新增的 `source_specific_v2` **不可互换**；两版数字不能相减后解释成单一机制的贡献，
报告里也必须分别标注实现版本。



## 2026-12-05（续）M6 `neighbor_frequency`（验证集专用，无可训练参数）

用已有 B0 特征检索**训练**目标里的相似扰动，再用这些目标已观测到的响应谱修正 DE 频率基线。本轮只交付代码 + 四个定向用例：未训练、未下载数据、未跑上游、未改 B4–B7。

| 项 | 内容 |
| --- | --- |
| 接口 | `downstream.build_neighbor_reference(train_rows, dataset.X, smoothing=2.0)`；`downstream.score_neighbor_rows(reference, val_rows, query_target_index=None, k=16, tau=4.0, batch_size=8192)` → `(p, n, support)`，三者长度与 `val_rows` 逐行对齐 |
| 参考谱 | 每个细胞系一张 `[训练目标 × 基因]` 表：`positive_count / observed_count`，未测为 `NaN`（`np.divide(..., where=observed>0)`），重复记录取均值；基线仍由 `FrequencyBaseline.fit(train_rows, 全真 mask, smoothing=2.0)` 给出，没有第二套平滑 |
| 检索 | `dataset.X` 行 L2 归一化（零向量保持零，NaN/Inf 直接报错）；余弦 `max(cos,0)**2` 权重、不归一化；每个 (查询目标, 细胞系) 只检索一次 top-16，后续按响应基因取用；并列按参考目标 ID 升序打破 |
| 打分 | `n = p + (hit − support·p)/(tau+support)`；`support=0` 精确等于 `P`；评价行按批（默认 8192）打分并写回原行位置，重复行保留；训练/验证目标重叠直接报错 |
| 入口 | `--downstream-mode neighbor_frequency`：不需要 `--checkpoint`，不进入 `resolve_end_pair`/`train_mlp`/矩阵，不评分 test；只要求 train 与 val 非空；`--max-rows` 被拒绝（只读一个 row group、按目标排序会偏），改用 pyarrow 批读并在任何统计前丢弃非 train/val 目标 |
| 指标 | P/N/S 每目标 macro AP、N−P、N−S、逐目标 N−P 中位数与改善目标数、`support=0` 行比例；记录 `downstream_mode`/`embedding_source=b0`/`split=val`/`k`/`tau`/计分目标数；`metric=macro_target_ap_val` 且 `test=None`，test-split `--resume` 与交付表都不会把它当作正式结果 |
| 用例 | A 手算（support=2、hit=1.5、`N=(4·0.25+1.5)/6`；只有一个邻居测过；无人测过）；B 翻转验证标签不改变 P/N/S/support，另一细胞系的训练观测不进本细胞系谱；C 行序 + 重复行在 `batch_size=1` 与大批下逐元素一致，零查询向量与空参考细胞系都是 `N=P`；D CLI 分支（把 `train_mlp`/checkpoint 装载 monkeypatch 成抛错仍返回 P/N/S） |
| 本机结果 | `python -m pytest -q tests/test_downstream.py -k neighbor` → **4 passed**；CLI 在 `ci_synthetic`（60 基因、16 训练 + 3 验证目标、扫描 288 行 / 保留 228 行）上：P=0.3788、N=0.4187、S=0.3798，`support=0` 占 41.7%，耗时 0.17 s、约 85 MB |
| 结论边界 | **代码与合成用例已验收，真实 AP 未评估**：本机没有 `real_v1_1` / PIE parquet，上面的 P/N/S 只是 36 行合成面板的数值，不能当真实结论 |

## M5.2 本地工程修复（2026-12-04，工单 A–H；无训练、无新模型）

工单来源 [`docs/CoFi-Gene-local-agent-guide.md`](CoFi-Gene-local-agent-guide.md)。每项都先写一个在修复前失败的回归测试，
再改实现；决策记录见 `docs/DECISIONS.md` D-036～D-042。

| 工单 | 修复前（可复现的症状） | 修复后 | 回归用例 |
| --- | --- | --- | --- |
| A 批量入口的数据身份 | `run_experiments.py` / `run_robustness.py` 的覆盖项漏了 `data.processed_dir`：数据用 `--dataset`，审计与 `dataset_sha256` 却指向 `data/processed/synthetic_v1`；默认目录缺失时正确输入被 A06 判 FAIL | 每个入口只解析一次目录，加载/resolved config/A06 哈希/记录都用同一值；`metrics.json.dataset` 另记 `dataset_json_sha256`；纯内存调用方 `processed_dir=None` | `test_stage_entry_audits_and_hashes_the_dataset_it_was_given`、`test_stage_entry_ignores_a_default_dataset_holding_other_data`、`test_sweep_points_every_cell_at_the_dataset_it_was_given`、`test_sweep_ignores_a_default_dataset_holding_other_data`、两个 `..._dry_run_accepts_a_missing_dataset...` |
| B 基因标识归一化 | `strip_version_suffix` 对任意 `.<数字>` 结尾截断：`TEST.1`、`TEST.2` 都变成 `TEST`，特征行与节点不再一一对应 | 只在**整个标识**是 Ensembl stable ID 时去版本；规则版本 `GENE_ID_RULE_VERSION=2` 写入 `dataset.json.meta.gene_id_rule`；已生成数据集不重写 | `test_only_ensembl_stable_id_versions_are_stripped`、`test_plain_symbols_with_a_dot_number_stay_distinct`、`test_feature_rows_differing_only_by_a_dot_suffix_are_kept_in_order`、`test_feature_rows_that_still_collapse_are_rejected`、`test_processed_build_records_the_gene_id_rule_version` |
| C 无参数 B0 与邻接设备 | 128→128 B0（identity + 无参 `dot` head）仍构造 Adam → `ValueError: optimizer got an empty parameter list`，真实数据 B0 跑不起来；`normalized_adjacency` 的辅助张量缺 device | 无可训练参数时直接评分并记 `trainable_parameters=0 / optimizer_steps=0 / best_epoch=0`（不算预算触顶）；辅助张量以边索引 device 为准 | `test_parameter_free_b0_is_scored_without_constructing_an_optimizer`、`test_parameter_free_b0_checkpoint_reloads_and_scores`、`test_normalized_adjacency_*`（含 CUDA 对比，本机 skip） |
| D 阶段汇总与鲁棒性图 | 按模型/通道求均值：Stage 4 的 0% 与 50% 被并成 `n=4, mean=0.5`；图上同一模型同一比例被最后一个种子覆盖，请求 AUROC 时读到 AP 列 | 观测键 `(model, channel, ratio, seed)`，多比例分列（`A@drop50`）；折线按比例对种子取均值、按指标读对应列，未知指标写 SVG 前报错，重复键给诊断 | `test_stage_summary_keeps_ratios_apart_and_averages_only_seeds`、`test_single_ratio_stage_keeps_one_column_per_channel`、`test_duplicate_observation_keys_are_reported_not_averaged`、`test_robustness_series_averages_seeds_within_each_ratio`、`test_robustness_series_reads_auroc_when_auroc_is_requested`、`test_robustness_series_rejects_an_unknown_metric` |
| E 续跑与中断恢复 | 只看 `metrics.json`（Stage 3 只写 `eval.json`）；`{"status":"complete"}` 单字段即算完成；训练先写完成标记再写产物，中途崩溃留假完成 | 训练格/冻结格分别核验模型、种子、比例、数据身份、产物与 `audit_mode`；产物写完后再原子替换完成记录；旧记录标 `legacy` 不复用，摘要列出原因 | `test_completion_needs_a_verifiable_record_not_only_a_status_field`、`test_completion_rejects_another_dataset_split_or_model`、`test_completion_checks_the_audit_gate`、`test_frozen_cell_needs_a_valid_eval_json_with_the_right_split`、`test_resume_retries_a_cell_that_crashed_after_the_marker`、`test_resume_skips_a_verified_cell_and_reports_a_legacy_one`、`test_a_crash_before_the_artifacts_leaves_no_complete_record`、`test_a_finished_run_writes_the_record_last_and_atomically` |
| F 冻结评估与反馈案例 | `evaluate.py` / `export_feedback_case.py` 从空 data 块重建扰动（删边比例、遮蔽协议全丢），且 `eval()` 在错误图上评分；未加权图导出 `before=0, after=1` 的伪变化 | 从 checkpoint 的 data 配置出发叠加显式覆盖（显式 `0.0` 生效、遗留 `mask_other_view` 被清），按 `(num_nodes, seed)` 复原错位置换并输出指纹，记录协议/删边通道/覆盖项/`reproduces_checkpoint`/逐数组身份；反馈 `before` 用模型缺省语义并共用前向邻接 | `tests/test_m5_1_evaluate.py`（8 个）、`test_feedback_report_uses_unit_default_weights_for_an_unweighted_graph`、`test_feedback_report_scores_on_the_same_adjacency_as_the_forward_pass` |
| G 审计与聚合边界 | C06 只比 `weights.size`：NaN/Inf 或 `(E,1)` 通过；A07 往返不查权重与目标划分；异比例/异负采样/异错位能汇进同一均值且 `blocking=False` | 权重查一维/长度/有限性（空数组合法）；A07 加四类权重与 `target_splits`；`aggregate()` 按条件分组，跨条件不出合并均值并给 `conditions`/`unknown_fields` | `test_c06_rejects_bad_edge_weights`、`test_c06_accepts_a_legitimately_empty_weight_array`、`test_roundtrip_check_notices_changed_weights`、`test_roundtrip_check_notices_changed_target_splits`、`test_mixed_edge_drop_fractions_withhold_the_pooled_mean`、`test_a_legitimate_multi_ratio_stage_reports_each_point`、`test_misalignment_and_negative_strategy_are_part_of_the_condition`、`test_legacy_records_report_their_unknown_fields` |
| H 主分支与服务器证据对齐 | 首页把已完成（服务器）的运行与 main 待运行格子混读；5 份新报告没有入口 | 顶部任务索引（任务/日期/报告/提交/main 入口/产物归属/本地验证）+「服务器已有报告，源码待取得」标记；文档用例校验链接与路径真实存在 | `tests/test_status_index.py`（6 个） |

**本轮验证（本机 CPU，无 CUDA / 无 `real_v1_1` / 无 PIE parquet）**

```
python -m compileall -q src scripts                                  # OK
python -m pytest -q                                                  # 426 passed, 1 skipped
python scripts/make_synthetic_dataset.py --raw ... --processed ...    # 写出合成数据集
python scripts/audit_dataset.py --dataset ... --out ...               # status=PASS, 44 checks, 0 warning
python scripts/run_experiments.py --stage 5 ... --dry-run             # 只打印计划，不建目录
```

端到端（合成数据，1 epoch，仅验证管线）：stage1(B7) → stage3 冻结评估（`eval.json` 记录协议 +
身份 + `reproduces_checkpoint`）→ stage4(B1, 0%/50% 分列 `A@drop00`/`A@drop50`) →
`make_figures --kind robustness --metric roc_auc`（按种子平均并打印每点 n）→
`export_feedback_case`（`before/after` 为真实权重，协议 `restored_from_checkpoint: True`）→
带 `--resume` 复跑（`skip complete`）。

**兼容性与仍需服务器材料的部分**

- 旧 `metrics.json` / `eval.json` 仍可读：缺数据身份的记录标 `legacy`，不会被当作可复用证据；旧 `table[metric][channel]` 鲁棒性表仍可画图。
- B0–B5 的 resolved config、run 名与 `state_dict` 不变；`metrics.json` 新增 `trainable_parameters`、`optimizer_steps`、`dataset.dataset_json_sha256`。
- 未验证：CUDA 数值一致性（本机无 GPU，用例 skip）、真实数据重跑、服务器 11-30/12-02/12-03 的数字（脚本未入库）。
- 影响旧结果解释的改动：数据身份与续跑契约（A/E）意味着**旧 `runs/` 里的记录不能直接 resume 复用**；
  聚合规则（D/G）意味着历史上把不同比例/协议并成一张均值的表不能再照抄。

## M6 下游入口（2026-12-04，补齐 D-035：main 上的自研实现）

细节见 [`docs/M6_DOWNSTREAM_ENTRYPOINT_2026-12-04.md`](M6_DOWNSTREAM_ENTRYPOINT_2026-12-04.md)。一句话：
`scripts/run_downstream_de.py` + `src/cofi_gene/downstream.py` 实现了 `AGENTS.md` §4.4 的下游协议，
并把报告暴露的三个问题做进了程序，而不是留给读者自己补：

| 问题（来自报告） | 程序里的对应物 |
| --- | --- |
| 历史 DE 频率基线（0.3239）高于所有神经表示（B6/B0 0.3171） | `FrequencyBaseline`：训练目标的 `(细胞系 × 响应基因)` 频率，两条伪计数收缩，**只用训练目标拟合**，每次运行都进 `baselines.frequency` |
| 目标端与响应端角色不对称（+0.0225 vs −0.0260） | `--target-source / --response-source {checkpoint,b0,zero}`：两端独立选表示，宽度不一致直接报错而不是补齐 |
| "是否真的用了目标表示" | `--target-source zero`（训练+评估置零）与 `--controls permuted-target`（无不动点目标置换，默认 3 次均值） |
| macro / micro 排序分歧（B0 与 B4 各自主导） | 每目标 macro AP（主）+ 目标×细胞系 AP（无阳性组记 0）+ 整体 AP + 阳性率，`metric: "macro_target_ap"` 显式命名 |

协议与泄漏防线：按 `dataset.json` 的 `target_splits` 分组（不重新划分）、训练前断言三组互斥、上游冻结只做一次前向、
按验证集每目标 AP 选 epoch、测试集只评一次、`ref_mean`/越界基因行被丢弃并计数。

**本轮验证（本机 CPU，合成 DE 表，1–2 epoch）**

```
python -m pytest -q tests/test_downstream.py     # 18 passed
python scripts/run_downstream_de.py --dry-run    # 只打印计划，不建目录
端到端：m6_b0_target_b0_response_seed5/metrics.json 同时含 test 三层指标、frequency 基线、
        permuted-target 对照、coverage/target_split/mlp 预算与 provenance
```

**没有做的事（必须注明）**：本机没有 PIE parquet 与 `real_v1_1`，因此**没有任何真实下游数字**；
与服务器 `codex/m6-downstream` 的实现不同源，历史 M6 表格仍需按该代码重跑后才能对齐。

## Week 6 / Week 8 补齐（2026-12-04）：矩阵驱动与交付表格

AGENTS.md §7 的 Week 6 要求"B0–B7 首轮 DE AUPRC"、Week 8 要求"结果分析 + 报告与图表"。
单跑入口只解决了"一次一个分配"，这两项还缺**矩阵驱动**和**表格生成**，本轮补齐：

| 缺口 | 实现 | 判据 / 产物 |
| --- | --- | --- |
| Week 6：8 个上游表示 × 3 个 MLP 种子要跑 24 次，且 DE 表会被重复加载 24 遍 | `scripts/run_downstream_de.py --models b0..b7 --seeds 42 43 44 --frozen-from runs/m5_1/stage1`：DE 表与目标划分**只加载一次**，每格只编码自己的冻结表示并训练 MLP；单格失败不中断矩阵 | `downstream_summary.json/md`：每模型 `n/mean/std/per_seed` + `baselines.frequency` + `baselines.permuted_target` + `failures`；有失败返回码 1 |
| Week 8：四张交付表靠手抄 | `scripts/make_report_tables.py`：从 run 产物生成表 1 基线 / 表 2 上游三种子 + 配对差 / 表 3 鲁棒性分比例 / 表 4 下游三层指标 + 两个对照，并同时写出图 1b 的输入 | `runs/report/tables/{tables.md,tables.json,downstream_table.json}`；`missing` 非空时返回码 2，缺哪张表就报哪张，不允许静默省略 |
| 图 1b 缺输入 | 上述 `downstream_table.json` 就是 `make_figures --kind downstream` 的输入格式 | `figures/week7/fig1b_downstream_de.svg` |

这两个入口与 runbook 的第 5、6 步对应；本地已用合成数据把「矩阵 → 四张表 → 图 1b」整条链跑通。

## 八周任务的代码对照（2026-12-04 复核，`AGENTS.md` §7 / §9 / §10）

| 周次 | 计划交付 | 代码入口 | 本地证据 | 服务器待跑 |
| --- | --- | --- | --- | --- |
| W1 环境与数据契约 | 数据可读、划分规则与交集确定 | `scripts/check_environment.py`、`src/cofi_gene/{string_io,gene_ids,pipeline}.py`、`configs/data.yaml`、`docs/DATA_CONTRACT.md` | `test_gene_ids/test_pipeline_synthetic/test_leakage`；合成构建 + 审计 PASS | 真实 STRING/PIE 构建与审计 |
| W2 双图 + B0–B3 | 单图/双图基线稳定训练 | `src/cofi_gene/{graph_build,splits,negative_sampling,features}.py`、`models/`、`configs/b0–b3.yaml` | `test_models/test_train/test_week3_models`；`pytest` 41→426 | Stage 1 的 B0–B3 格 |
| W3 B4/B5 | Gate 与跨图 Attention 公平对照 | `models/{fusion,attention}.py`、`configs/b4/b5.yaml` | `test_week3_models`（参数对齐、注意力形状、残差开关） | Stage 1/5 的 B4/B5 格 |
| W4 B6/B7 | 单轮反馈闭环、B0–B7 全部跑通 | `models/feedback.py`、`configs/b6/b7.yaml` | `test_week4_feedback/test_week4_leakage`（`α=0` 等价、隐藏边不进反馈） | Stage 1/5 的 B6/B7 格 |
| W5 上游消融 / 鲁棒性 / 错位 | LP 表格 + 鲁棒性曲线 | `scripts/{run_robustness,run_experiments}.py`、`perturbation.py` | `test_week5_*`、Stage 4 分比例汇总、`make_figures --kind robustness`（AP 与 AUROC） | Stage 2/4 正式矩阵 |
| W6 下游 DE | B0–B7 首轮 DE AUPRC | `src/cofi_gene/downstream.py`、`scripts/run_downstream_de.py`（**矩阵模式**）、`docs/M6_DOWNSTREAM_ENTRYPOINT_2026-12-04.md` | `test_downstream`（22 个）；8×3 矩阵的 2×2 合成版端到端 | 真实 PIE 上的 8×3 矩阵 + 置零对照 |
| W7 三种子 + 三类图 | mean±std、图 1a/2/3 | `scripts/{aggregate_seeds,make_figures,export_feedback_case}.py` | `test_week7_*`；聚合 → 图 1a/2（AP+AUROC）/3 全链跑通 | Stage 5 三种子 + 出图 |
| W8 结果与交付 | 报告四张表 + 图 1b + 报告材料 | `scripts/make_report_tables.py` | `test_week8_report_tables`（6 个）；四张表 + `downstream_table.json` → 图 1b 跑通 | 用真实 run 目录生成正式表 |

`AGENTS.md` §9 的完成标准逐项对照：

- [x] 两张证据图 + 节点/边数/版本/覆盖率 → 构建报告 + `audit.json`（`visible_in_other_encode`）
- [x] B0–B7 全部可运行、可复现（CI 每个 push 跑 B3–B7 + Stage 1/3/4/5 + 下游）
- [x] Attention / Gate / Feedback 的成对消融（Stage 1 vs 5 + 配对差表）
- [x] 隐藏边与测试标签的隔离（审计 C02–C09、`CoFiDataset.validate()`、下游按目标分组断言）
- [x] 上游 LP / 鲁棒性 + 下游 DE 的指标口径（三层指标 + 频率基线 + 两个对照）
- [x] 三种子 + 图表脚本（图 1a/2/3/1b 均由脚本生成）
- [ ] **真实数据上的正式数字**：属于服务器执行项（runbook 第 1–6 步），代码侧已就绪
- [ ] **课程报告 / PPT**：非代码交付物；内容直接取 `runs/report/tables/tables.md` + 四张图

## 历史详细报告（按时间，保留原口径）

[`docs/M6_THREE_SEED_ANALYSIS_2026-11-26.md`](M6_THREE_SEED_ANALYSIS_2026-11-26.md)（M6 三种子 + 逐目标）｜[`docs/M6_DOWNSTREAM_RESULTS_2026-11-26.md`](M6_DOWNSTREAM_RESULTS_2026-11-26.md)（M6 首轮）｜[`docs/M5_ROBUSTNESS_RESULTS_2026-11-25.md`](M5_ROBUSTNESS_RESULTS_2026-11-25.md)（M5）｜[`docs/FIRST_ROUND_RESULTS.md`](FIRST_ROUND_RESULTS.md)（B0–B5 首轮）｜[`docs/WEEK5_IMPLEMENTATION_REPORT.md`](WEEK5_IMPLEMENTATION_REPORT.md)（M5 代码侧）｜[`docs/WEEK4_IMPLEMENTATION_REPORT.md`](WEEK4_IMPLEMENTATION_REPORT.md)、[`docs/WEEK3_IMPLEMENTATION_REPORT.md`](WEEK3_IMPLEMENTATION_REPORT.md)


## Week 7 交付（2026-11-28，代码侧：固定超参 + 三种子聚合 + 三类图）

| 项 | 值 |
| --- | --- |
| 决策 | **D-033** 预算锁定（lr 0.01 / 200 epoch / patience 50 / eval_every 10 / grad_clip 5，全模型共用）；**D-034** Stage 5 = `real_v1_1` + Protocol A、seed 42/43/44；**D-035** 图 1（下游 DE）待 M6 入库后从原始 `metrics.json` 生成，禁止手抄数值 |
| 新增代码 | `aggregate.py`（mean±样本 std、同 seed 配对差、预算饱和、`integrity` 阻断标记）、`figures.py`（零依赖 SVG：柱状/折线/反馈案例图）、`feedback_report.py`（B6/B7 每条边 before/after/Δ）、`models.encoding_weights()`、`evaluate.build_model_from_checkpoint()` |
| 新增脚本 | `scripts/aggregate_seeds.py`、`scripts/make_figures.py`（`--kind upstream/downstream/robustness/feedback`）、`scripts/export_feedback_case.py` |
| 测试 | `pytest -q` → **338 passed**（300 → +38）；CI 新增 Week 7 冒烟（聚合 + 三图 + 反馈案例 + integrity 断言） |
| 本地冒烟（**合成数据、仅验证管线**） | 6 格 × 2 epoch：`b0 A 0.8967±0.0227`、`b1 A 0.8513±0.0076`；预算饱和 6/6（2 epoch 上限，符合预期）；三张 SVG 生成成功 |
| 待服务器 | Stage 5（24 格）→ `aggregate_seeds.py` → 图 1a/2/3；回传清单见 `docs/WEEK7_SERVER_TRAINING_GUIDE.md` §7 |
| 文档 | [`docs/WEEK7_IMPLEMENTATION_REPORT.md`](WEEK7_IMPLEMENTATION_REPORT.md)、[`docs/WEEK7_SERVER_TRAINING_GUIDE.md`](WEEK7_SERVER_TRAINING_GUIDE.md) |

## M5.1 评估审计与协议增强（2026-11-28，已合并入 `main`，commit `c58b69c`）

| 项 | 值 |
| --- | --- |
| 范围 | Evaluation Audit & Protocol Enhancement；**未新增模型**，B0–B7 数学定义未改（`test_models` / `test_week3_models` 全绿） |
| 修复（P0） | ① 负样本 train/val/test 互斥；② `validate()` 补 6 类检查（`encode⊆train`、self-loop、权重长度等）；③ 缺边区分 `adjacency` / `supervision_aware`；④ 遮蔽统一到 `protocols.py`；⑤ 训练前审计 + `audit.json` + `status=complete` |
| 新增（P1） | `degree_matched` / `two_hop` 负样本、5 个非神经网络基线、两套可见性协议、Stage 0–5 实验矩阵（57 格）、冻结 checkpoint 评估 |
| 新增文件 | `src/cofi_gene/{protocols,audit,baselines,evaluate}.py`、`scripts/{audit_dataset,run_baselines,run_experiments}.py`、`tests/test_m5_1_*.py`（8 个文件）、3 份 M5.1 文档 |
| 测试 | `pytest -q` → **300 passed**（218 → +82，无 skip）；CI 增加审计/基线/Stage 4/Stage 3 冒烟 |
| 数据版本 | 历史 `real_v1` **不覆盖**；训练须用新构建 `real_v1_1`（同划分、负样本互斥）；`real_v1_1_deg` 用于困难负样本评估 |
| 历史结果口径 | M5/M6 结果 = **原始评估协议下的初步结果**，需用修复后协议复核；旧 checkpoint 只作诊断 |
| 未解决 | 服务器 `codex/m5-source-specific`、`codex/m6-downstream` 未入库；真实数据审计与重训待服务器执行（B-11） |
| 交付文档 | [`docs/M5_1_EVALUATION_AUDIT.md`](M5_1_EVALUATION_AUDIT.md)、[`docs/M5_1_SERVER_TRAINING_GUIDE.md`](M5_1_SERVER_TRAINING_GUIDE.md)、[`docs/M5_1_DEVELOPMENT_HANDOVER.md`](M5_1_DEVELOPMENT_HANDOVER.md) |

## M5 / M6 真实数据结果（队友提交于 2026-11-25 / 2026-11-26，2026-11-28 合并）

| 项 | 值 |
| --- | --- |
| 合并方式 | `git fetch` + `git pull --ff-only origin main`：`06c175a..4cabf59`，3 个提交、**仅新增 3 个 markdown，无代码改动**；本地无独有提交，工作区干净 |
| 实现来源 | M5 运行来自服务器分支 `codex/m5-source-specific`（整合提交 `5ec6cbf`，服务器回归 248 passed）；M6 来自 `codex/m6-downstream`（`8ff31f8`，253 passed / 1 skipped）。**两个提交在本仓库 `git cat-file` 均为 not-in-this-repo** |
| 关键口径差异 | M5/M6 使用**来源特异 + 残差**的 B4–B7 实现，与本仓库 main 上「`encode()` 对两通道返回同一融合向量」的定义不同；两边的 B4–B7 指标不可直接互换引用 |
| M5 规模 | real_v1：18,002 基因 / 128 维；A 测试正负例各 14,408、B 各 87,126（阳性率 50%）；主曲线 B0–B7 × {0,10,30,50}% = 32 单元 + 错位 5 单元（B3–B7，ratio=0）+ 双视图遮蔽 3 单元（B1/B4/B5，ratio=0.3），共 40 单元、seed 42、两个 4090 并行 |
| M5 结论 | 四档删边比例下 A 通道最高仍是 B1（0.9617 → 50% 0.9578）、B 通道最高仍是 B2（0.9670 → 0.9636），**双图方法未超各自单图**；B6 在 50% 删边两通道各降约 0.009（幅度大于 B5），**本轮不支持「Attention 反馈提升缺边鲁棒性」**；错位后 B5 两通道 −0.0045 / −0.0022，B7 −0.0102 / −0.0015，方向不一致，机制待独立证据 |
| M5 预算风险 | 36/40 单元跑满 200 epoch，26 个最优验证权重落在 epoch 200 → 预算上限问题依旧存在 |
| M6 数据 | PIE 四细胞系（HepG2/Jurkat/K562/RPE1），`p_adj<0.05` 无 log2FC 门槛；train/val/test = 1283/274/276 目标、24,358,488 / 5,167,932 / 5,252,016 行；按目标分组防泄漏，自然阳性率（test macro 参考 0.093746、micro 0.096429） |
| M6 训练 | 冻结上游表示 + 统一 MLP（261→128→64→1、41,857 参数），Adam lr=1e-3、batch 65,536、≤12 epoch、patience=3，权重按验证集 macro target AP 选择 |
| M6 首轮（seed 42） | **macro target AP 最高是 B0 = 0.2946**；micro AP 最高 B7 = 0.3580（B0 = 0.2925，+0.0655）；micro AUROC 最高 B6 = 0.8017 |
| M6 三种子（下游 seed 42/43/44） | macro target AP：B0 0.294553±0.001138 仍最高，B7 0.289564±0.001619；成对差值 B1−B0 −0.025852、B5−B4 −0.004266、B6−B5 +0.002130、B7−B4 +0.000824；micro AP：B7−B0 +0.059236 |
| M6 逐目标 | 276 个测试目标中 B7 相对 B0 提高 108 / 下降 163 / 持平 5；低阳性率目标组平均退步明显，RPE1 差距最大（B0 0.3942 vs B7 0.3567） |
| M6 可支持判断 | 现有证据**不支持**图预训练提升「平均未知扰动目标」的预测能力；整体（micro）排序有收益但逐目标未提升，不能改主指标或断言机制 |
| 已知上游缺陷 | 上游 train/test 负样本仍有重叠（A=12、B=354），未以修正数据重训 → 本轮 M6 只能标为「当前表示的下游初评」 |
| 复现缺口 | `scripts/run_downstream_de.py`、`docs/SOURCE_SPECIFIC_IMPLEMENTATION.md`、`runs/m5_source_specific_20261125/`、`runs/m6_20261126/`、`data/processed/real_v1/` 均只在训练机（数据/权重/预测不上 GitHub，符合约定） |

M5/M6 之后的本仓库下一步（不新增模型，仍守 B0–B7）：

1. **要求把 `codex/m5-source-specific`、`codex/m6-downstream` 推回 GitHub（或重放为补丁）**，至少补上 `scripts/run_downstream_de.py` 与 `SOURCE_SPECIFIC_IMPLEMENTATION.md`；否则本仓库无法重跑 M5/M6。
2. **修复上游 train/test 负样本重叠（A=12、B=354）后复验上游与下游**，在此之前 M6 结论一律标注「初评」。
3. 统一按验证集确定训练预算（M5 有 26/40 单元顶到 200 epoch，M6 有单元顶到 12 epoch 上限）。
4. 诊断 M6 的 macro/micro 分歧与低阳性率目标、RPE1 退步；**不按测试排名为单组调参**，保留 macro target AP 为主指标。

## Week 5 交付（2026-11-22，M5 代码侧）

| 项 | 值 |
| --- | --- |
| 范围 | `AGENTS.md` §6 实验二（10/30/50% 缺边）、实验三（Gene ID 错位）；**不新增模型**，不改数据管线/划分语义 |
| 新增文件 | `src/cofi_gene/perturbation.py`、`scripts/run_robustness.py`、`tests/test_week5_{perturbation,cross_view,robustness_script}.py`、`docs/WEEK5_IMPLEMENTATION_REPORT.md` |
| 修改文件 | `models/__init__.py`（`CROSS_VIEW_MODELS` + `set_cross_view_permutation`）、`config.py`（3 个可选 `data.*` 键）、`train.py`（扰动接线 + `perturbation` 记录 + 3 个 CLI 开关）、`.github/workflows/ci.yml`、`README.md`、`docs/{DECISIONS,ROADMAP,STATUS}.md` |
| 删边协议 | 只删 `encode_edges`；`val/test` 正边与固定负样本不动；种子 = `SeedSequence([seed, channel_index, 0xC0F1])`、与比例无关 → 10% ⊂ 30% ⊂ 50%；每个单元重训 |
| 遮蔽协议 | 对通道 X 的 val/test 正边 `p`，从另一通道 Y 的 `encode_edges` **和** `train` 正边删除；默认关闭（D-016 未锁定） |
| 错位对照 | 只允许 b3–b7；derangement 由 `(N, seed)` 生成，融合前对单个视图 `index_select`；non-persistent buffer，`state_dict` 不变 |
| 测试 | `pytest -q` → **218 passed**（+32：12 numpy + 14 torch + 6 脚本） |
| CI | `torch-cpu` 增加 drop=0.3 / misalign / drop=0.0 三次冒烟 + `b1` 两格 sweep + JSON 断言 |
| 兼容性 | 不开启扰动时 config/hash/run 名/`metrics.json` 与 Week 4 完全一致（`edge_drop_fraction=0` 与基线逐位相等） |
| 未做（训练方边界内） | 真实数据曲线实跑、`mask_other_view=true` 口径的正式确认、3 seed、下游 DE |

## 真实数据首轮结果（队友提交于 2026-11-16 / 2026-11-19，2026-11-22 合并）

| 项 | 值 |
| --- | --- |
| 合并方式 | `git merge --ff-only origin/main`：`ae0b46b..d6a86bd`，2 个提交、**仅 2 个新增 markdown，无代码改动** |
| 数据 | STRING v12.0 / 人类 9606：图 A experimental≥400 = 144,071 边，图 B coexpression≥150 = 871,260 边，重合 42,035，Jaccard=0.043188；节点 18,002；`gene_text` 3,072→128 PCA |
| 下游数据审计 | PIE 四细胞系 36,258,678 行，1,833/1,857 扰动目标对齐（98.71%），候选标签 `p_adj<0.05`；**DE 实验仍未跑** |
| 上游协议 | train/val/test = 80/10/10；每 split 1:1 固定负样本（阳性率 50%，随机 AP 基线≈0.5）；`mask_other_view=false`（D-016 口径：另一视图可见） |
| 训练预算 | Adam lr=0.01 / wd=0 / ≤200 epoch / eval_every=10 / patience=50 / grad_clip=5，与 `configs/_base.yaml` 一致；B0 无参数，优化步数为 0 |
| 环境 | RTX 4090 24 GB / 驱动 580.178.04 / Python 3.11.15 / torch 2.5.1+cu121 / PyG 2.8.1（**不是 5090**） |
| 测试 | 训练机回归 187 passed、1 skipped（CUDA 探针专用）；合并当时本仓库 `186 passed`（Week 5 起为 `218 passed`） |

测试 AP（`average_precision`，seed 42；B1 只评图 A、B2 只评图 B）：

| 模型 | A 测试 AP | B 测试 AP | 双通道平均 |
| --- | --- | --- | --- |
| B0 特征点积 | 0.8078 | 0.6826 | 0.7452 |
| B1 单图 A | **0.9618** | — | — |
| B2 单图 B | — | **0.9670** | — |
| B3 拼接 | 0.9394 | 0.9355 | 0.9375 |
| B4 Gate | 0.9609 | 0.9587 | 0.9598 |
| B5 Attention | 0.9431 | 0.9408 | 0.9419 |
| B6 Attention+反馈 | 0.9444 | 0.9398 | 0.9421 |
| B7 Gate+反馈 | 0.9592 | 0.9615 | **0.9603** |

可以写进报告、但必须标注“单 seed + 当前口径”的判断：

- **图学习优于固定文本特征**：B1−B0 在 A 上 +0.1540，B2−B0 在 B 上 +0.2844（同时含 GCN 结构与可训练参数，无法拆分贡献）。
- **融合尚未超过对应单图**：A 最高仍是 B1，B 最高仍是 B2；B 通道上双图最好的 B7 比 B2 低约 0.0056。
- **Gate 优于 Attention**：B4 比 B3 高约 +0.022；B5 比 B4 低约 −0.018；带反馈时 B7 > B6。
- **反馈收益很小且方向随通道翻转**：B6−B5 = A +0.0014 / B −0.0010；B7−B4 = A −0.0017 / B +0.0028。
- 代码事实（已在本仓库核对）：B3–B7 的 `encode()` 对两个通道返回**同一份融合向量**，且 `edge_head=dot` 解码无参数，因此同一基因对在 A/B 打分相同；A/B 指标差异只来自各自评估边集合不同。

复现风险（下一步必须先处理）：

1. 结果文档引用的三个修复提交 `d3c5433a435b`（基因符号数字后缀被当版本号）、`7386d5ab7e4f`（GCN 邻接张量 CUDA 设备）、`0df87b474f02`（无参数 B0 直接评估）**在本仓库不存在**（`git cat-file` 均为 not-in-this-repo），只保存在训练机 `codex/real-data-first-round` 分支。
2. `data/processed/real_v1/`、`runs/real_v1/b*_real_v1_seed42/`、`manifest.json` 与 `dataset.npz`（SHA-256 `fee691ce…`）都只在训练机上，本仓库 `data/processed/` 仅有 `ci_synthetic`、`synthetic_v1`。
3. 只有 seed 42；B1/B2/B4/B5/B7 的最佳 epoch 落在 200 上限，训练预算要按验证集统一确定后才能支撑消融结论。

下一步（按 `AGENTS.md` 范围，不新增模型）——**2026-11-22 记录，状态已由开头「M5 / M6 真实数据结果」小节更新**：

1. 把三个服务器修复提交推回仓库或重放为补丁（未完成；M5/M6 的 `codex/*` 分支同样未推回）。
2. ~~下游 DE MLP（M6）仍未实现~~ → **已由训练机实现并跑出结果（`scripts/run_downstream_de.py`，2026-11-26），但实现未进入本仓库**。
3. ~~缺边鲁棒性 10/30/50%（M5）待跑~~ → **已完成 40 单元（2026-11-25，单 seed）**；`mask_other_view=true` 口径作为补充记录；3 seed（M7，上游三 seed）仍待做。

## Week 4 交付（2026-11-15，M4）

| 项 | 值 |
| --- | --- |
| 分支 | `feat/week4-graph-feedback`（基于 `main` = `eddf1d7`）→ 本地 `--ff-only` 合并到 `main`，**未 push** |
| 提交 | `6d2c584`（实现）、`b66c392`（审计/等价性测试）、随后一条 docs/CI 提交 |
| 新增模型 | **B6 = B5 Attention + 单轮边权反馈**、**B7 = B4 Gate + 单轮边权反馈**（反馈模块无参数，参数量分别等于 B5/B4） |
| 新增文件 | `models/feedback.py`、`configs/b6.yaml`、`configs/b7.yaml`、`tests/test_week4_feedback.py`、`tests/test_week4_leakage.py`、`docs/WEEK4_IMPLEMENTATION_REPORT.md` |
| 修改文件 | `models/__init__.py`（注册表 b0–b7、`set_encoding_graphs()`、两段式 forward）、`train.py`（传编码图 + 反馈元数据）、`config.py`（可选键 `feedback_alpha/margin`，不进 DEFAULTS）、`models/fusion.py`（仅 docstring）、`tests/test_{models,config,train,week3_models}.py`、`.github/workflows/ci.yml`、`README.md`、`docs/DECISIONS.md`、`docs/STATUS.md` |
| 反馈公式 | `p = σ(detach(head_c(H¹)))`；`w' = clamp(w·(1+α(2p−1)), (1−m)w, (1+m)w)`，`α=0.1`、`m=0.5`；只重加权既有训练边，不补边 |
| 测试 | `python -m pytest -q` → **186 passed**（4.25 s，CPU；Week 3 为 147，+39） |
| 等价性 | `α=0` 时 B6≡B5、B7≡B4（`eval()` + 同 seed + 同参数，`torch.equal` 逐位相等） |
| 防泄漏 | 反馈邻接 == 该通道 `encode_edges`；交换 val/test 正边后训练 loss 与 state_dict 逐位不变；`mask_other_view=True` 场景亦通过 |
| 冒烟 | 合成数据 60 基因/16 维、seed 42、3 epoch、`--skip-test`：B6 `val_mean_ap=0.635594`、B7 `0.886939`，两次运行逐位一致 |
| 配置 hash | B0–B5 不变（`bd7bb75ec0f2`/`f3160ec62e2d`/`0ea7242eb7f9`/`f2ebde49513f`/`eb0a3fe0c5a8`/`29ee907107e4`）；B6 `a4456156d5fd`、B7 `5df6a41740ac` |
| 尚未做 | 真实 STRING/PIE 数据、RTX 5090、缺边鲁棒性（M5）、下游 DE MLP（M6）、3 seed 汇总（M7）、候选补边（D-022 排除） |

### Week 4 未解决事项（继续保留）

1. **D-016 跨视图遮蔽协议待确认**：默认 `mask_other_view=false`（"另一视图可见"），B6 可间接利用对方视图可见的边。
2. **`optim.negatives_ratio` 既有配置问题**：只被校验、不生效（负样本在构建期固定，W2-1），改键无效果。
3. **真实数据与 GPU 验证未完成**：所有"跑通"均为合成数据 + CPU。 → **已于 2026-11-16/19 由训练机在 RTX 4090 上以真实数据完成（见开头小节）；本仓库侧仍只有合成数据。**
4. **反馈成本与偏乐观打分**：每 step 多一次编码（≈2× 前向）；反馈用共享 head 对训练正边打分，`p` 偏高（受 `m=0.5` 限制）。
5. **D-023 待确认**：当前"每 forward 重算一次反馈"，尚未实现 warmup 后冻结式。


## 分支管理（2026-11-15）

| 项 | 值 |
| --- | --- |
| 结论 | `main` 已**快进合并** Week 2 + Week 3 全部成果，不再是停在 M0 的 `dfa496e` |
| 合并方式 | `git merge --ff-only feat/week2-data-pipeline` → `dfa496e..b875b7e`，4 个提交、57 文件、+6028/−50 |
| 合并后验证 | `.venv/bin/python -m pytest -q` → **147 passed**（4.60 s，CPU，torch 2.15.0+cpu） |
| 远程状态 | `origin/main` = 本合并结果（`06d8f14` 及以后）；CI run **43677502606**：`data-and-splits` ✅、`torch-cpu` ✅ |
| 开发分支 | `feat/week2-data-pipeline` 保留（与 `main` 同提交，名已过期，勿再往上提交）；**Week 4 / M4 从 `main` 切新分支** |
| 未做 | 未 force push、未删除任何分支、未改动历史提交、未提交真实数据/权重（`data/`、`runs/` 仍在 `.gitignore`） |

## 文档交付（2026-11-15）

- 新增根目录 **[`TRAINING_HANDOFF.md`](../TRAINING_HANDOFF.md)**：面向"真实数据 + RTX 5090 训练"同学的交接文档
  （进度差说明、P0–P3 优先任务、可复制命令、实验红线、P0–P3 验收表、第一波最低交付标准、BLOCKED/TODO 清单）。
  `README.md` 顶部已加醒目相对链接。
- 口径：文中所有命令的参数均取自当前提交的真实接口（`scripts/*.py` 的 argparse、`python -m cofi_gene.train --help`、
  `configs/*.yaml`），并在本机用**合成数据**做了等价验证（`147 passed`、`build_dataset --dry-run`、
  `train --dry-run`、`CoFiDataset.validate()`、`metrics.json` 读取）。
  **真实 STRING/PIE 路径与 GPU 命令未在真实数据/GPU 上执行**，仍是待验证项。

## Week 3 交付（2026-11-07）

| 项 | 值 |
| --- | --- |
| 分支 | `feat/week2-data-pipeline`（Week 3 当时未合入 `main`；**已于 2026-11-15 快进合入 `main`**，见开头“分支管理”节） |
| 新增模型 | **B4 Feature-wise Gated Fusion**（单 `Linear`+Sigmoid，单融合向量）、**B5 对称双向 Cross-Graph Attention**（4 头 × 32 维） |
| 新增文件 | `models/attention.py`、`configs/b4.yaml`、`configs/b5.yaml`、`tests/test_week3_models.py`、`docs/WEEK3_IMPLEMENTATION_REPORT.md` |
| 修改文件 | `models/__init__.py`、`models/fusion.py`（+`GatedFusion`）、`train.py`（`--skip-test`）、`config.py`（`attention_heads`/`attention_dropout`/`attention_residual`）、`tests/test_{models,config,train}.py`、`.github/workflows/ci.yml` |
| 测试 | `python -m pytest -q` → **147 passed**（Week 2 为 99，本次 +48） |
| 冒烟训练 | B3/B4/B5 在 `data/processed/synthetic_v1`（60 基因/16 维）上跑通，**用 `--skip-test` 不读 test split**；产物在 `runs/week3_smoke/` |
| 可复现 | 同 seed 下 B3/B4/B5 的 loss 与 val 指标完全一致（参数化确定性用例） |
| 参数统计（feature_dim=16, hidden=128） | B0 2,176 ｜ B1/B2 18,688 ｜ **B3 = B4 = 70,272（参数对齐）** ｜ B5 169,344 |
| 尚未做 | B6/B7、缺边鲁棒性、错位对照、下游 DE MLP、3 seed、真实数据、GPU |

### Week 3 明确未做

- **未实现任何 Feedback**（B6/B7 仍抛错），遵守"Feedback 不是本周目标"。
- 未改数据管线 / 划分 / 负采样 / 泄漏防线 / `metrics.py` / B0–B3 数学定义。
- 未改 `docs/DECISIONS.md` 既有条目（只在末尾**新增** D-019～D-021 待确认项）。
- 未用真实 STRING/PIE 数据，未在任何 GPU 上训练，未 commit、未 push、未合并。

## Week 2 最终交付（2026-11-01）

| 项 | 值 |
| --- | --- |
| 分支 | `feat/week2-data-pipeline`（Week 2 当时未合入 main；**已于 2026-11-15 合入，main 现为 `b875b7e`**） |
| 功能提交 | `59f0dd9` feat(week2): 数据管线 + 防泄漏防线 + B0–B3 上游训练 |
| 文档提交 | `21d389f` docs(status): 记录 CI run 41283635590 两个 job 均通过 |
| CI | run 41283635590（`data-and-splits` ✅、`torch-cpu` ✅，后者含完整训练命令端到端检查） |
| 测试 | `python -m pytest -q` → **99 passed**（CPU，torch 2.15.0+cpu，pyarrow 26.0.0） |
| 确定位 | 同 seed 两次训练的 loss 与 val/test 指标完全一致 |
| 合成数据规模（示例） | 60 基因 / 16 维特征；A=117 边、B=106 边、重合 52（jaccard 0.30） |
| 队友交接 | 见 `docs/TEAM_HANDOFF.md` |

### 四层状态区分（重要，勿混淆）

| 层次 | 内容 |
| --- | --- |
| ① **代码已实现** | STRING 双通道读取、ID 对齐、图构建、边/目标划分、负采样、泄漏防线、特征压缩、PIE 标签、数据集容器与 manifest、**B0–B7** 训练/评估（B6/B7 为 Week 4 单轮反馈）、**Week 5 协议扰动（删边/遮蔽/基因错位）+ 批量曲线脚本**、两个数据 CLI、配置体系、**218 个测试**、两个 CI job |
| ② **合成数据 + CPU 已验证** | 上述全部在 `cofi_gene.synthetic` 生成的假 STRING/PIE 上跑通；B0–B7 各有 val/test 指标，训练可复现；B6/B7 另有防泄漏审计与 `α=0` 等价性验证；Week 5 扰动另有删边/遮蔽的泄漏守卫与错位置换的等价性用例 |
| ③ **真实数据已验证（训练机）** | 2026-11-16 / 11-19 在训练机用真实 STRING v12.0 + PIE 跑完 B0–B7 上游，数值见 `docs/ALL_MODELS_RESULTS_2026-11-19.md`；但原始数据、manifest、`runs/real_v1/` 与三个修复提交**均未入库**，本仓库仍不能独立复现 |
| ④ **GPU 已验证（4090，非 5090）** | 真实规模训练在 RTX 4090 24 GB 完成（torch 2.5.1+cu121 / PyG 2.8.1）；RTX 5090（sm_120）与 5090 上的 B6/B7 双前向显存行为**仍未验证** |

## 已确认的事实


- 研究设计在根目录 `AGENTS.md`，范围固定为 B0–B7；顶部含 Agent 工程维护入口。
- 团队两人：coding/模型实现一人为主；另一人负责上平台训练并共同确认数据与生物学设置。
- 远程仓库 https://github.com/huqian2024/CoFi-Gene 公开，默认分支 `main`（2026-11-15 起包含 Week 2/Week 3 全部成果）；
  `feat/week2-data-pipeline` 已合并冻结，后续 Week 4 / M4 从 `main` 切新分支开发。
- 本机（开发机）：Python 3.12.2、numpy 2.5.4、pyarrow 26.0.0、**torch 2.15.0+cpu（仅 CPU）**；GPU 为 RTX 4060 Laptop，**不是 5090 训练机**。
- 开发机访问 GitHub / PyPI 需经 `127.0.0.1:7890` 代理（仓库 `.git/config` 已设 http(s).proxy；pip 需 `export HTTPS_PROXY=...`）。
- CI（`.github/workflows/ci.yml`）有两个 job：`data-and-splits`（快，numpy/pyarrow）与 `torch-cpu`（装 CPU 版 torch 并跑训练命令）。

## 当前验收

| 工作项 | 状态 | 验收证据 |
| --- | --- | --- |
| 原始研究范围 B0–B7 | 已定义 | `AGENTS.md` |
| 包结构 / 依赖分组 / CI | 已完成 | `pyproject.toml`（core=numpy+pyyaml；extras: data/train/dev）、两个 CI job |
| 单测总体 | **218 passed**（4.52 s，CPU；Week 4 为 186，Week 5 新增 32） | `.venv/bin/python -m pytest -q` |
| STRING 双通道解析（分列、阈值、去重、自环、未知蛋白、combined-score 不当证据） | 已实现，合成数据验证 | `cofi_gene/string_io.py`、`graph_build.py`、`tests/test_string_io.py` |
| 基因 ID 对齐（符号归一化、多蛋白冲突计数） | 已实现，单测覆盖 | `cofi_gene/gene_ids.py`、`tests/test_gene_ids.py` |
| 边划分 / 分组划分 / 负样本 | 已实现，含确定性 | `cofi_gene/splits.py`、`negative_sampling.py`、`tests/test_splits.py` |
| 防泄漏防线 | 已实现并在构建期强制 | `CoFiDataset.validate()`、`tests/test_leakage.py`（7 个对抗用例） |
| 特征 3072→128 | 已实现（固定符号 SVD/PCA） | `cofi_gene/features.py`、`tests/test_features.py` |
| PIE DE 读取与标签规则 | 已实现（pyarrow） | `cofi_gene/pie_io.py`、`tests/test_pie_io.py` |
| 数据构建 CLI + manifest | 已实现（sha256/git/版本/命令/报告） | `scripts/build_dataset.py`、`tests/test_scripts.py` |
| B0–B3 训练/评估 | 已实现，合成数据端到端跑通 | `cofi_gene/train.py`、`models/`、`tests/test_train.py`（4 模型 × 真实前向反向） |
| 训练确定性 | 已确认（同 seed 两次 loss 与指标完全一致） | `tests/test_train.py::test_training_is_deterministic_for_a_fixed_seed` |
| B4 Gated Fusion | ✅ 已实现，合成数据跑通 | `models/fusion.py::GatedFusion`、`configs/b4.yaml`、`tests/test_week3_models.py` |
| B5 Cross-Graph Attention | ✅ 已实现，合成数据跑通 | `models/attention.py`、`configs/b5.yaml`、`tests/test_week3_models.py` |
| B6 One-Step Feedback（B5 + 反馈） | ✅ 已实现，CPU synthetic 已验证 | `models/feedback.py`、`configs/b6.yaml`、`tests/test_week4_{feedback,leakage}.py` |
| B7 One-Step Feedback（B4 + 反馈） | ✅ 已实现，CPU synthetic 已验证 | 同上（`configs/b7.yaml`） |
| Week 5 缺边鲁棒性 / 双视图遮蔽 / 基因错位对照 | ✅ 代码 + 协议完成，合成数据验证（真实数据曲线待训练方） | `cofi_gene/perturbation.py`、`scripts/run_robustness.py`、`tests/test_week5_*.py` |
| 下游 DE MLP | **未实现**（M6） | — |
| 真实 STRING / PIE 数据 | 训练机已验证（哈希与发布记录一致），原始数据未入库 | `docs/ALL_MODELS_RESULTS_2026-11-19.md`；`DATA_CONTRACT.md` 第 3 节已按该文补录 |
| 服务器 torch/CUDA（4090 已验证 / 5090 未验证） | 4090 上严格 CUDA 探针通过并完成 B0–B7 | 同上（5090 仍需队友跑 `python scripts/check_environment.py --strict`） |

## 正在执行（Week 5 已交付，下一步起点）

0. **M5 完成（代码 + CPU，2026-11-22）**：删边鲁棒性 / 双视图遮蔽 / 基因错位对照已实现，
   `python scripts/run_robustness.py` 可批量产出曲线；**真实数据的曲线与 3 seed 需训练方执行**。
1. **训练方本轮任务（S1–S3）**：①把 3 个服务器修复提交 push 上来（否则首轮真实结果无法从仓库复现）；
   ②在真实数据上跑 M5 曲线与错位对照，并按 `docs/M5_ROBUSTNESS_RESULTS_TEMPLATE.md` 交结果文档；
   ③锁定 D-016（遮蔽口径）与 D-018（预算）。命令与验收见 `TRAINING_HANDOFF.md` §0 / §4.5，
   同步约定见 `docs/TEAM_HANDOFF.md` §〇。

1. **B0–B7 全部已实现**：`configs/b0–b7.yaml` 可用（B4/B5 = Week 3，B6/B7 = Week 4）；下游 MLP 仍未实现。
2. **M1 收尾（数据，需队友）**：确认 STRING 版本/物种/阈值（D-005）、gene_text 来源与压缩方式（D-012/D-017）、DE 标签规则（D-014），然后跑真实数据构建。
3. **M0 收尾（服务器，需队友）**：5090 上 `python scripts/check_environment.py --strict` 通过并留档。
4. **M3 收尾（需两人）**：锁定 D-018（训练预算）以及新增的 D-019/D-020/D-021（门控/注意力/监督形式的工程默认），
   然后在真实数据上跑 B0–B5 单 seed 冒烟 → 才允许跑多 seed 消融。
5. **M4 完成（代码 + CPU，2026-11-15）**：B6/B7 单轮边权反馈已实现并验证（`AGENTS.md` 4.3、**D-022**：只调既有边权重，不补边）。
   （此前此处误引 D-009；D-009 实为"基因符号归一化与冲突策略"。细节见 `docs/WEEK4_IMPLEMENTATION_REPORT.md`。）
6. **真实数据首轮训练（P2）已完成（2026-11-19，训练机）**：B0–B7 均在同一数据集 / seed 42 / 预算下跑完，
   数值与风险见本文开头「真实数据首轮结果」；前置的修复提交仍未回仓，且只有单 seed。
7. **D-016 / D-018 / D-023 待锁定**：跨视图遮蔽口径、训练预算、反馈重算方式，均会影响实验可比性。

## Week 2 明确未做 / 不做的部分

- 未实现 **B4–B7**（注册表主动抛 `NotImplementedError`）；未实现下游 DE MLP。
- 未做缺边鲁棒性（10/30/50%）、Gene ID 错位对照、多种子汇总、三类图。
- 未下载/核验任何真实数据，未在任何 GPU 上训练过。
- 未合并到 `main`，未改动 `main`，未 force push。
- 按交付要求，**今日不进入 Week 3 / M3**。

## 下一阶段启动条件（缺一不可）

1. `docs/DECISIONS.md` 的 **P0 三项**（D-005、D-009、D-014）已锁定。
2. 队友在 5090 上跑通 `scripts/check_environment.py --strict` 并记录版本信息。
3. `configs/data.yaml` 填入真实路径后 `scripts/build_dataset.py` 成功产出 `manifest.json`（含基因数/边数/重合率/覆盖率）。
4. **P1 五项**（D-012/D-017/D-011/D-015/D-018）在开跑 B4/B5 之前锁定，否则消融不可比。

## 最近完成（Week 3 提交，2026-11-07）

- 新增 `models/attention.py`（`CrossGraphAttention`：**4 头 × 32 维**、每基因 2 个候选 token、来源特异 Q/K/V、
  双向对称、残差可配置且默认关闭）。
- `models/fusion.py` 新增 `GatedFusion`（**单层** `Linear(2d→d)` + Sigmoid，`H = g⊙H_A + (1-g)⊙H_B`，单融合向量）。
- `models/__init__.py`：`IMPLEMENTED_MODELS=(b0..b5)`、`PLANNED_MODELS=(b6,b7)`；B4/B5 使用 per-channel edge head；
  新增 `encode()`（唯一 `[N,128]` 下游嵌入）与 `fusion_representations()`（B5 的 `Z_A/Z_B`，仅分析用）。
- `train.py`：打分传 `channel=`；B5 超参接线（`attention_heads`/`attention_dropout`/`attention_residual`）；
  `metrics.json` 的 `model` 段新增 `fusion_kind` / `edge_heads`；新增 `evaluate_test` 参数与 `--skip-test` 开关。
- `config.py`：允许并严格校验可选键 `attention_heads` / `attention_dropout` / `attention_residual`（**不写入 `DEFAULTS`**，
  因此 B0–B3 的 resolved config 与 run 名 hash 完全不变，实测 `configs/b3.yaml` 仍是 `f2ebde49513f`）。
- 新增 `configs/b4.yaml`、`configs/b5.yaml`；CI 的 `torch-cpu` job 增加 B4/B5 训练命令检查。
- 验证命令与输出：
  - `.venv/bin/python -m pytest -q` → **147 passed**（新增 48 个用例）
  - `python -m cofi_gene.train --config configs/b4.yaml --dataset data/processed/synthetic_v1 --out-dir runs/week3_smoke --epochs 40 --run-name week3_smoke_b4 --seed 7 --skip-test` → `metrics.json`（`fusion_kind=gate`, `edge_heads=per_channel`, `test=null`）
  - 同上把 `b4` 换成 `b5` → `fusion_kind=attention`；换成 `b3` 作回归对照
  - 参数统计（feature_dim=16）：B0 2,176 ｜ B1/B2 18,688 ｜ B3 = B4 = 70,272 ｜ B5 169,344
- 详细说明、公式、张量形状、待确认事项见 **`docs/WEEK3_IMPLEMENTATION_REPORT.md`**。

## 最近完成（Week 2 提交）

- 新增数据管线：`string_io`、`gene_ids`、`graph_build`、`features`、`pie_io`、`splits`（扩展）、`negative_sampling`、`dataset`、`pipeline`、`manifest`。
- 新增上游训练：`config`（严格校验 + `base:` 继承）、`metrics`（自实现 AUPRC/AUROC，含 tie 处理）、`models/{gcn,fusion,heads}`、`train`（CLI + 运行记录 + checkpoint）。
- 新增脚本：`scripts/build_dataset.py`、`scripts/make_synthetic_dataset.py`；新增 `configs/`（`_base.yaml`、`b0–b3.yaml`、`data.yaml`、`data.synthetic.yaml`）。
- 新增测试 14 个模块（含 conftest）、99 个用例；CI 拆成 `data-and-splits` 与 `torch-cpu` 两个 job。
- 验证命令与输出：
  - `.venv/bin/python -m pytest -q` → 99 passed
  - `python scripts/make_synthetic_dataset.py --raw data/raw/ci_synthetic --processed data/processed/ci_synthetic` → 60 节点 / 16 维特征
  - `python -m cofi_gene.train --config configs/b3.yaml --dataset data/processed/ci_synthetic --out-dir runs/ci --epochs 4 --run-name ci_b3` → 生成 `metrics.json`
- CI（run 41283635590，commit `59f0dd9`，分支 `feat/week2-data-pipeline`）：`data-and-splits` ✅、`torch-cpu` ✅（后者包含完整训练命令的端到端检查）。

## 明确的限制（不得当成已完成）

1. 本仓库（开发机）内的自动化验证仍基于**合成数据**（`cofi_gene.synthetic`）；真实 STRING/PIE 首轮结果由训练机产出（见开头小节），但原始数据、权重与 run 目录未入库，**不能在本仓库重现**。
2. 训练在开发机 **CPU**（合成数据）与训练机 **RTX 4090**（真实数据）上验证过；RTX 5090 的 torch/CUDA（sm_120）与显存行为**仍未验证**。
3. `configs/_base.yaml` 的 lr/epochs/early-stop 是**占位值**；合成小图上 loss 曾出现尖峰（2.4→128→收敛），说明超参仍需在 M3 固定。
4. 未做：**B6–B7（Feedback）**、缺边鲁棒性（10/30/50%）、Gene ID 错位对照、下游 DE MLP、跨种子汇总、三类图。
   （B4/B5 已在 Week 3 补齐；B0–B5 仍未在真实数据或 GPU 上跑过。）

## 维护规则

- 状态只写实际验证过的事情；"计划""实施中""已完成"严格区分，合成/真实数据必须标注。
- 完成代码任务必须记录：commit、测试命令与结果、数据版本、实验 run ID、下一步。
- 在新对话里先以此文件为准，不从上一次对话推断进度。
