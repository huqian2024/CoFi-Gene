# CoFi-Gene：基于跨图 Attention 与单轮反馈的基因表征学习

## Agent 工程维护入口（先读）

- 本文是研究范围和实验协议的唯一基准；固定 B0–B7，不擅自追加模型。
- 每次动代码前依次读取 `README.md`、`docs/STATUS.md`、`docs/DECISIONS.md`、`docs/DATA_CONTRACT.md`、`docs/ROADMAP.md`。
- **服务器端一次跑完的入口是 `docs/FINAL_TRAINING_RUNBOOK_2026-12-04.md`**（数据审计 → Stage 1–5 → 聚合出图 → 下游 M6）；细节命令见 `docs/M5_1_SERVER_TRAINING_GUIDE.md` 与 `docs/WEEK7_SERVER_TRAINING_GUIDE.md`。
- 把 `docs/STATUS.md` 视为最新进度，不能把计划误认作已实现；完成任务后更新状态、测试证据和下一步。
- 修改模型/数据协议前检查泄漏：验证/测试隐藏边不得参与 GCN 或 Feedback，unseen perturbation 以目标基因为分组单位。
- 不提交真实数据、模型权重、秘钥、服务器凭证；记录代码版本、seed、数据版本及可复现命令。
- 新对话的交接模板见 `docs/HANDOFF.md`。

### 工程命令速查（不改变研究范围）

- 安装：`python -m pip install -e '.[dev,data]'`；上游训练另装 `.[train]`（CPU 机器：`pip install --index-url https://download.pytorch.org/whl/cpu torch`）。
- 测试：`python -m pytest -q`（426 个用例；缺少 torch / pyarrow / CUDA 时相关用例自动 skip）。
- 数据审计（训练前必须 PASS）：`python scripts/audit_dataset.py --dataset data/processed/<name> --out runs/m5_1/audit.json`
- 非神经网络基线：`python scripts/run_baselines.py --dataset data/processed/<name> --out-dir runs/m5_1/baselines`
- M5.1 阶段矩阵：`python scripts/run_experiments.py --stage {0..5} --dataset ... --dry-run|--resume`（指南：`docs/M5_1_SERVER_TRAINING_GUIDE.md`）
- 三种子聚合：`python scripts/aggregate_seeds.py --runs runs/week7/stage5 --out-dir runs/week7/aggregate`
- 三类图：`python scripts/make_figures.py --kind {upstream,downstream,robustness,feedback} --input ... --out ...`；反馈案例：`python scripts/export_feedback_case.py --checkpoint ... --dataset ...`（指南：`docs/WEEK7_SERVER_TRAINING_GUIDE.md`）
- M6 下游（主指标 = 未见扰动目标的每目标 macro AP）：`python scripts/run_downstream_de.py --dataset data/processed/<name> --config configs/data.yaml --checkpoint runs/<...>/model.pt --target-source {checkpoint,b0,zero} --response-source {b0,checkpoint} --out-dir runs/m6/<run>`；矩阵模式加 `--models b0..b7 --seeds 42 43 44 --frozen-from runs/m5_1/stage1 --resume`。每次运行同时报 DE 频率基线、置零与目标置换对照（说明：`docs/M6_DOWNSTREAM_ENTRYPOINT_2026-12-04.md`）
- Week 8 交付表格（禁止手抄）：`python scripts/make_report_tables.py --baselines <baselines.json> --stage5 runs/m5_1/stage5 --stage4 runs/m5_1/stage4 --downstream runs/m6 --out-dir runs/report/tables`（四张表 + 图 1b 输入；缺表返回码 2）
- 合成数据端到端：`python scripts/make_synthetic_dataset.py --raw data/raw/synthetic_v1 --processed data/processed/synthetic_v1`
- 真实数据构建：填好 `configs/data.yaml` 后 `python scripts/build_dataset.py --config configs/data.yaml --out data/processed/<name>`
- 训练：`python -m cofi_gene.train --config configs/b3.yaml --seed 42`（产物在 `runs/<run_name>/`；B4/B5 用 `configs/b4.yaml`、`configs/b5.yaml`）
- M5 协议（Week 5）：单次训练加 `--edge-drop-fraction 0.3` / `--mask-other-view` / `--misalign-cross-view`；
  批量曲线用 `python scripts/run_robustness.py --dataset data/processed/<name> --device cuda`（每个 `(模型, 比例)` 是一次完整训练，结果写 `summary.json/md`）
- 目前实现 **B0–B7**（B4 门控融合、B5 跨图注意力、B6/B7 单轮边权反馈，`IMPLEMENTED_MODELS` 已含全部八组）；Week 3 细节见 `docs/WEEK3_IMPLEMENTATION_REPORT.md`，Week 4 见 `docs/WEEK4_IMPLEMENTATION_REPORT.md`，真实数据首轮结果见 `docs/ALL_MODELS_RESULTS_2026-11-19.md`。

**Cross-Graph Attention and Feedback-Guided Gene Embedding Learning**

> **深度学习课程小项目 · 第三版计划**  
> 团队：2 人 ｜ 周期：8 周 ｜ 计算资源：单张 NVIDIA RTX 5090（32 GB）  
> **范围锁定：B0–B7（共 8 组模型）；不增加其他模型或扩展任务。**

## 1. 项目定位与研究问题

不同生物学网络从不同角度反映基因关系，但网络结构通常存在缺边和噪声。我们希望用两个关系视图学习 Gene Embedding，测试跨图 Attention 能否帮助不同来源交换信息，以及将增强后的表示反馈至图结构、重新编码一次是否有额外收益。

这是一个**以完成、对比和解释实验为主的课程项目**，而不是复现完整虚拟细胞系统，也不以提出大型新模型为目标。

重点回答三个问题：

1. **融合是否有效？** 双图表示是否优于单图与原始特征？
2. **Attention 是否值得？** 在相同数据与训练条件下，Cross-Graph Attention 相比拼接和 Gated Fusion 是否有增益？
3. **Feedback 是否有效？** 一轮图结构反馈能否进一步提升连接预测的鲁棒性，并帮助未知基因扰动的 DE 预测？

**主流程：**

`两张证据图 → 独立 GCN → Cross-Graph Attention / Gated Fusion → 单轮 Graph Feedback → Gene Embedding → 轻量 MLP 下游验证`

## 2. 项目范围与任务边界

### 必做内容

- 两张图、统一基因集合、统一初始节点特征。
- 两层 GCN、拼接融合、Gated Fusion、**Source-aware Cross-Graph Attention**。
- **一次**受约束 Graph Feedback（每图一个独立 Edge Prediction Head），反馈后重新进行 GCN 编码。
- **B0–B7 八组对照**，并使用统一数据划分和下游模型。
- 上游 Link Prediction / 缺边鲁棒性实验；下游 unseen perturbation 的 DE 二分类实验。
- 基本可视化、结果分析和课程汇报。

### 明确不做

- 第三张图或独立 RNA-seq 数据处理流程；首版只使用两张 STRING 证据图。
- 多轮反馈、GAT 或大型 Transformer、复杂邻域 Token、额外高级模型。
- 完整重训或改造 PIE / STATE；不做虚拟细胞全模型复现。
- 额外的表达变化量回归任务或 Spearman 指标；**下游以 DE AUPRC 为主**。
- 为追求效果无限增加基线、数据集或调参规模。

> 如果项目按计划完成，B0–B7 和规定实验即为最终交付；不再临时追加 B8。

## 3. 数据准备

| 数据/对象 | 采用方案 | 控制原则 |
|---|---|---|
| 图 A | STRING experimental evidence（实验关联证据） | 保留该通道的边与得分 |
| 图 B | STRING co-expression evidence（共表达证据） | 保留该通道的边与得分 |
| 节点集合 | 初步约 3,000–5,000 个对齐基因 | 优先保证与下游数据的基因交集和覆盖率 |
| 初始节点特征 | 可获取的 gene description embedding | 各模型使用同一份特征 |
| 下游数据 | PIE 提供的 Replogle–Nadig 预处理扰动数据 | 重点评价未在下游训练中出现的扰动目标基因 |

**数据注意事项：**

1. STRING 的两个图是**同一数据库的不同证据视图**，不是完全独立的数据来源；报告中应如实表述。
2. 固定 STRING 版本、物种、通道分数阈值、基因 ID 映射及数据随机种子；不以 combined score 代替两个独立通道。
3. 只用公开的基因属性和图信息学习上游 Embedding，**不使用下游测试扰动的响应标签**。
4. 记录最终可用基因数、各图边数、两图重合边比例，以及下游扰动目标和响应基因的覆盖率。数据规模不以恰好达到 5,000 个为硬要求。

## 4. 技术路线

### 4.1 Multi-Graph Encoding

图 A、图 B 分别使用**独立的两层 GCN**，输出 128 维的节点表示：

- 图 A：`X, G_A → GCN_A → H_A`
- 图 B：`X, G_B → GCN_B → H_B`

两个编码器参数独立，输入节点特征 `X` 相同。优先保持简单，必要时加 Dropout，不引入更复杂的 GNN。

### 4.2 跨图融合：Gate 作基线，Attention 作重点

**Gated Fusion（B4、B7）**：对同一基因在 `H_A`、`H_B` 中的表示计算融合门控，得到两份来源特异、带残差的更新表示。

**Source-aware Cross-Graph Attention（B5、B6）**：

- 分别以图 A 和图 B 的基因表示作为 Query；Key/Value **至少包含该基因在自身图和另一张图的两个候选表示**。
- 使用来源编码或来源特异线性投影，并加入残差连接，分别输出 `Z_A`、`Z_B`。
- **不采用“每个 Query 只注意另一个图的单个 Key”**：单 Key Softmax 权重恒为 1，起不到选择信息的作用。
- 两图两 Token 的 Attention 本身仍是轻量融合机制；是否优于 Gate，以 B4 vs B5 和 B7 vs B6 的实验结果判断。

为了统一下游输入维度，对双图输出使用**拼接 + 线性投影至 128 维**。B3–B7 使用相同的输出维度和适配原则。

### 4.3 One-Step Graph Feedback

仅对带 Feedback 的 **B6、B7** 执行：

1. 在各自的网络上，用独立的 Edge Prediction Head 对已有边和少量候选边评分。
2. 对原图边权进行有幅度限制的调整；如实现和验证允许，可根据统一阈值加入少量高置信候选边。
3. **只更新一次**图结构，再用对应图的 GCN 重新编码，得到最终 Embedding。
4. 禁止把评估隐藏边的真实标签送进训练、候选筛选或反馈图；不直接把图 A 的已知边复制成图 B 的边。

**范围控制：**先确保“边权重调整 → 二次编码”的反馈闭环可以运行；少量候选补边属于**同一个 Feedback 模块的实现增强**，不是额外新增模型。若补边引发评估泄漏或训练不稳定，固定采用重加权版，并在报告中说明。

**训练损失：**上游以两张图各自的 Link Prediction BCE + Negative Sampling 为主，必要时使用轻量边权变化约束。图结构更新可采用分阶段实现，无需为课程作业构建复杂的端到端可微图编辑框架。

### 4.4 Lightweight Downstream Evaluation

冻结各组得到的 128 维 Gene Embedding，统一训练同结构的小型 MLP：

- 输入：**扰动目标基因**表示、**待预测响应基因**表示、细胞环境标识/特征、响应基因的对照表达信息。
- 输出：该响应基因在该扰动下是否为差异表达基因（DE）的概率。
- 标签：根据预先统一的显著性判定规则生成，不为不同模型单独修改。
- 关键评估：**DE AUPRC**（主要报告按扰动聚合的宏平均，并标注阳性比例）。

**Unseen perturbation 划分：**按**扰动目标基因 ID**分割下游训练/验证/测试；同一目标基因在不同细胞环境中的响应记录应进入同一分组。可以使用测试基因公开的先验特征与网络结构，但不得使用它的测试响应标签训练上游或下游模型。所有 B0–B7 共用同一划分、MLP、优化设置和训练预算。

## 5. 模型对照：只做到 B7

| 编号 | 配置 | 目的 |
|---|---|---|
| **B0** | 原始 Gene Description Embedding（无 GCN） | 判断图学习是否带来价值 |
| **B1** | 单图 A + GCN | 评价实验关联视图 |
| **B2** | 单图 B + GCN | 评价共表达视图 |
| **B3** | 双图 GCN + 拼接投影 | 简单双图融合基线 |
| **B4** | 双图 GCN + Gated Fusion | 学习式门控融合基线 |
| **B5** | 双图 GCN + Source-aware Attention | 验证 Attention 的作用 |
| **B6** | B5 + **One-Step Feedback** | 验证 Attention 路线上的反馈收益 |
| **B7** | B4 + **One-Step Feedback** | 检验 Feedback 是否依赖 Attention |

**关键比较：**

- `B0 vs B1/B2/B3`：图结构和双图信息是否有益？
- `B3 vs B4 vs B5`：拼接、Gate、Attention 哪种融合更有效？
- `B5 vs B6`：在 Attention 路线上，Feedback 是否有帮助？
- `B4 vs B7`：在 Gate 路线上，Feedback 是否有帮助？
- `B6 vs B7`：有 Feedback 时，Attention 和 Gate 哪种更合适？

> B0–B7 全部参加下游比较。上游 Link Prediction 仅比较适用于当前目标图的模型：B0 使用相同的边预测头作为特征基线；单图 B1/B2 分别评估其对应图，不强行要求单图模型预测未使用的另一张图。

## 6. 实验与指标

### 实验一：模型消融（必做）

- 固定数据、隐藏维度、下游 MLP 和优化预算，比较 B0–B7。
- 对双图模型记录来源特异的节点表示和各图单独的关系预测效果。
- 特别关注 `B4/B5`、`B5/B6` 和 `B4/B7` 这三组差异。

### 实验二：图恢复与缺边鲁棒性（必做）

- 对图 A、图 B 分别做固定的训练/验证/测试边划分。
- 在指定训练图上额外模拟 **10%、30%、50%** 的连接缺失，比较不同方法对固定评价边集合的预测表现。
- 指标：**Link Prediction AUPRC（主）**、AUROC（辅）。报告负样本采样方式和正样本比例。
- **防泄漏：**隐藏的验证/测试正边不能作为已知边参与编码或反馈；两图间若有重合边，区分“另一视图可见”和“双视图均遮蔽”的情况，避免夸大真正未知关系的恢复能力。

### 实验三：跨图互补性（简化验证）

- 使用**一次固定的 Gene ID 错位对照**：仅在跨图交互时打乱两图的基因对应关系，其余设置不变。
- 观察 B5（必要时 B6）性能是否下降，以支持模型确实利用了正确的跨图对应信息。
- 不追加新的网络或复杂的生物学解释任务。

### 实验四：未知扰动 DE 预测（下游重点）

- 在同一训练/验证/测试扰动基因划分上，分别使用 B0–B7 的冻结 Embedding 训练同规格 MLP。
- 核心指标：**DE AUPRC**；报告每个扰动的宏平均、整体指标与阳性率基线。
- 使用 **3 个随机种子**复现实验；对主要结果报告均值和标准差。
- 如果上游 Link Prediction 提升而下游 DE 无提升，也作为有效结果如实分析，不强行归因于虚拟细胞模型改进。

### 最终展示（控制在 3 类图）

1. **B0–B7 下游 DE AUPRC 对比柱状图**（带误差线）。
2. **Graph Robustness 曲线**（随删边比例变化的 Link Prediction AUPRC）。
3. **Graph Feedback 局部案例图**（原始边、重加权/补边的变化；不得把预测边当成已证实的生物学关系）。

## 7. 8 周进度安排

| 周次 | 核心任务 | 当周验收结果 |
|---|---|---|
| **第 1 周** | 配置 RTX 5090/PyTorch/PyG 环境；检查 STRING、PIE 数据字段与 ID | 数据可读取，确定划分规则和交集 |
| **第 2 周** | 建两张图、节点特征、边划分；实现 **B0–B3** | 单图/双图基线能稳定训练 |
| **第 3 周** | 实现 **B4 Gate、B5 Attention**，核对公平对照 | B0–B5 上游初步结果 |
| **第 4 周** | 实现一轮 Feedback：**B6、B7** | **B0–B7 全部跑通**（关键节点） |
| **第 5 周** | 上游消融、删边鲁棒性、简化 Gene ID 打乱测试 | Link Prediction 表格与鲁棒性曲线 |
| **第 6 周** | 下游冻结 Embedding + 统一 MLP | **B0–B7 首轮 DE AUPRC**（关键节点） |
| **第 7 周** | 整理固定超参数并运行 3 个随机种子；局部案例可视化 | 主要指标均值/标准差、三类图 |
| **第 8 周** | 结果分析、代码整理、报告与 PPT/演示 | 课程项目完整提交材料 |

如果某环节进度紧张，优先保证 **B0–B7 + 下游 DE AUPRC + 一组可靠的图鲁棒性测试**，再补其他展示；不追加研究方向。

## 8. 两人分工与资源使用

**生物学方向同学：**负责 STRING 证据筛选、基因 ID 对齐、下游 DE 标签和扰动基因划分、边关系合理性检查、结果生物学解释。

**AI 方向同学：**负责 GCN、Gate/Attention、Feedback、Link Prediction 损失、B0–B7 实验脚本、下游 MLP 与绘图。

**共同负责：**实验协议与泄漏检查、关键结果复现、报告写作及最终汇报。

**RTX 5090 使用原则：**两张图、3,000–5,000 个基因和 128 维轻量 GCN/Attention 不是重计算任务；优先将资源用于**公平比较和 3 次重复实验**。批量处理候选边，避免枚举/保存全部基因对；先验证 PyTorch/PyG 与显卡架构兼容，再启动完整训练。不因显卡充裕而增加模型规模。

## 9. 完成标准与风险处理

**课程项目完成标准：**

- [ ] 形成两张证据图，记录节点/边数量、数据版本和基因覆盖率。
- [ ] B0–B7 八组模型全部可运行并可复现。
- [ ] Attention、Gate 和 Feedback 有明确、可解释的成对消融。
- [ ] 不混用图隐藏边和下游测试扰动响应标签。
- [ ] 完成上游 Link Prediction / 鲁棒性评估与下游 DE AUPRC 对比。
- [ ] 至少 3 个随机种子复验主要结果，提供图表、代码和报告。

**风险预案：**

- **Attention 不优于 Gate：**照实报告，分析两来源轻量融合的局限，不更换题目。
- **Feedback 不优于无反馈：**区分是否来自边权更新过强、候选边质量或重复编码，保留负面结论。
- **STRING/PIE 交集较小：**优先保证 ID 对齐和实际覆盖率，不为凑基因数引入新数据源。
- **时间不足：**坚持 B0–B7 范围，降低可视化复杂度，不做额外模型。

## 10. 最终交付

1. **代码**：数据预处理、8 组模型训练/评估、统一配置及随机种子。
2. **结果**：基线表、上游 Link Prediction/鲁棒性表、下游 DE AUPRC 表、3 类可视化。
3. **课程报告与展示**：方法示意、实验设置、消融结果、局限性和结论。

**一句话总结：**用两张 STRING 证据图和轻量 GCN，在 B0–B7 的固定工作量内，重点检验 **Cross-Graph Attention** 与 **单轮 Graph Feedback** 是否能改善 Gene Embedding 及其在未知扰动 DE 预测中的表现。

---

**资料入口：** [STRING](https://string-db.org/) ｜ [PIE 项目](https://github.com/ArcInstitute/pie) ｜ [PIE 预处理数据](https://huggingface.co/datasets/arcinstitute/PIE_replogle_nadig_essential) ｜ [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
