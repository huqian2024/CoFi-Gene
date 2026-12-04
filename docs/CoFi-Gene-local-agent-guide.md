# CoFi-Gene 代码审查与本地 Agent 开发指南

**审查基线**　2026-12-03，`main`，提交 `39f51adcae5d1239aeca5de7b993c42d5a3cc36b`。下文路径、行号和复现结果均对应此版本。[固定版本源码](https://github.com/huqian2024/CoFi-Gene/tree/39f51adcae5d1239aeca5de7b993c42d5a3cc36b)

**第一项改动应修复两个批量入口的 `--dataset` 传递。** 目前脚本可以在内存中使用用户指定的数据，却到默认合成目录做审计和计算 SHA-256。默认目录缺失时，正确输入也会被拒绝；默认目录恰好存在时，结果可能带上另一份数据的身份。这个修复在 CPU 上用替身函数就能验收。

## 1. 可直接交给本地 agent 的任务单

> 先读仓库的 `AGENTS.md` 和它指定的项目文档，核对当前 checkout 与审查基线的差异，保留用户未提交的修改。按下表处理工单，每项先写一个在修复前失败的回归测试。优先核对本机已有的服务器补丁，再移植需要的改动。使用临时目录、合成数组、手写 JSON、CLI dry-run 和固定权重的只读前向验证。全程零个训练 epoch，不启动训练矩阵、调参或下载真实数据和权重。每项交付说明涉及入口、兼容性、实测结果和未验证条件。

| 顺序 | 工单 | 优先级 | 交付判据 |
| --- | --- | --- | --- |
| 1 | A · 批量入口的数据身份 | P0 | 加载目录、解析后配置、审计和结果哈希指向同一份数据 |
| 2 | B · 基因标识归一化 | P0 | 普通名称的点号数字后缀得以保留，特征行和节点一一对应 |
| 3 | C · 无参数 B0 与邻接矩阵构造 | P0 | 等维点积 B0 可直接评分，稀疏邻接的辅助张量遵循输入设备 |
| 4 | D · 阶段汇总与鲁棒性图 | P0 | AUROC 图读取 AUROC，删边比例和随机种子分别处理 |
| 5 | E · 续跑与中断恢复 | P1 | 残缺产物能识别，完整冻结评估可复用，更换输入不会误跳过 |
| 6 | F · 冻结评估与反馈案例 | P1 | checkpoint 能还原原图协议，案例导出能还原正确边权 |
| 7 | G · 审计与聚合边界 | P1 | 坏权重会被拒绝，不可比的结果不会进入同一正式均值 |
| 8 | H · 主分支和服务器证据对齐 | P1 | 从首页能区分本地可运行代码、服务器已报告结果和缺失输入 |

A、B、D 可独立提交。E、F、G 可复用 A 确认的数据身份。H 的补丁盘点适合在动手前完成，进度索引可在各项验收后更新。

## 2. 项目现状与本次验证范围

| 环节 | 主分支已具备的内容 | 与开发工作的关系 |
| --- | --- | --- |
| 数据 | STRING 双证据图、节点对齐、特征降维、固定正负样本、目标级拆分和泄漏审计 | 可用小型合成文件验证数据与索引契约 |
| 上游 | B0 特征基线、B1/B2 单图、B3 拼接、B4/B5 门控或注意力、B6/B7 单轮反馈，以及 Stage 0–5 编排 | 模型注册表、配置与图扰动逻辑已有实现，应复用现有入口 |
| 结果工具 | 多种子聚合、配对差值、SVG 绘图、反馈案例导出 | 手写已知答案的 JSON 即可验证数值、标签、顺序与缺失值 |
| 下游及扩展 | main 有 PIE 接口和结果报告，文件树中没有 `scripts/run_downstream_de.py`；最新三视图报告把脚本和产物定位在服务器 | 可先修来源索引和读写接口。补丁缺失时，不从论文式结果表反向拼装服务器实现 |

**当前进度容易读错。** `docs/STATUS.md` 首屏日期是 11 月 28 日，仍将 Stage 5 列作待运行；11 月 30 日的报告已记载服务器完成 48 次上游运行、8 次冻结评估和一轮下游复测。12 月 3 日的三视图报告使用一个上游种子、三个下游 MLP 种子。对主指标“每目标 AP”，三图交互相对双图交互的平均差约为 +0.0004，三个配对种子的方向不一致。状态页应保留指标与重复层级。以上为仓库报告所述，本次未独立复算真实实验。[11 月 30 日复测](https://github.com/huqian2024/CoFi-Gene/blob/39f51adcae5d1239aeca5de7b993c42d5a3cc36b/docs/M5_1_WEEK7_REAL_RESULTS_2026-11-30.md) · [12 月 3 日三视图报告](https://github.com/huqian2024/CoFi-Gene/blob/39f51adcae5d1239aeca5de7b993c42d5a3cc36b/docs/M6_ABC_MULTIVIEW_RESULTS_2026-12-03.md)

**本次审查记录**

| 检查 | 在基线提交上观察到的结果 |
| --- | --- |
| 正常路径 | Python 3.12.16；第 5 节的定向 pytest 共 **41 passed**。源码与脚本编译通过。合成上游数据集构建成功，审计 **44 项、0 失败、0 警告**。Stage 5 单格 dry-run 打印计划 |
| 批量入口 | 在两个入口用替身拦截 `train_link_prediction`，实际合成数据对象已传入，但配置均指向 `data/processed/synthetic_v1`。用阶段入口传下来的目录做审计，A06 返回 FAIL |
| 标识符 | 虚构输入 `TEST.1`、`TEST.2` 均被归一化成 `TEST` |
| 汇总与图表 | 工单 D 的四行输入在阶段摘要中得到 `n=4, mean_ap=0.5`；请求画 AUROC，却得到纵坐标 `[0.4, 0.8]` |
| 续跑 | 目录内只有一份非空 `eval.json` 时，`is_complete` 返回 False；只有一份单字段 `{"status":"complete"}` 的 `metrics.json` 时返回 True |
| 审计与聚合 | 将一条合成编码边的权重改为 NaN，审计仍 PASS；将不同 seed、不同删边比例、均无数据哈希的两条记录聚合，`integrity.blocking=False` |
| 补丁可得性 | 远端返回 `main`、`codex/m5.1-evaluation-audit`、`feat/week2-data-pipeline` 三个分支头。按 11 月 30 日报告中的完整服务器提交取回时，远端返回 `not our ref`。本地已有对象仍可用于核对 |
| 验证边界 | 环境没有 torch、CUDA 和 pyarrow。合成生成器明确跳过 PIE parquet。B0、CUDA 和 checkpoint 路径的结论来自下列源码及已注明的服务器记录；未运行全套含训练测试 |

## 3. P0 工单

### A · 让用户选择的数据贯穿加载、审计和产物

**定位。** `scripts/run_experiments.py:242` 和 `scripts/run_robustness.py:208` 构造配置覆盖项，都遗漏 `data.processed_dir`。`configs/_base.yaml` 提供合成目录默认值。`src/cofi_gene/train.py:155` 按配置选审计目录，第 270、295 行又从配置路径计算结果哈希。单次 CLI 在同一文件第 397 行已正确处理 `--dataset`，可参照。特别注意 robustness 的外层摘要可能记录正确路径，单格 metrics 却记录另一个路径。

**修改。** 每个批量入口只解析一次实际目录，用同一值加载数据、生成最终配置并执行审计。核对 `runtime.dataset_dir` 与 `data.processed_dir` 的取值来源，避免审计与指标各用一个目录。保留已发布 `dataset_sha256` 的含义，即 NPZ 文件字节哈希。节点顺序与目标划分保存在 `dataset.json`，需要验证它们时另加元数据或有序数组摘要。纯内存调用方应能明确表示“无磁盘来源”。

**验收。** 在 `tests/test_m5_1_experiment_runner.py`、`tests/test_week5_robustness_script.py` 用 `tmp_path` 和 spy 拦截执行器。分别制造默认目录缺失、默认目录另有一份不同数据两种情况。断言捕获的实际目录、A06 的哈希及结果记录都匹配所选输入。另测不存在的输入路径配合 `--dry-run` 能列计划且不创建产物。不要用“把数据复制到默认目录”来让用例通过。

### B · 只剥离已识别标识符的版本后缀

**定位。** `src/cofi_gene/gene_ids.py:35–53` 对任意结尾为 `.数字` 的字符串截断，超出函数说明的 Ensembl 情形。`pipeline.py:135–140` 在两个特征行名称因归一化变得相同时会拒绝构建。STRING 映射与 PIE 目标也调用同一规则。服务器报告列出已有修复 `d3c5433a435b`。

**修改。** 核对现有测试及可取得的补丁，明确支持的 Ensembl 标识格式，只在整个标识匹配时去掉版本号。普通 symbol 保留点号数字，维持空白、大小写、占位符和真实冲突计数的现有语义。保留特征行的重复检查。

**验收。** 在 `tests/test_gene_ids.py` 覆盖版本化 ENSG、无版本 ENSG、既有的 `9606.ENSP…` 样例、`TEST.1` / `TEST.2`、占位符、大小写和空白。用两行可区分的矩阵走 `_load_features`，核对两行原顺序与数值。规则变化记录到构建版本；已生成的数据集保留原身份。

### C · 支持无参数 B0 直接评分，并修复邻接的设备归属

这两处可拆为两个提交。首轮报告给出服务器补丁线索 `0df87b474f02`（B0）和 `7386d5ab7e4f`（CUDA）。当前 main 保留以下触发条件。[首轮运行及修复记录](https://github.com/huqian2024/CoFi-Gene/blob/39f51adcae5d1239aeca5de7b993c42d5a3cc36b/docs/FIRST_ROUND_RESULTS.md)

| 子项 | 触发条件及源码 | 实现与验收 |
| --- | --- | --- |
| B0 空参数 | `models/__init__.py:115` 在 `feature_dim == fusion_dim` 时使用 Identity，默认 dot 头无参数；`train.py:209` 却总是创建 Adam。真实 128→128 满足条件，常用合成 16→128 会创建线性层而绕开它 | 对确实没有可训练参数的模型直接评分，复用审计、评估和产物格式，记录实际优化步数为 0。保留带投影或可学习 head 的路径。用固定 128 维输入对照手算点积，让 Adam 被构造即令测试失败。检查冻结加载器可读取空 state dict，预算统计不把该格算成训练触顶 |
| CUDA 邻接 | `models/gcn.py:34–59` 创建缺省权重、自环和度数张量时缺少 device；CUDA 边索引可能与默认 CPU 张量参与拼接、索引累加 | 在 `normalized_adjacency` 中以边索引 device 为准创建或转换各张量，保持 dtype、对称化、自环、coalesce 语义。两个节点、一条单位权重边，加自环后稠密矩阵四项均为 0.5。加测空图、显式权重和关闭自环。CUDA 可用时对比 CPU 数值与输出设备，设备缺失时记为 skip |

### D · 修复删边比例、随机种子和指标的混用

**定位。** `scripts/run_experiments.py:157–178` 按模型和通道求均值。Stage 4 的 0% 与 50% 删边由此变成同一组“重复观测”。`scripts/make_figures.py:118–125` 对阶段 `rows` 固定读取 `channels`（AP），并让同一模型同一比例的最后一行覆盖之前的种子；第 192 行却按请求的指标写纵轴标签。旧 `table[metric][channel]` 格式走独立分支。

**最小反例。** 以下四行模型均为 `b1`、通道 A、状态 complete。数字仅供回归测试。

| ratio | seed | channels.A（AP） | auroc.A |
| ---: | ---: | ---: | ---: |
| 0.0 | 42 | 0.2 | 0.9 |
| 0.0 | 43 | 0.4 | 0.7 |
| 0.5 | 42 | 0.6 | 0.8 |
| 0.5 | 43 | 0.8 | 0.6 |

**修改与验收。** 按模型、通道、比例、seed 唯一标识观测，只在同一比例内跨种子求均值。此例 AP 曲线必须为 `[0.3, 0.7]`，AUROC 为 `[0.8, 0.7]`，每点 `n=2`；逆序输入结果相同。重复完整观测键应给出诊断。Stage 4 的 Markdown 分比例，Stage 5 保留同条件的样本标准差。保留原始 `rows` 和旧表格式的读取，显式映射支持的指标，未知指标在写 SVG 前报错。给 `tests/test_week7_scripts.py` 和 `tests/test_m5_1_experiment_runner.py` 加数值断言，覆盖 JSON、绘图数据和纵轴标签三层。

## 4. P1 工单

### E · 续跑要识别阶段、输入和完成产物

**定位。** `run_experiments.py:118–150,330` 的跳过逻辑只看 `metrics.json`，Stage 3 却写 `eval.json`。收集阶段行时任何非空评估对象都可被算成 complete；坏 JSON 还可能中断整张汇总。`train.py:335–342` 先写标为 complete 的 metrics，再写 audit、config 和 checkpoint。异常中断可能留下虚假的完成标记，同名目录也可能残留另一数据集或 split 的结果。

**修改。** 让恢复和摘要共用按阶段判定的读取逻辑。训练格核对模型、配置、数据身份、必要产物及审计模式；冻结格核对 `eval.json` 的模型、split、指标结构、评估数据和 checkpoint 身份。用同目录临时文件写完后替换，最后发布完成记录。重写已有单元时防止旧完成标记与新文件交叉生效。旧记录能读取，但证据不足时明确标记无法自动复用。

**验收。** 使用只写文件并计数的假执行器，检查首次执行、再次 resume、截断 JSON、缺 `model.pt`、仅有有效 `eval.json`、改变 val/test、切换数据以及写失败后重试。现有 `test_completion_requires_a_parsable_complete_metrics_file` 把单字段文件视为完成，应随新契约更新。摘要要能显示缺失或失败的单元，并保留其他完整行。

### F · 冻结评估和反馈导出还原 checkpoint 的图协议

**定位。** `evaluate.py:120–150` 读 checkpoint 后，从空 `data` 字典重建扰动条件，只接纳显式覆盖。`scripts/export_feedback_case.py:63–85` 使用类似逻辑。训练时 `train.py:183–191` 还会设置跨图错位排列；它在 `models/__init__.py:166` 注册为非持久 buffer，仅载入 state dict 无法恢复。默认零删边的测试难以暴露差异。

**修改。** 从 checkpoint 的已解析 data 配置及 seed 开始，复制后逐项叠加显式评估参数。沿用 `apply_data_perturbations` 和现有排列生成、指纹函数。处理旧 `mask_other_view` 与新协议字段的冲突；显式 0.0 须能覆盖原比例。输出实际协议、删边通道、错位指纹和显式覆盖项。新产物记录有序节点、特征、编码图和正边划分的身份。Stage 3 允许更换评估负样本，不能用整份 NPZ 哈希相等作为准入条件。旧 checkpoint 缺元数据时说明哪些条件无法核对。

**反馈边权还有一个可手算的边界。** `models/feedback.py::feedback_weights` 将缺省权重视为 1，而 `feedback_report.py:69` 导出的 `before` 为 0。让报告复用模型的缺省值语义。用无显式权重、`alpha=0` 的小图验收，所有边应满足 `before=after=1, delta=0`。另核对导出打分输入与同一模型版本在真实反馈前向中的输入。

**验收。** 有 CPU torch 时，直接构造固定参数模型并保存 state dict 和配置，用 `eval()`、`no_grad()` 对照直接前向与载入后前向的分数、编码边集合和错位指纹。覆盖显式 0%、仅负样本不同、节点顺序被交换及旧 checkpoint。无 torch 环境仍可对配置解析和数据身份执行纯函数测试。

### G · 让审计拦住坏权重，让聚合拦住不可比结果

1. **权重。** `dataset.py:231–242` 只用 `weights.size` 核对元素个数，NaN、Inf 或形状 `(E,1)` 都可能通过该项。对 train、val、test、encode 的权重检查一维、长度和有限数值，返回通道、字段和位置。保留合法空数组及现有计量单位。`audit.py:131–150` 的往返检查补上权重及 `target_splits`。在数据独立副本上分别注入异常，断言对应 C06 失败并生成结构化报告。
2. **可比性。** `aggregate.py:246–271` 构造来源集合时过滤掉空哈希，记录删边比例却没有据此阻断混合。用于正式比较时，核对数据身份、split、协议、删边模式、比例、通道、错位控制与负采样方案。不同条件按组输出或给出阻断原因；保留旧格式的诊断入口，展示其未知字段。保持图表入口对 `integrity.blocking` 的处理。
3. **验收。** 扩展 `tests/test_m5_1_audit.py` 和 `tests/test_week7_aggregate.py`，覆盖来源完整与缺失混合、同模型不同 seed 且比例不同、同条件三个 seed、预算触顶以及历史格式。合法的多比例 Stage 4 可分别显示各点。只有试图把不同条件汇入同一组均值或配对差时才阻断。预算或种子数量提示应保留其原有含义。

### H · 将服务器已完成的工作准确映射到 main

**定位。** 11 月 30 日报告列出独立服务器提交 `e3d4de3d4691b855c83d98f81ada8d80f5c6e048`，并说明服务器保留了来源特异的 B4–B7。主分支 `models/__init__.py::_fuse` 中存在向两个通道返回同一融合表示的分支。模型编号相同不足以证明实现和 checkpoint 可以互换。

**修改。** 在现有 `docs/STATUS.md` 顶部维护一张索引，列出任务、日期、报告、代码提交、main 入口、产物归属、本地验证情况。README 指向此索引。分别登记 11 月 30 日复测及角色对照、12 月 2 日 CollecTRI 两份报告、12 月 3 日三视图报告。保留历史数字和协议说明。若本地已有服务器补丁，逐项核对变更和测试；若没有，标记“服务器已有报告，源码待取得”，A–G 可独立推进。

**验收。** 首页能到达对应报告，main 入口相对路径实际存在，服务器专有入口明确标识。涉及 B4–B7 的代码移植先列明融合输出、反馈输入、张量形状和 checkpoint 版本差异，作为单独变更评审。三视图探索单列；本轮不用新增模型或重造服务器管线来完成索引。

## 5. 零训练验证命令与交付格式

从仓库根目录执行。在项目开发环境中安装基础测试依赖可用 `python -m pip install -e '.[dev]'`；若需验证 parquet 格式路径，使用 `.[dev,data]` 和合成文件。C、F 涉及模型的用例仅需 CPU torch。下列是本次选定的基线用例，后续按工单追加新用例的 pytest 节点名。

```bash
git rev-parse HEAD
git status --short
python -m compileall -q src scripts
python -m pytest -q \
  tests/test_gene_ids.py tests/test_m5_1_audit.py tests/test_week7_aggregate.py \
  tests/test_week7_figures.py tests/test_metrics.py \
  tests/test_m5_1_experiment_runner.py::test_dry_run_prints_the_plan_and_writes_nothing \
  tests/test_week7_scripts.py::test_make_figures_robustness_from_stage_rows
```

用新临时目录覆盖一次真实命令行的数据构建、审计与矩阵预览。

```bash
check_dir="$(mktemp -d)"
python scripts/make_synthetic_dataset.py \
  --raw "$check_dir/raw" --processed "$check_dir/processed"
python scripts/audit_dataset.py \
  --dataset "$check_dir/processed" --out "$check_dir/audit.json"
python scripts/run_experiments.py --stage 5 \
  --dataset "$check_dir/processed" --out-dir "$check_dir/plan-only" \
  --only-models b0 --only-seeds 42 --dry-run
test ! -e "$check_dir/plan-only"
```

不要用全量 pytest 作为本轮零训练验收。例如 `tests/test_week7_scripts.py::test_export_feedback_case_writes_a_case_json` 在装有 torch 时会实际优化一个 epoch。保留原 CI 覆盖，本地只执行已核对的节点。对于 C、F 的新用例，可设优化器构造或 `step()` 被意外调用时立即令测试失败。

**每项提交的交付清单**

- 触发条件、影响的用户入口和涉及文件。
- 修复前的实际值、修复后的期望值和回归用例名。
- 已运行的命令及 passed / failed / skipped，分别标明 torch、CUDA 和 parquet 是否覆盖。
- 对旧配置、JSON、checkpoint 的兼容处理，以及仍需服务器材料才能核对的部分。
- 若改动影响旧结果的解释，指出受影响的条件与指标；合成用例只作为代码证据。
