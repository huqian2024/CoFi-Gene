## 工程实现选择（由 coding 负责同学决定，可随时复议）

- 上游模型/训练器不依赖 PyG（见 D-013），数据与划分代码不依赖 torch，便于 CPU 与 CI 验证。
- 负样本在数据构建阶段一次性抽样并写入数据集，所有模型共用同一份，避免"每个模型自己的负样本"造成不可比。
- 模型 B4–B7 在注册表中显式抛 `NotImplementedError`，防止用占位实现产出消融表。（Week 3/4 起 B4–B7 已全部实现，此条仅保留当时"不用占位实现"的意图）

## 待确认问题优先级（2026-11-01 整理，Week 2 结束时）

按"阻塞程度 × 现在不改就要返工的量"排序。**未确认前一律沿用下表的"当前默认"，不得写成既定结论。**

### P0 — 不确认就无法跑真实数据（阻塞 M1 收尾）

| 优先级 | ID | 需要谁定 | 问题 | 当前默认（可改） | 不定的后果 |
| --- | --- | --- | --- | --- | --- |
| P0-1 | D-005 | 两人共同 | STRING 版本 / 物种 / 两通道阈值 | v12.0、human 9606、A=400、B=150（仅模板注释，未确认） | 图规模与通道语义都会变，所有上游结果要重跑 |
| P0-2 | D-009 | 生物学方向 | 蛋白→基因符号冲突取舍 | 大写、去 Ensembl 版本号、同符号取字典序最小 protein id | 节点集不确定，覆盖率与下游交集无法报告 |
| P0-3 | D-014 | 两人共同 | DE 标签规则 | `p_adj < 0.05`，`|log2FC|` 门槛关闭 | 阳性率与下游基线不定，指标不可比 |

### P1 — 不确认就会导致 B0–B7 不可比（阻塞 M3 开跑）

| 优先级 | ID | 需要谁定 | 问题 | 当前默认（可改） | 不定的后果 |
| --- | --- | --- | --- | --- | --- |
| P1-1 | D-012 | 两人共同 | `gene_text` 3072→128 的压缩方法 | 固定符号 SVD/PCA，不做 z-score | 方法一换，B0–B7 全部重跑 |
| P1-2 | D-017 | 两人共同 | 降维在哪个基因集上拟合 | 在最终节点集上拟合 | 节点集变化时需重建，可能影响公平性 |
| P1-3 | D-011 | 两人共同 | 边权是否归一化 | `none`（保留 STRING 0–1000） | 影响收敛与各模型相对表现 |
| P1-4 | D-015 | 两人共同 | 负样本比例 / 是否跨 epoch 重采样 | 每 split 1:1，构建期固定、全模型共用 | 换比例后 AUPRC 不能跨版本比较 |
| P1-5 | D-018 | coding + 训练方 | 训练预算（lr / epochs / early-stop / 参数量） | `_base.yaml` 占位值（lr 0.01 / 200 epoch / patience 50） | 预算不固定，消融结论不成立 |

### P2 — M5 之前必须定，今天不阻塞

| 优先级 | ID | 需要谁定 | 问题 | 当前默认（可改） | 不定的后果 |
| --- | --- | --- | --- | --- | --- |
| P2-1 | D-016 | 两人共同 | 是否启用"双视图均遮蔽"口径 | 关闭 | 鲁棒性实验口径不明，可能夸大恢复能力 |
| P2-2 | D-010 | 生物学方向 | 重复边分数合并策略 | 取最大值 | 边权分布改变，需重跑 |
| P2-3 | D-008 | coding | manifest 字段与数据目录约定 | 已实现格式（见 `DATA_CONTRACT.md` 第 4 节） | 复现成本上升，不影响正确性 |

### 已定（无需再讨论）

- D-001～D-004：研究范围、两个通道、主要指标、下游分组键。
- D-013：上游不引入 PyG（工程选择，可复议但不影响研究结论）。

新增格式：`D-00x | 已锁定/待定/已废弃 | ...`，并在 PR 中说明依据。不确定的细节不要写成既定事实。

## Week 3 新增待确认项（2026-11-07，仅在末尾追加，未改动既有条目）

三者的**实现状态**：已按"工程默认"实现并通过测试（`tests/test_week3_models.py`），
但**不是**已批准的研究决定。需要两人确认后才可写成结论/进入报告方法节。

| 编号 | 需要谁定 | 问题 | 当前默认（可改） | 不定的后果 |
| --- | --- | --- | --- | --- |
| D-019 | 两人共同 | B4 门控的确切形式 | 单层 `g = sigmoid(Linear([H_A;H_B]))`，`H = g⊙H_A + (1-g)⊙H_B`，只输出一个融合向量（无隐藏层） | 换公式 → B4/B7 需重跑，B4 vs B3/B5 的结论口径改变 |
| D-020 | 两人共同 | B5 注意力的确切结构 | 4 头 × 32 维、每基因 2 token（自身图/另一图）、来源特异 Q/K/V、双向对称、残差默认关闭（`attention_residual` 可开）、注意力 dropout 跟随 `model.dropout` | 换结构/头数/残差 → B5/B6 需重跑；扩成邻域注意力属于范围变更 |
| D-021 | coding + 两人 | 双图模型的上游监督方式 | 每通道独立 head + 独立 BCE，打分对象是最终 `[N,128]` 嵌入（B4 门控输出 / B5 投影输出） | 若改成直接给 `Z_A`/`Z_B` 打分，必须同时解决"下游投影无梯度（未训练随机投影）"的隐患 |

补充说明（避免误读）：

- 这三条默认值**没有**被写进 `configs/_base.yaml` / `config.py` 的 `DEFAULTS`，因此 B0–B3 的 resolved config
  与 run 名 hash 完全不变（实测 `configs/b3.yaml` 仍是 `f2ebde49513f`）。
- 参数量：B3 = B4 = 70,272（feature_dim=16，两者都只含一个 256→128 投影，**参数对齐**），B5 = 169,344。
  若团队要求"容量可比的注意力基线"，那是一条**新的模型/对照**，属于研究范围变更，需先批准。
- `AGENTS.md` 4.2 写的是"两份来源特异、带残差的更新表示"，与 Week 3 执行指令"单个线性门 + 单一融合向量 +
  公式不含残差"不同。本轮**按执行指令实现**，并把差异记录在本节与
  `docs/WEEK3_IMPLEMENTATION_REPORT.md` §14.1；若确认执行指令为最终方案，请同步修订 `AGENTS.md` 4.2。



## Week 4 新增决策（2026-11-15，append-only）

| 编号 | 状态 | 决策 | 理由 / 影响 |
| --- | --- | --- | --- |
| D-022 | 已实现，超参待确认 | B6 = B5 + 单轮反馈、B7 = B4 + 单轮反馈；**只重加权既有训练边，不补候选边**。公式：`p = sigmoid(detach(head_c(H_c^(1))))`，`w' = clamp(w·(1+α(2p−1)), (1−m)w, (1+m)w)`，`α = 0.1`、`m = 0.5`；反馈后重建 `D^-1/2(A'+I)D^-1/2` 并用**同一套** GCN 参数二次编码，再走各自融合（B6 attention / B7 gate）。反馈模块**无参数**，故 B6/B7 与 B5/B4 参数完全对齐。 | `AGENTS.md` 4.3 的范围控制条款（先跑通"重加权→二次编码"，补边属可选增强）；`docs/STATUS.md` 旧文曾把"只调既有边权重"误记为 D-009，D-009 实为基因符号归一化，本条为补正。`α = 0` 是严格 no-op，可退回 B5/B4 对照；`m` 限制单轮幅度。反馈分数 `detach`，梯度不流经边权更新（避免"降权刷分"）；反馈图只取 `encode_edges`（训练子图），不接触隐藏边或测试标签。|
| D-023 | 待确认（实现默认） | 反馈在**每次 forward** 重新计算一次（每个 epoch 用当前模型重算），而非 warmup 后冻结 | 实现更简洁且与"每次仅更新一次图"不冲突；若改为冻结式，需新增 warmup 预算（会改动训练预算 D-018），故先按每 step 一次实现并记录。 |




## Week 5 新增决策（2026-11-22，append-only）

| 编号 | 状态 | 决策 | 理由 / 影响 |
| --- | --- | --- | --- |
| D-024 | 已实现（协议默认，待两人确认写进报告） | 缺边鲁棒性协议：只对每个通道的 **`encode_edges`** 删除固定比例（0/0.1/0.3/0.5）的边；`val`/`test` 正边与构建期固定负样本**不参与抽样**，因此三档共享同一评估集。每通道删边种子 = `SeedSequence([run_seed, channel_index, 0xC0F1])`，只依赖 `(seed, 通道序号)` 而不依赖比例，故删边集合随比例嵌套（10%⊂30%⊂50%）。每格**重新训练**，不在评测期删边。 | `AGENTS.md` §6 实验二要求“固定评价边集合”；嵌套抽样让曲线只反映信息损失而不是抽样噪声。若改成按比例重新洗牌，曲线会抖动，且不同模型看到的删边集合会随比例变化。记录在 `metrics.json` 的 `perturbation.channels.*.edge_drop`。 |
| D-025 | 已实现（默认关闭，绑定 D-016） | 双视图遮蔽的实现口径（`data.mask_other_view`）：若基因对 `p` 是通道 X 的 val/test 正边，则从另一通道 Y 的 **`encode_edges` 和 `train` 正边**同时删除。`val`/`test`/负样本/节点集不变，扰动后重跑 `CoFiDataset.validate()`。 | 只删编码图不够：Y 的监督仍会把“p 是边”教进共享表示，从而抬高 B 通道的恢复能力（夸大真正未知关系的可恢复性）。默认仍为 D-016 的“另一视图可见”（`false`），因为该口径需两人共同锁定后才能主导报告。 |
| D-026 | 已实现（工程默认，待确认是否作为正式对照） | Gene ID 错位对照（`data.misalign_cross_view`）：只在 b3–b7 生效；由 `(num_nodes, seed)` 生成 **derangement**（无不动点），在 fusion 之前对**单个视图**（默认第二通道 = B）做行置换，然后解码仍按原基因下标。编码器、两图结构、监督与评估边都不变；置换为 non-persistent buffer，`state_dict`/checkpoint 不变，`metrics.json` 记录 `permutation_sha256` 与通道名。 | 恒等映射是静默 no-op，不能当对照；只打乱融合的配对，才能回答“模型是否真的用到了正确的跨图对应”。若要改成“打乱两图基因 ID 后再建图”（数据层错位），属于新的实验口径，需另行批准并重跑。 |


## M5.1 新增决策（2026-11-28，append-only）

| 编号 | 状态 | 决策 | 理由 / 影响 |
| --- | --- | --- | --- |
| D-027 | 已实现（P0 修复） | 负样本改为**跨 split 互斥**：按 `train → val → test` 顺序采样并累积已用集合，后一个 split 的 forbidden = 该通道全部已知正边 ∪ 之前所有 split 的负边；三方两两不相交。train 负样本的种子派生与 forbidden 语义不变。 | `docs/M5_1_EVALUATION_AUDIT.md` B-01：旧实现三个 split 各自采样，只排除已知正边（服务器检查：A 12 对、B 354 对 test 负样本出现在 train 负样本里）。修复只改变 val/test 负样本，但**正式结果必须用新数据重训**；`real_v1` 保留不覆盖，新目录为 `real_v1_1`。 |
| D-028 | 已实现（协议默认，待两人确认写进报告） | 两套可见性协议：`cross_view_transfer`（Protocol A，默认；本通道隐藏自己的 val/test，另一视图可见同名基因对，必须报告可见数量/比例）与 `dual_view_strict_holdout`（Protocol B；把两通道 val/test 正边的并集从**两个编码图**和**两个训练正例集**同时移除，残留可见度必须为 0）。实现唯一化在 `cofi_gene/protocols.py`。 | 旧 `mask_other_view` 在两处实现且口径不同（pipeline 只删 encode，trainer 还删 train）。D-016 的"是否启用"升级为"用哪套协议 + 报告哪些数字"；Protocol A 的结论只能表述为跨证据迁移。 |
| D-029 | 已实现（P0 修复） | 缺边鲁棒性区分两种模式：`adjacency`（只删编码边，训练正例不变；**M5 历史口径**）与 `supervision_aware`（同一次嵌套抽样同时删编码边与训练正例，val/test 与负样本不动）。模式写入 `metrics.json.protocol.edge_removal_mode` 且出现在 run 名中（`adj`/`sup`）。 | 历史 M5 曲线只能称"邻接信息减少"，不能称"训练关系缺失"（B-03）。两模式都保持嵌套抽样与跨模型共享同一删边集合。 |
| D-030 | 已实现（强制闸门） | 训练入口默认 `audit_mode="strict"`：审计任何 FAIL 立即中止，不允许进入训练循环；`warn` 只用于诊断/兼容旧数据，`off` 仅限显式冒烟。审计报告写入 `run_dir/audit.json`，摘要写入 `metrics.json.audit`。 | 只修数据不够，必须让"违规数据无法进入训练"（B-02/B-05）。`A04/A06/A07` 等新检查使旧数据集无法静默通过。 |
| D-031 | 已实现（P1 增强） | 新增困难负样本 `degree_matched`（正例端点度数分桶、度数只来自协议可见训练图）与 `two_hop`（训练图两跳非边），fallback 显式可配（`uniform`/`relaxed_degree`/`error`）且统计 `fallback_rate`。默认仍为 `uniform_random` 以保持历史可比性。 | 均匀负样本可能让任务过于简单（B-06）。困难策略当前用于**评估/对照**（Stage 3 冻结评估）；若用于训练需另立配置与目录（方案二）。 |
| D-032 | 待确认 | ① 正式报告的主协议与主指标组合（建议：Protocol A 为迁移结论、Protocol B 为严格结论，主指标始终 AP）；② 是否把困难负样本**训练**（方案二）纳入范围（+8 格）；③ 是否研究 split seed 敏感性（需独立数据集，不与模型种子混用）。 | 这些选择会改变结论口径与服务器工作量，必须先由两人确认后再执行。 |


## Week 7 新增决策（2026-11-28，append-only）

| 编号 | 状态 | 决策 | 理由 / 影响 |
| --- | --- | --- | --- |
| D-033 | **已锁定**（D-018 收口） | 上游训练预算锁定为 `configs/_base.yaml` 的现值：`lr=0.01`、`weight_decay=0`、`epochs=200`、`eval_every=10`、`early_stop_patience=50`、`grad_clip=5`、`dropout=0.2`；所有 B0–B7、所有 seed 共用，禁止按模型单独调。`scripts/aggregate_seeds.py` 的 `budget` 块必须报告"最优 epoch = 上限"的 run 数。 | 与 M5/M6 历史口径一致，避免再改预算导致全部重跑；代价是部分 run 仍未收敛，因此报告必须写饱和比例（M5 为 26/40），不能把"预算内最优"表述为"已收敛"。 |
| D-034 | **已锁定** | Week 7 三种子（Stage 5）使用 `data/processed/real_v1_1` + `cross_view_transfer`（Protocol A），种子 42/43/44，只改模型初始化/训练洗牌种子，数据划分固定。报告必须同时给出 `audit.json` 里每通道的 `visible_in_other_encode` / 比例。 | 与历史数字可比；Protocol A 的结论只能表述为"跨证据迁移"。`dual_view_strict_holdout` 留作 Stage 2 的严格性诊断，不与 Stage 5 混表。 |
| D-035 | **已决定**（等待 M6 代码） | 图 1（下游 DE AUPRC）**不使用文档里手抄的数值**：等 `codex/m6-downstream`（`8ff31f8`、`scripts/run_downstream_de.py`）入库后，由该入口产出逐 run 的 `metrics.json`，再用 `scripts/aggregate_seeds.py`（若字段不同则加薄适配）生成标准表，最后 `scripts/make_figures.py --kind downstream` 出图。 | 手抄数值无法追溯、也无法验证三种子的原始文件；用未入库的数值画图会违反"结果必须可回溯"的原则。在 M6 入库前，图 1 的位置由**上游 AP 图**（同脚本生成）占位，并在报告中标注"下游图待 M6 复现"。 |


## M5.2 新增决策（2026-12-04，append-only；只修工程契约，不改研究范围）

| 编号 | 状态 | 决策 | 理由 / 影响 |
| --- | --- | --- | --- |
| D-036 | 已实现（P0） | **一次运行只有一个数据身份**：批量入口（`run_experiments.py` / `run_robustness.py`）把 `--dataset` 解析一次，同时用于加载、写进 resolved config 的 `data.processed_dir`，以及审计 A06 和 `dataset_sha256`。`metrics.json.dataset` 另记 `dataset_json_sha256`（节点顺序、特征身份与目标划分都在 `dataset.json` 里，NPZ 字节哈希看不到）。纯内存调用方以 `processed_dir=None` 明确表示"无磁盘来源"。 | 修复前：脚本用 `--dataset` 的数据，却到默认合成目录做审计与哈希；默认目录缺失时正确输入被拒（A06 FAIL），默认目录存在时结果带上另一份数据的身份。旧 `dataset_sha256` 含义不变（NPZ 字节哈希），新字段是附加信息。 |
| D-037 | 已实现（P0） | **只剥离 Ensembl stable ID 的版本后缀**：`ENSG00000141510.17` → `ENSG00000141510`；普通符号的「点+数字」（`TEST.1`、`TEST.2`）原样保留。规则版本号记为 `gene_ids.GENE_ID_RULE_VERSION = 2`，写入 `dataset.json.meta.gene_id_rule`。 | 修复前任意 `.<数字>` 结尾都被截断，`TEST.1`/`TEST.2` 会被合并成同一符号，导致特征行与节点不再一一对应。已生成的数据集**不重写**，靠新目录区分；特征行重复检查保留。 |
| D-038 | 已实现（P0） | **无参数模型直接评分**：当 `feature_dim == fusion_dim`（真实 128→128 B0）+ 无参数 `dot` head 时，B0 没有任何可训练参数，训练器在 `metrics.json` 里记 `model.trainable_parameters = 0`、`optimizer_steps = 0`、`best_epoch = 0`、`history = []`，只做一次验证/测试评分；不构造 `Adam`。预算统计因此不会把这格算作"训练触顶"。 | 修复前 `torch.optim.Adam(model.parameters())` 在空参数列表上直接抛 `ValueError`，真实数据上的 B0 无法运行。带投影或可学习 head 的 B0 路径不变。 |
| D-039 | 已实现（P0） | **删边比例是观测键的一部分**：阶段汇总按 `(model, channel, ratio, seed)` 唯一标识观测，只在同一比例内跨种子求均值；多比例阶段每格单独成列（`A@drop00` / `A@drop50`）。鲁棒性折线按 `(model, ratio)` 对种子取均值，并按请求的指标读对应列（`average_precision`←`channels`、`roc_auc`←`auroc`），未知指标在写 SVG 前报错。重复观测键只取首个并给出诊断。 | 修复前 Stage 4 的 0% 与 50% 被当成同一组"重复观测"（4 行 → `n=4, mean=0.5`），图上同一模型的同一比例还会被最后一个种子覆盖，且请求 AUROC 时读到的是 AP 列。旧 `table[metric][channel]` 格式仍可读。 |
| D-040 | 已实现（P1） | **续跑只复用可核验的格子**：训练格要求 `status=complete` + 模型/种子/比例/数据身份（目录+sha256）+ `model.pt`/`config.json` + 与 `audit_mode` 相符的 `audit.status=PASS`；冻结格要求 `eval.json` 的模型、split、逐通道指标结构、数据目录与 checkpoint 存在。`train.py` 先写 `status=running` 标记，产物（audit/config/weights）写完后**最后**用临时文件原子替换 `metrics.json`。旧记录可读但标为 `legacy`，不自动复用。 | 修复前只看 `status` 字段：`{"status":"complete"}` 就算完成（Stage 3 干脆没有 `metrics.json`），坏 JSON 会中断整张汇总，训练异常中断会留下"完成"标记，同名目录可能残留另一数据集/split 的结果。摘要现在会列出未完成格子的原因。 |
| D-041 | 已实现（P1） | **冻结评估与反馈案例还原 checkpoint 的图协议**：从 checkpoint 的 data 配置起步，再叠加显式参数（显式 `0.0` 可覆盖原比例；显式协议会清掉遗留的 `mask_other_view`），并按 `(num_nodes, seed)` 重新注册非持久 buffer 的跨图错位置换（输出指纹）。结果记录实际协议、删边通道、错位指纹、显式覆盖项，以及有序节点/特征/编码图/正边划分的逐数组哈希；旧 checkpoint 缺元数据时列出"无法核对"的条件。反馈案例的 `before` 复用 `feedback_weights` 的缺省语义（无权重=1），并用模型前向用的同一邻接打分。 | 修复前 `evaluate.py` / `export_feedback_case.py` 从空 data 块重建扰动，删边比例与遮蔽协议全部丢失，`eval()` 也可能在错误的图上评分；未加权图还会导出 `before=0, after=1` 的伪变化。Stage 3 允许更换评估负样本，所以仍**只比数据目录，不要求整份 NPZ 哈希相等**。 |
| D-042 | 已实现（P1） | **审计拦住坏权重、聚合拦住不可比结果**：C06 检查权重一维、长度与有限性（NaN/Inf/`(E,1)` 都 FAIL，空数组合法）；A07 往返检查补上四类权重与 `target_splits`。`aggregate()` 先按"条件"分组（数据身份、split、协议、删边模式与比例、负采样方案、错位控制、删边通道），跨条件**不出合并均值**、`integrity.blocking=True` 并给出分组与未知字段；同条件的三种子仍照常给标准差。 | 修复前只核对 `weights.size`，NaN 权重能通过审计并污染所有归一化邻接；不同 seed/不同删边比例混在一张表也能得到 `blocking=False`，会被当成"同条件重复"。合法的多比例 Stage 4 仍可看图（按比例分点）或读 `conditions` 分组。 |
| D-043 | 已实现（M6 下游入口，取代 D-035 的"等待"状态） | **在 main 实现下游 DE 入口**（`src/cofi_gene/downstream.py` + `scripts/run_downstream_de.py`），输入 `[目标表示; 响应表示; ref_mean; 细胞系 one-hot]`（真实数据 261 维，宽度由数据算出）；主指标固定为**未见扰动目标的每目标 macro AP**，同时报目标×细胞系 AP（无阳性组记 0）、整体 AP 与阳性率；训练前一等公民是 **DE 频率基线**（训练目标的 `(细胞系 × 响应基因)` 频率、两条伪计数收缩、只用训练目标拟合）、**置零对照**（`--target-source zero` 训练+评估都置零）与**目标置换对照**（无不动点、跨细胞系一致、默认 3 次均值）。划分直接取 `dataset.json` 的 `target_splits` 并断言三组互斥；上游冻结，按验证集每目标 AP 选 epoch，测试集只评一次。 | 报告暴露的三个问题需要一个能把它们量出来的程序：频率基线强于所有神经表示（0.3239 vs 0.3171）、目标端与响应端角色不对称（+0.0225 vs −0.0260）、"是否真的用了目标表示"必须有置零/置换对照。与服务器 `codex/m6-downstream`（`8ff31f8`）**不同源**，历史 M6 表格仍需按该代码重跑才能对齐；本机无 PIE parquet，故本轮**没有真实下游数字**。 |

## 2026-12-05 新增决策（append-only；来源特异 B4–B7 与 M6 频率残差模式）

| 编号 | 状态 | 决策 | 理由 / 影响 |
| --- | --- | --- | --- |
| D-044 | 已实现（代码；本轮**未**运行测试/训练） | **B4–B7 的来源特异语义作为显式版本引入**：配置键 `model.implementation`，取值 `legacy`（默认、缺省）或 `source_specific_v2`。`v2` 下 B4/B7 用 `g` 门控得到 `M`，并输出 `Z_A=H_A+M`、`Z_B=H_B+M`；B5/B6 复用 `CrossGraphAttention` 且强制开启自身残差；两者都通过 `SourceReadout` 把 concat 线性投影按输入列拆成 `W_A`/`W_B`（`E_A=W_A Z_A+b/2`、`E_B=W_B Z_B+b/2`、导出 `E_A+E_B`），A 通道 BCE 监督 `E_A`、B 通道 BCE 监督 `E_B`。B6/B7 在 `v2` 下顺序为「编码→融合→来源读出打分→调权→重编码→再融合→最终监督/导出」，`alpha==0` 在额外编码前短路回基础模型路径。错位对照在融合后对该通道的来源输出做一次逆置换。 | 旧实现 B4/B7 把同一个融合张量放在 A/B 两个键下，B5/B6 投影成一个共享张量，配合无参点积头意味着 A、B 的打分函数完全相同，无法回答「本图边权调整是否用到了跨图信息」；同时旧 B6/B7 先调权后融合。新版本把这两点作为**独立的 checkpoint 语义**引入：旧 checkpoint 缺该键即按 `legacy` 重建，`state_dict` 不匹配时报错而不是 `strict=False` 掩盖。`v2` 的 B4 参数比 B3 多一个门控（参数数已写入 `metrics.json.model`），需在报告中说明。 |
| D-045 | 已实现（代码；本轮**未**运行） | **M6 下游增加可选 `--downstream-mode {plain_mlp,frequency_residual}`**（默认 `plain_mlp`）。残差模式下 `final_logit = prior_logit + residual_mlp(features)`：prior 由 `FrequencyBaseline` 的 `(细胞系 × 响应基因)` 计数（同一平滑公式）取 logit，训练行用 **按扰动目标分组、固定种子** 的 `min(5, 训练目标数)` 折外估计，验证/测试用全部训练目标的拟合；残差 MLP 最后一层零初始化，epoch 0 参与验证集模型选择；某细胞系在拟合折中无记录时显式回退到该折的总体阳性率。记录 `downstream_mode`、先验来源、平滑参数、折数、折种子、概率裁剪区间、最佳 epoch，以及同一评价行上相对频率基线的 macro AP 差。 | 频率基线（0.3231）高于所有冻结表示（B0 0.2949），需要能直接量出「冻结的目标表示在强频率基线上还提供多少信息」的入口；把它做成同一入口的模式而不是新脚本，并在 `--resume`/聚合/交付表里与 `plain_mlp` 分开。置零/目标置换对照只改残差分支的目标表示，先验始终由该行真实的细胞系与响应基因决定。 |
| D-046 | 已实现（代码 + 四个合成用例；**未**训练、未评估真实数据） | **新增验证集专用模式 `neighbor_frequency`**：`build_neighbor_reference(train_rows, dataset.X, smoothing=2.0)` 只吃训练行，每细胞系建 `positive_count/observed_count` 响应谱（未测 `NaN`，重复记录取均值），基线仍是 `FrequencyBaseline.fit`；`score_neighbor_rows(reference, val_rows, query_target_index=None, k=16, tau=4.0)` 用 B0 余弦 top-16（权重 `max(cos,0)**2`，不归一化）修正同一先验，`support=0` 精确返回 P，`query_target_index` 只换查询向量（用于 S，由 `permute_target_assignment` 生成）。CLI 走独立验证分派：不读 checkpoint、不进 `train_mlp`/矩阵、不评分 test，`--max-rows` 被拒绝，改由 pyarrow 批读在统计前丢弃非 train/val 目标；记录 `metric=macro_target_ap_val` + `test=None`，因此不会被 test-split `--resume` 或交付表复用。 | 先用最强的频率基线加一次「近邻修正」判断目标表示与响应谱之间有没有可利用关联，再决定要不要回到 MLP/上游重训。固定 K、tau、特征与种子而不在验证集上调参；把缺失与真阴性分开（`Y != 0` 会把二者混淆），避免把「没测过」算成阴性投票。本机无真实数据，故只报告合成用例与数值，不宣称任何 AP。 |
## 2026-12-08 新增决策（append-only；`selective_v3` + 训练预算开关 + 残差邻居特征）

方向依据：中期报告（`docs/MIDTERM_REPORT_2026-12-08.md` / `.tex`）的四条实测结论——
(1) 双图融合从未超过对应单图（B7 A 0.9593 / B 0.9619 vs B1 0.9612 / B2 0.9669）；
(2) 2 候选注意力在参数翻倍的情况下仍低 0.016–0.026；(3) Stage 5 有 17/24 格 best epoch 顶到
200 上限；(4) 下游主指标上频率基线强于所有冻结表示，但"先验 + 残差"与"检索先验"各自出现正收益。

| ID | 状态 | 决策 / 问题 | 理由 / 下一步 |
| --- | --- | --- | --- |
| D-047 | 已实现（代码 + 12 个合成用例；**未**在真实数据上训练） | **新增实现版本 `model.implementation=selective_v3`**：`source_specific_v2` 之上加两个**默认关闭**的开关。①`model.export_gate: true` → 下游导出不再是固定和 `E_A+E_B`，而是 `ViewSelectionReadout` 的逐基因带符号相对权重 `E_export=(1+s)⊙E_A+(1−s)⊙E_B`，`s=tanh(W_g[Z_A;Z_B]+b_g)` 零初始化（起点精确等于 v2 的和，`s=±1` 退化为单视图读出）；②`model.attention_candidates: bank` → B5/B6 的候选池 2→4（`own, cross, (h_A+h_B)/2, h_A−h_B`），只有 `mean`/`diff` 两套 K/V 投影是新参数。两个开关在两版旧实现下**直接报错**而不是被忽略；默认值时 `state_dict` 键、前向算术与 v2 **逐位相同**（`tests/test_selective_v3.py` 对 B4–B7 逐模型验证，另有端到端同种子 loss/test 相等用例）。 | 中期证据显示"固定 1:1 加权"在单图更强时必然有损，而 2 候选 softmax 只有一个自由度；因此把改动限制在**选择**上（逐基因选视图、逐基因选候选），不引入新模型编号、不加图、不加宽隐层。零初始化的门控在 `optim.export_loss_weight=0` 时没有梯度，因此导出向量默认与 v2 完全一致——这是"只增不改"的判据。**v3 的数字与 v2/legacy 不可混用**，必须重训才能比较。 |
| D-048 | 已实现（代码 + 6 个用例） | **训练预算与记录**：`optim.lr_schedule ∈ {none, cosine}`（默认 `none`＝历史常量 lr；`cosine` 在 `optim.epochs` 内退火到 0，`scheduled_lr` 为纯函数）、`optim.export_loss_weight`（默认 0；>0 时在训练 loss 中加入"导出向量对**训练**边两通道的 BCE"，这是导出门控唯一的梯度来源，且不接触 val/test 边）、`optim.record_budget`（默认 false；开启时 `metrics.json` 写 `budget` 块：`epochs_used / best_epoch / saturated / final_lr / lr_schedule / export_loss_weight`）。三者都不进 `DEFAULTS`；`budget` 块只在显式开启（或 schedule≠none、或 export_loss_weight>0）时出现，历史 `metrics.json` 的键集不变。 | `Stage 5` 有 17/24 格最佳 epoch 落在 200 上限，"机制更差"与"预算不够"在表里无法区分；`saturated` 就是给报告用的那个标志。CLI：`--lr-schedule`、`--export-loss-weight`、`--record-budget`。**幂等性**：`schedule=none` 且权重为 0 时不写 lr、不写 budget 块，训练算术与旧版一致（同种子 loss 逐位相等）。 |
| D-049 | 已实现（代码 + 5 个用例；真实数据未跑） | **M6 残差模式支持把检索先验做成输入列**：`--downstream-mode frequency_residual --residual-features neighbor`，在 `[e_target; e_response; ref_mean; context]` 之后追加 `[p, n, n−p, supported]` 四列（`neighbor_prior_features`）。`p/n` 复用 `build_neighbor_reference` + `score_neighbor_rows`（k=16、τ=4、与 `neighbor_frequency` 同一实现）；**训练行一律折外**（按扰动目标分组、`--prior-folds/--prior-fold-seed`，与频率先验同一折），验证/测试用全训练库；未测邻居保持 `n=p` 且 `supported=0`，绝不写 NaN。`--resume` 的身份里包含 `k/tau/smoothing/折数/折种子`，换参数不会复用旧格子。 | 中期出现两个互不重叠的正收益：残差 `+0.0067`、检索 `+0.0324`（验证集），二者共用同一特征空间却从未合并。把检索信号放进残差头（而不是替换先验）可以在"频率基线之上加了多少"这个统一口径里回答。`extra_features=None` 时 `design_matrix`/`train_mlp`/`score_rows` 的宽度与算术完全不变（有 `array_equal` 用例）。 |
| D-050 | 已实现（代码 + 8 个用例；**未**在真实数据上跑） | **邻居特征的 S 型对照**：`neighbor_prior_features(..., query_target_index=...)` 允许把**检索查询**换成 `permute_target_assignment(rows, 全 True, seed)` 的无不动点置换；`score_neighbor_rows(..., allow_overlap=False)` 新增该开关（默认仍拒绝自检索，只有 S 对照传 `True`，因为 derangement 可能撞到**另一个**库内目标——那正是要破坏的信息，且不动点被置换本身排除）。CLI `--residual-neighbor-swap`（配 `--residual-features neighbor`），run 名后缀 `_nbrswap`，`resume_identity` 与 `payload.residual_features` 记 `kind=neighbor_prior_swapped` + `swap_seed`。 | 12-09 试跑里 `+0.0193~+0.0226` 的增益来自**用真实目标特征检索**；原来的"目标置换"对照只换 MLP 的目标 embedding，邻居列仍带真实目标信息，所以置换后仍有 0.3325/0.3399 > 先验 —— 那条最强结论需要一个只打乱检索的对照才能写。S 与真实值必须拉开，否则结论撤回。 |
| D-051 | 已实现（代码 + 6 个用例；真实数据待跑） | **期末交付链路的三个补口**：①`run_robustness.py` 新增 `--model-implementation` / `--lr-schedule` / `--record-budget`（非 legacy 时要求 `--models` 全在 B4–B7，run 名加 `_v2`/`_v3`，summary 记录实现与预算）；②`run_experiments.py` 新增 `--lr-schedule` / `--record-budget`（只有显式给出才进 `resume_identity`，旧目录仍可 `--resume`）；③新增 `scripts/merge_robustness_summaries.py`，把按种子分次产出的 `summary_seed*.json` 合并成 Format A 的均值（含 `std`/`n`/`missing`，并对数据集哈希、实现版本、遮蔽协议、预算做一致性拒绝）。 | 中期报告要求"单一实现版本 × 3 种子"，但 `run_robustness` 原来只能跑 legacy；三种子曲线原来只能画单种子（`make_figures` 只读 Format A）；`run_experiments` 无法把余弦预算传下去 → 上游与 12-09 试跑口径不一致。三处都是**执行层缺口**，不是新模型。 |


# 决策记录（append-only，改变决定时新增而不是悄悄覆盖）


| ID | 状态 | 决策 / 问题 | 理由 / 下一步 |
| --- | --- | --- | --- |
| D-001 | 已锁定 | 只做 B0–B7；不加第三图/大型模型 | 与原 `AGENTS.md` 一致 |
| D-002 | 已锁定 | 两张 STRING 证据通道：experimental、co-expression | 同一个 STRING 数据库的两个视图 |
| D-003 | 已锁定 | 主要指标：上游 LP AUPRC，下游 unseen-target DE AUPRC | 防止偏离研究问题 |
| D-004 | 已锁定 | 下游分组键为扰动目标基因，跨细胞系同一目标不能跨 split | 避免泄漏 |
| D-005 | 待定 | STRING 版本、species、threshold、重合边遮蔽协议 | 两人确认后固化 |
| D-006 | 待定 | gene_text 3072→128 的统一变换（如仅拟合公开先验的 PCA） | 避免 B0 与 GCN 输入不公平 |
| D-007 | 待定 | DE 标签：例如 p_adj < 0.05，是否考虑 log2FC | 所有模型一套规则，记录阳性率 |
| D-008 | 待定 | 数据 hash / manifest 格式、文件存放约定 | 实验复现要求；实现见 `docs/DATA_CONTRACT.md` 第 4 节，格式仍需确认 |
| D-009 | 待确认 | STRING 蛋白 → 基因符号的归一化与冲突策略（实现：大写、去 Ensembl 版本号、同一符号保留字典序最小 protein id） | 影响最终节点数；需生物学方向确认无歧义 |
| D-010 | 待确认 | 同一基因对在通道内重复出现时的分数合并（实现：取最大值） | 取均值/最大值会改变边权分布 |
| D-011 | 待确认 | 边权是否归一化（实现：`none` 保留 STRING 0–1000；可选 `minmax`） | 直接影响 GCN 消息幅度与收敛 |
| D-012 | 待确认 | `gene_text` 3072→128 的压缩方式（实现：固定符号的 SVD/PCA，默认不做 z-score） | B0 与 GCN 输入必须公平；若改方法需重跑全部模型 |
| D-013 | 已实现（可复议） | 上游不引入 PyG，用 `torch.sparse` 实现两层 GCN | 避免 RTX 5090 上 PyG/CUDA wheel 兼容风险；数学与 GCN 定义一致 |
| D-014 | 待确认 | DE 标签规则最终形式（实现：`p_adj < 0.05`，`min_abs_log2fc` 默认关闭） | 决定下游阳性率与 AUPRC 基线 |
| D-015 | 待确认 | 负样本比例与是否跨 epoch 重采样（实现：每个 split 1:1，构建时固定，所有模型共用） | 影响 AUPRC 可比性；固定可保证公平 |
| D-016 | 待确认 | 是否启用"双视图均遮蔽"口径（实现默认 `mask_other_view: false`） | M5 鲁棒性实验前必须定口径 |
| D-017 | 待确认 | 特征降维在哪个基因集上拟合（实现在最终节点集上拟合） | 若在全库拟合，节点集变化时需重建 |
| D-018 | 待确认 | 上游训练预算（`_base.yaml` 的 lr/epochs/early-stop 为占位值） | M3 固定预算后才能比较 B0–B7 |
| D-019 | 待确认（按 Week 3 执行指令实现） | B4 门控形式：`g = sigmoid(Linear([H_A;H_B]))`（单层，无隐藏层），`H = g⊙H_A+(1-g)⊙H_B`，只输出**一个**融合向量 | 换公式需重跑 B4/B7；依据见 `docs/WEEK3_IMPLEMENTATION_REPORT.md` §5、§14 |
| D-020 | 待确认（按 Week 3 执行指令实现） | B5 注意力形式：4 头 × 32 维、每基因 2 个候选 token（自身图 + 另一图）、来源特异 Q/K/V、双向对称、**残差默认关闭**（`attention_residual` 可开）、`attention_dropout` 跟随 `model.dropout` | 换形式/头数/残差开关需重跑 B5/B6；依据见 `docs/WEEK3_IMPLEMENTATION_REPORT.md` §6、§14 |
| D-021 | 待确认（实现已固定） | B4/B5 的上游监督：每个通道各自的 edge head + 各自 BCE，**打分对象是最终 `[N,128]` 嵌入**（B4 的门控输出 / B5 的 `[Z_A;Z_B]` 投影） | 若改为直接给 `Z_A/Z_B` 打分，`[Z_A;Z_B]→128` 投影在训练中无梯度（下游会用到未训练的随机投影），必须先解决 |
