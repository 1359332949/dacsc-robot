# Spatial 留出初态验证：阶段0未获准，正式评测未启动

结论：指定的 init10..19不满足“本项目开发过程留出、历史零重叠”。程序已在阶段0停止。新增闭环0/300局；没有渲染新初态、没有调用策略、没有启动preflight。没有修改权重、阈值或另选初态。

| 检查项 | 结果 |
|---|---|
| 唯一SOH权重 b4fe1ac8 | 哈希PASS |
| Spatial校准包 e5737294 | 哈希PASS |
| 源域门控 source_gate.json b046038c | 哈希PASS |
| 原动作子空间77cd5001 | 哈希PASS |
| 历史初态零重叠 | **FAIL：存在已执行的重叠记录** |
| 10任务×init10..19官方状态向量指纹 | 已保存并独立复核全部100份；仅CPU读数和哈希 |
| 固定150对候选条件 | 数量/分配检查通过，但executable=false，不是获准运行的manifest |
| NVIDIA EGL及推理preflight | 未执行；不能标PASS |
| 正式闭环 | **0/300局** |

## 能独立复核的明确重叠

历史文件 docs/data/perturb_test_clean.json 中，records[4..8]分别是init11、12、15、16、19。每条有实际步数和动作序列哈希，属于已执行记录，不只是规划清单。历史文件SHA256：c797749945851c9c18d567444290737281d0212cc084f02e06989d29c631ef1c。

它的provenance绑定到Spatial Task3：

`pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate`

两项资产与当前Vanilla Spatial任务完全一致：

- BDDL SHA256：3d4ccf070c3d9883ae0676f2d888588f98c696ddad71b7694f47c379fc99ef36
- 初态文件SHA256：0627f5f5ce3ef23be546571012be8ef603d93bcb4032bc80feb34937ba580140

因此，虽然这些运行发生在早期CoRP阶段，仍不满足本轮“本项目开发过程未访问”的定义。更换模型不会改变过去访问过这些条件的事实。文件名里的target_test或locked_unused也不能推翻已有执行记录。

Task3另有经相同资产绑定的source-fit记录：init10、13、14、17曾出现在fit_ids中，例如docs/data/perturb_dev_first.json、perturb_dev_v2.json。这些不是本轮新留出的源状态。init18在旧记录中被列为source_validation_state_ids；这个角色声明本身不证明实际访问，因此单独记录，不冒充已闭环使用的证据。

## 扫描范围与限制

扫描服务器runs/和docs/data/下8592份历史JSON，内容解析错误0；436份AppleDouble元数据旁文件单独登记、不当作JSON。完整文件清单保留逐文件SHA256。

历史识别结合任务名、suite字段、BDDL哈希、初态文件哈希及上下文。这个步骤不能只搜索libero_spatial字符串：上面的旧文件没有suite字段，但资产哈希能可靠绑定任务。文件名推断和资产绑定在记录中明确区分。

另有203条目标编号范围内的字段记录无法可靠归属套件，按未解决记录保留，不据此声称无重叠。这些记录含重复字段，不能当203个独立样本。

原始审计的historical_spatial_init_indices是历史字段并集，包含执行记录、fit_ids和角色/清单声明，覆盖0..49；**不能据此宣称全部50个状态都实际执行过**。原始source_use是保守分类，含source_validation_state_ids角色字段；解释时使用history_field_summary.json中分开的executed_records、source_fit_fields、source_validation_role_declarations。确认拒绝入场只需上面5个明确的实际运行重叠，不依赖这些较弱记录。

## 独立验证

独立脚本audit_soh_spatial_heldout_stage0.py重新校验8592份历史文件哈希、所有紧凑证据JSON指针、四项资产和100份初态向量指纹，并直接核验上述资产绑定的实际执行记录。结果：

- admission_status=FAIL：候选初态不得入场；
- stage0_verification.status=PASS：独立验证确认这次停止有证据支持；
- stage0_summary.audit_status=FAIL，audit_sha256直接绑定overlap_audit.json；
- completed_pairs=0，completed_episodes=0。

没有生成正式实验manifest.json或胜率summary.json。candidate_conditions.json只是一份不可执行的150对候选表，保留原计划，防止以后悄悄换编号。

## 下一步边界

唯一权重仍锁定b4fe1ac8。继续正式评测之前，需要修订并重新锁定留出初态方案。应先按任务审查实际执行、source-fit和未解决记录；不能简单把整段编号换成20..29，也不能把这批条件改名后继续叫独立留出。如果官方状态不能提供所需的干净条件，则需另立可复现的新初始化协议，或明确把评测降为开发集重复验证。当前没有自动选择替代条件或启动后续评测。
