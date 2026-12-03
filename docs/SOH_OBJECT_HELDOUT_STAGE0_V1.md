# Object init10..19准入：历史代码溯源确认重叠，未启动300局

决策：先选择Object作为候选，执行阶段0；发现历史重叠后停止。当前不批准Object完整10任务init10..19作为项目未访问初态，也不自动换任务、换编号或改成别的套件。原唯一权重b4fe1ac8保持不变。

## 执行状态

| 项目 | 结果 |
|---|---|
| SOH权重b4fe1ac8 | 哈希PASS |
| 既有Object init0 LOTO校准包ebc105cb | 哈希PASS，未重拟合 |
| 既有Object深层门控7581fee5 | 哈希PASS，未重拟合 |
| 原动作子空间77cd5001 | 哈希PASS |
| 历史JSON | 扫描并独立重校验8592份 |
| Object10任务×init10..19官方状态向量 | 保存并独立重校验100份指纹；仅CPU读取 |
| 候选条件 | Clean50+Sensor100，各家族20；不可执行 |
| 原生协议 | H50/E1/Euler10、BF16/CPU、K1/EMA0；Object原生max_steps280 |
| 历史零重叠 | **FAIL：旧Object任务0实际使用过11、12、15、16、19** |
| Preflight/渲染/策略调用/闭环 | **未启动；新增0/300局** |

Object先前已有开发结果被查看过，不能称为完全未访问的套件。这里只讨论项目开发过程留出的新初态，且允许既有Object init0 Clean校准；不宣称零目标数据，也不宣称底座预训练从未见过。

## 为什么第一次字段扫描没看出来

旧结果常缺suite、task和BDDL哈希。因此，仅凭JSON里有没有libero_object字符串无法完成历史审计。第一次直接任务名/资产扫描只发现Object init0..9，却留下274条范围内未归属字段，阶段0已经按fail-closed原则停止；这个结果保存在overlap_audit.json，未重写。

后续新增了精确历史代码溯源：结果中的script_sha256 → Git中同字节代码 → AST任务选择器 → 结果记录的matrix_sha256 → 矩阵任务与初态文件。

## 一条足以拒绝入场的证据链

历史结果：docs/data/salt20_clean.json。

1. 结果记录的执行代码SHA256为7ff5f3bf9fe96620d03471e8cba97eb51c8fc192df27c5be429188e90ac53669。
2. Git中找到完全匹配的代码；不是推测默认参数。任务选择器在第367行明确写为：

```python
task = next(b for b in matrix["base_tasks"] if b["suite"] == "libero_object")
```

3. 该结果记录的矩阵SHA256为d51806a933d82ac5d78e7e9ab310cbe7a888fa6ef49ceace0438df95052db205，与保留的原矩阵完全一致。
4. 矩阵中被选中的任务是Object任务0：pick_up_the_alphabet_soup_and_place_it_in_the_basket。
5. 矩阵记录的官方初态文件SHA256为b9023e5546b239cacb2aaa3c76df3b73c3de6f97500fea5e27a0db9827002a19，与当前Object任务0文件完全一致。
6. 结果中init11、12、15、16、19都有实际步数和动作序列哈希，属于已执行记录。

因此，跨底座换到SmolVLA不会让这些初态重新成为项目未访问条件。历史文件名salt20不被解释为复现外部论文；这里只核对本项目旧记录的身份。

## 进一步溯源结果

从Git提取18个与旧记录script_sha256精确匹配的版本，用AST区分硬编码套件与参数化套件。旧源代码只作为数据解析，未执行。

本次把第一次Object扫描的274条范围内未归属字段中的184条归属到上述Object旧版本，剩90条保留为未解决记录。该数字与上次Spatial扫描的203条不是同一统计口径：本次不凭文件名把记录排除为外套件。字段数含重复方法和声明，不是独立episode数。

旧fit_ids中还存在18，列在legacy_resolution.json的source_fit_fields。其capture manifest哈希保留，但原capture内容未在这里恢复，因此不把源内容身份不全的字段充当新的独立物理执行证明。拒绝准入只依赖已核实的五个实际运行重叠。

独立审计重新核验全部历史文件、100份候选状态向量、精确代码选择器、矩阵、初态文件及原记录JSON指针，independent_audit.status=PASS；这表示“停止有证据”，不表示实验获准。stage0_summary.audit_status=FAIL，audit_sha256绑定补充溯源结果legacy_resolution.json。

## 后续决策

方案1的这份完整清单不能执行。方案2（Spatial排除Task3的9任务）作为下一候选更值得核查，但不能仅凭旧summary中的显式task_id列表就宣布干净：仍需把残余旧记录按任务和源拟合归属核清，再生成并锁定135对/270局的独立manifest。当前没有切换到方案2闭环，也没有产生任何新的测试成绩。

若恢复不了必要的历史来源，应明确调整验证设计或采用另立的新初始化协议；不能把未知当作未访问。以上变化都必须发生在新条件的策略评测之前。

## 方案2当前的具体阻塞点

额外完成了九任务方案的只读准入准备检查，结果记录在spatial9_readiness_review.json。它不是获准运行的135对manifest，也不声称发现这9任务的实际重叠。

一个具体例子是docs/data/closed_loop_paired_smoke.json：它有source-fit字段18（属于拟议新初态范围），但没有任务标识；记录的runner SHA33911bc0未在本次Git版本索引中恢复，独立source capture manifest SHA c78729ac的原件也未找到。目标矩阵d51806a9虽然限制候选目标任务，不能独立证明另一个source capture的任务身份。该文件实际目标运行索引是5，不能把source-fit字段误报成目标初态18已经闭环执行。

因此，现阶段只能说显式记录中其余9任务主要使用小号初态，不能把信息缺失直接升级为“init4..49全部干净”。本次没有自动切换到九任务闭环。需要补齐capture或来源证据，或明确修订准入协议，再继续。

进一步只读搜索了2026-11-24保留的完整源码ZIP和历史证据TAR（合计约99MiB），检查828个JSON/Python成员，仍未恢复c78729ac capture manifest或33911bc0 runner。归档哈希和搜索范围保存在archive_search_receipt.json；这不是声称所有可能备份都不存在。没有执行归档中的脚本或读取图像/特征数值。
