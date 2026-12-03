# Spatial9固定方案配对确认：明确披露旧源拟合来源缺口

## 在任何新目标策略输出前确定的修订

原始“项目历史零执行、零源拟合曝光”的资格审计仍为FAIL，保留在runs/soh_spatial9_heldout_v1/及对应导出中，不改为PASS。当前历史目标执行记录能够排除在这九个目标任务之外，但54条旧源拟合字段仍缺足够来源证据。它们是重复字段，不是54个独立状态；其中c78729ac capture原件未恢复。

用户得知缺失材料后明确回复“可能丢了，你自己决定吧”。本轮采用披露局限的配对确认，不继续声称100%项目未访问盲测。这是评测主张和证据范围的修订，不是修复原历史证据，也不把未知算作已证明无重叠。

此前尚无本轮135对条件的策略输出、成功率或筛选结果；任务排除和条件表在评测前确定。唯一方法权重继续锁定b4fe1ac8；不评测其他SOH变体，不按结果换权重、阈值、种子、初态或任务。

## 固定条件与方法

- Suite:libero_spatial；任务0、1、2、4、5、6、7、8、9。Task3因历史执行/拟合覆盖而不计分。
- Clean45对：九任务×init10..14；Sensor90对：九任务×五家族×两个初态。共135对、270局。
- 家族顺序motion_blur、gaussian_blur、zoom_blur、glass_blur、fog；init=10+(task_id+2*family_index+j)%10，j=0,1。每任务恰覆盖init10..19，每家族18对。
- 直接复用此前九任务候选条件表，不重新筛选状态。原官方物理状态向量90份哈希保存并校验；语言严格来自原base任务。
- Frozen vs唯一b4fe1ac8 SOH v2，policy seed0，原生BF16、NumPy像素CPU缩放、随后按原生路径将观察张量与状态归一化置于CUDA、H50/E1/Euler10、max220、warmup10、EGL/env.noise0、K1、ema_beta0。
- 原十任务init0 LOTO参考仍完整保留，包括Task3作为源参考数据；不因评测九任务而重拟合。
- 原Source Gate b046038c、Spatial校准e5737294、子空间77cd5001固定。Native SmolVLA revision6721902b，原生参数哈希2910e8f4固定。
- 四worker，case_index偶数Frozen先执行，奇数SOH先执行。逐对原子落盘；中断后两臂均未完成的pair重跑，不拼接不同参数/协议。

## 技术检查与访问记录

预检只用已访问Dev的task0Clean init2、Sensor init1，无新目标成绩筛选。确认NVIDIA RTX3090真实EGL、拒绝Mesa；forced reject动作位级等于Frozen，accept finite；每次原生调用计数encoder2/4、prefill1、Flow10；底座参数和SOH参数/缓冲区哈希及版本不变。核对原生NumPy像素CPU缩放、Torch观察/状态归一化CUDA路径，以及双目256x256图像。

正式运行每个replan记录并核验原生调用计数；每对核验起始物理状态、渲染状态、双目像素、Torch CPU/CUDA共同前缀RNG。沿用原物理+渲染状态完全相同时才允许的<=64像素/眼、<=1LSB缓存容差，所有事件落盘。无单眼扰动、无域标签驱动算法选择。

每臂首次policy输入前先写访问ledger，包含具体任务、初态、manifest哈希；失败/中断也保留访问痕迹，不能以后称未访问。旧审计和旧结果不修改。

## 固定统计与披露

完整135对完成后再一次性汇报Clean45、Sensor90、五子族各18及Total135。报告配对救回/误伤、净增、精确双侧binomtest/McNemar p、10000次任务聚类bootstrap95%CI（九任务，固定seed2026120101）、整局门控率及首帧/局中才触发的episode数。

没有p值或CI达标门槛；无论好坏保留全部结果。单种子、九任务和历史源拟合来源不完整均明确写入报告。Clean无discordance也不证明总体零误伤。

独立技术原始审计的PASS仅表示执行/资产/配对正确；summary必须同时显示historical_zero_exposure_audit_status=FAIL和zero_historical_exposure_claim=false，不能让技术PASS掩盖历史资格失败。

可支持的结论：同一冻结方案在预先指定的九任务初态上的同期配对表现。不能据此宣称完全未访问盲测、完整十任务Spatial主表或普遍安全保证。

## 执行源码快照绑定

服务器phase4_soh_clean5_eval.py与本地现行文件只差旧worker中的一条policy_seed日志标注；新运行不调用这个旧worker。保留服务器历史文件不变，将它的完整字节快照提交为scripts/runtime_snapshots/phase4_soh_clean5_eval_server_20261203.py，并在manifest.execution_source_bindings中绑定实际执行路径与Git快照。新流程使用的load_soh和manifest函数AST与本地现行文件相同。所有代码哈希在prepare时与提交回执逐一核对，防止“本地代码版本”与服务器实际文件混同。

## v2技术更正（未改变方法或目标条件）

v1在旧Dev的首个输入设备断言处停止，尚未调用新目标策略、没有访问ledger或pair输出。新增断言误把CPU像素预处理当作Torch张量必须CPU；原生roboeval._build_observation明确先用NumPy/CPU缩放，再.to(self.device)到CUDA，normalize_inputs按原生CUDA运行。

v2修正断言，逐像素比较CPU缩放结果与原生输入张量，并用hook记录实际状态归一化输入/输出设备。没有把任何推理操作搬到CPU或GPU，没有改变normalizer、权重、阈值、参考、执行步长或候选条件。v1失败清单和manifest保留。新目标闭环仍必须在v2技术预检通过、manifest公开锁定后启动。

## v3测量更正（SOH仍是同一v2权重）

v2旧Dev预检发现vision_model最外层hook会把cached_forward的缓存返回也算成视觉编码器计算。v3把计数hook移至vision.encoder本体，只统计真正的ViT计算；外壳的缓存返回不计为编码器计算。prefill和Flow计数位置不变。该修正不改变任何推理计算、权重、门控或条件。v2同样在新目标访问前停止。所有技术预检失败记录保留，方法版本仍为冻结的SOH v2 b4fe。
