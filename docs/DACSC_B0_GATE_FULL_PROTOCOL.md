# gate-lr .1完整810步验证：条件续训预注册

2026-12-05。用户在108步源诊断后明确授权续跑并执行原定源门。本轮为依据已见源探针选择候选后的完整验证，不追溯改写旧B0或108步预注册；不能宣称候选在开发中从未选型。

## 唯一变化与预算

唯一干预仍为token_gate.weight/bias lr倍率.1（含该组AdamW衰减步幅变化）。其余结构、sigmoid、bias=True、零初始化、B8、数据v2、214帧、封存6420draw/noise/Spec/教师、四项损失权重、AdamW及Clip/Cosine与已审计实验一致。没有自然纹理、table-only、新初态、LoRA或TTA更新。

从已完成low_gate/step108.pt恢复bridge、两个AdamW参数组及矩、Cosine状态和CPU/CUDA RNG，续跑第109..810步；总810更新、30epoch、6420draw，其中856draw/108更新为旧短诊断的不可变前缀，新执行702更新/5564draw。T_max810不得重启/改为702，学习率不得重置。load checkpoint到CPU再由optimizer恢复状态到对应设备，noncapturable Adam step标量保持CPU以匹配原执行。

封存prefix检查点/完整108行日志SHA、前缀配对数据审计、既有Control历史重放逐位等价记录。对每个后续batch预生成draw-index/data SHA计划；训练逐条验，最终展开必须为0..6419。前缀日志保留原字节，续训日志单列，同时完整轨迹日志为前缀+续训。

原短诊断仅保存step0/27/54/108，未保存step81；不能伪造epoch3检查点。新阶段每epoch5..30保存检查点及每25步/latest恢复文件，最终仅step810/epoch30准入，所有中途都不是候选选优依据。

## 开始前恢复检查

权重hash与旧108探针、检查点SHA/manifest、参数/buffer、optimizer每参数矩和step=108、scheduler.last_epoch=108/T_max810、两个当前lr和RNG均验证。单元测试验证序列化恢复后的下一更新与不中断轨迹一致及错误日程拒绝。旧Control 27/54/108对历史B8 epoch1/2/4已逐位一致；不重启用户已停的B1。

## 最终验证

训练结束只测最终epoch30，B1原生BF16 H50/E1/Euler10、private seed0噪声、always-on，同原527个源输入及固定10000次任务聚类bootstrap seed20261205。完整沿用旧B0源验收代码和门槛：Clean214 XYZ均值≤.015；Clean32响应非零、中位cos>.98、最小≥.90、中位幅度[.9,1.1]；Shift64非零、中位cos>.85、幅度[.75,1.25]；已知贴图20 XYZ CI下界>0且旋转点恢复≥0；程序留出种子120/新生成器40各XYZ>0、旋转≥0。无论结果如何全部报告。

新Frozen与Treatment同期重新预测；历史Control使用已审计原B0最终527条动作，先逐条验证输入语义hash、动作文件SHA与新Frozen逐位一致，明确标为缓存对照，不称新跑同期第三臂。相同函数输出原门，另报告Treatment−Control的源误差/恢复配对差异，不能用新增指标回改原门。

最终额外复测同10个固定训练源条件，含task1/task5和完整四项梯度，用于检验“离群能否回来”的假设；这是源诊断，不是新物理状态/几何真值。此探针不作择优或调参。

## 边界与停止

几个固定批次的梯度快照不证明动作监督在全轨迹“刚刚接管”，也不证明task5存在某个已识别决策分界面、up.bias独自造成其误差。Clean/BG门值分化是这些源条件上的描述，不是Clean安全证书。

训练/评测失败即停并留证据，故障恢复仅显式resume同一轨迹，不自动改lr/数据/轮数。禁止Dev50/Blind、新闭环或自动Stage1B。通过源门也只取得后续方法对照资格，未证明闭环/TTA成功；后续DACSC项须另外明确公式/配对条件再实施。
