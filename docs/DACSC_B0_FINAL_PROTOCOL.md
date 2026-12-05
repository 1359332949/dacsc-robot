# B0基础桥接实验：设计冻结，尚未训练

2026-12-05。本轮仅完成数据v2、增强、原生缓存反传与5案例无更新预检。
本协议冻结科学设计与预算；实际训练入口源码、完整随机磁带/缓存和运行manifest还须在首个优化器更新前封存。
不把这份设计文件称为“训练已启动”。不自动执行Stage1B、Stage2或Blind。

## 数据与范围

只用libero_spatial原10源任务init0，214帧，帧数15/19/32/15/22/32/22/19/17/21；不增加初态。
v2 manifest SHA256：`c59f41b5d4e8e46af1f1ab39440e228852cfd7f58068f08246862ac6dfb801a1`。
v2数据审计SHA256：`ec7eda45a839bd7d77d65ca966e42c18db1d765bc576721043a4ded0bd43f4a6`。
原生camera曝光返回RGB时，独立GL上下文按相同场景/相机投影分割；不改原生renderer的framebuffer、不调用sim.forward。
逐曝光检查原RGB、积分/派生状态、render flags和已记录Python/NumPy/Torch RNG保持；RGB/mask方向与输入逐帧核验。
不把这称为所有隐藏状态/所有RNG或整条动态轨迹的安全证明。

与旧214输入206帧逐位相同，8帧不同，全部来自task7后段，包含本体与图像差异，不是纯1-LSB。
当前无旁路原生重复本身也在task7发生后段比特差异，因此不从历史差异推断旁路原因，也不宣称旧整条物理历史已恢复。
旧214为已反复使用的源保持诊断，其中206与本训练输入直接重合；不是独立未见状态集。
所有v2帧保留，不按与旧缓存相等率或结局筛帧。曝露状态/采样时间/轨迹长度等元数据不得成为桥接器输入或训练权重。

## 架构与原生路径

固定`PostConnectorBridge(960,256,heads=4,expansion=2)`，1,087,809参数，双目共享权重、各64tokens独立处理。
单层256D注意力、FFN512、token/通道软门，up零初始化；不硬锁旧V、不引入语言/状态新分支或源指纹。
冻结原SmolVLA-450M参数与buffers；原生BF16 H50/E1/Euler10。
输入沿固定actor/native _prepare_batch归一化路径；CPU缓存先按该原生入口迁移设备，不手写或跳过状态归一化。
冻结视觉输出缓存且detach；post_action_tape每状态encoder0/connector0/cached_embed2/prefill1/flow10。
教师、学生同帧/指令/本体/显式z0；完整10步Euler积分，无随机t喂初始高斯的单步代理。
归一化终点前7维、50步用于动作蒸馏，不对25个padding通道造监督；验收仍用原生clip后实际命令。

初始化：source seed0序列化文件，SHA256 `eb682d275fe110077a2070b47cb7b43af0fbdfb0ff7fab9f94cd6b2f8f3eefe0`。
压力副本仅用于预检，绝不当训练初始化、检查点或候选。

## 教材与随机磁带

训练生成器固定fourier/stripes/checker/gradient/fractal/wood；每12案例块含每生成器×hard/shade_mix各一次，块内私有seed洗牌。
hard与shade_mix各50%；双目同生成器/配方、具体参数独立。4px背景侧羽化，fg内alpha=0，前景uint8像素逐位不变。
shade_mix的源RGB明暗代理与混合是2D近似，不保证3D阴影/反射不变；背景温和色温/增益不作用前景。
无测试贴图、彩虹环或源图像坐标形变。全前景视角精确透传，不静默丢弃。
source帧序列为task/index规范顺序；每epoch由private numpy seed0的连续permutation产生，不使用未固定的全局shuffle。
训练draw index d：纹理参数seed=100000000+2d+view，噪声private CPU torch seed=200000000+d。
生成器/配方由独立seed104729的12格平衡计划决定，视角参数不改变共同家族/配方。
全部具体BackgroundSpec、顺序、z0、teacher目标与cache输入绑定摘要在首更新前封存；apply不重复抽RNG。

## 损失、权重和预算

F：两视角post均匀relative MSE平均，各除本帧teacher特征总体方差+1e-6。均值而非61,440项求和。
A：完整Euler终点实际7维归一化动作MSE，均匀平均50步。
L = F_BG + lambda_A A_BG + F_Clean + lambda_A A_Clean；每draw均做Clean保持，无额外DACSC项/显著图加权/测试期校准。
source-only五案例梯度规则给出并固定 `lambda_A=0.10331801156527444`；Clean乘子1。
来源为零初始化五例median(||grad F||/||grad A||)，不是看贴图成绩调参；不随训练过程自适应。
这是量级定标，不保证梯度永远平衡或方向不冲突，软Clean损失也不是精确恒等证明。

30epochs×214源帧draw=6420个更新，microbatch1、无跨draw梯度累积。
每draw一个物理源样本，学生见BG一次、Clean一次，各含双目；计6420源帧draw、12840学生观测条件，而非12840个独立物理状态。
BG/Clean可依次前后向，梯度相加后只opt.step一次。
AdamW lr1e-3, betas(.9,.999), eps1e-8, weight_decay.01；全局grad norm clip1.0。
CosineAnnealingLR按更新step，T_max6420、eta_min0；不因中途已知风格成绩改学习率、轮数或权重。
只评最终第30轮；中间checkpoint用于故障恢复，不按验收分数择优。

预检缓存常规前后向中位3.40064秒/步，allocated峰值2248.66MiB、reserved峰值3186MiB。
6420步纯前后向约6.06小时；这是五个固定未训练压力案例的估计，排除teacher/视觉缓存预计算、外部I/O、优化器、报告等成本，不承诺总耗时。
不以该无更新profile声称真实推理延迟或训练后性能。

## 常开验收与诊断（均在训练前固定）

Frozen与最终B0同输入、同private seed0 z0，BF16 H50/E1/Euler10，不启外门控/EMA/Stage2，float64指标。

1. 旧Clean214源保持：首步XYZ平均漂移≤.015；报告rotation/gripper、P95/最大、全50步和逐位保持数。不是未见状态安全证据。
2. 原锁定32个Clean物理挪碗对（9任务，缺task5）：全部响应非零，中位XYZ余弦>.98、最小≥.90，中位幅度[.90,1.10]。
3. table/scene64个物理挪碗对：全部响应非零，中位余弦>.85，中位幅度[.75,1.25]；分别报告两风格和尾部。
4. 已知源贴图20对：XYZ恢复的10000次任务聚类bootstrap95%CI下界>0，rotation点恢复≥0；seed20261205。训练未用、项目已多次评测的风格，不称新盲测。
5. 程序背景：v2各task第0帧×6训练生成器×2配方=120个留出种子案例；×2留出生成器voronoi/weave×2配方=40个留出生成器案例。
   参数seed=800000000+1000*task+100*generator_index+10*recipe_index+view，两组分开统计，均用源帧，不称未见物理状态。
   各组XYZ点恢复>0、rotation点恢复≥0，并完整报告CI/家族/配方，不根据该组结果回改训练。
   “程序好、MuJoCo差”仅支持优先查覆盖/分布差异等候选原因，不能一刀完成因果归因。

全部门过才讨论下一Stage1B协议；失败如实保留，不回看贴图调参、加训练或扩新初态。
Stage1B两臂同架构、相同源输入/曝光/RNG/基础目标与初始化，只加一个明确的DACSC项；需要物理训练支持时两臂都曝光同一新支持集且不重叠旧32评测对。
B0失败不证明冻结主干不可能或LoRA必要；本轮未进行Stage1B/Stage2/闭环或盲测。
