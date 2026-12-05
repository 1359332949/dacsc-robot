# B0训练前无更新预检与基础目标

2026-12-05，先封存再取读数。只运行5个源案例的前后向，不创建优化器、不启动训练，不访问已知贴图成绩/Dev50/Blind。
新v2原10任务init0通过DATA_READY后，取task0..4各第0帧；均为源训练样本，不是独立验证状态。

## 增强

训练生成器固定fourier/stripes/checker/gradient/fractal/wood；留出生成器voronoi/weave。
每12案例块，6生成器×hard/shade_mix各一次，块内固定种子洗牌；双目同生成器/配方，具体参数独立。
hard在背景侧4px外替换；shade_mix保留25%–60%源RGB并用源RGB亮度代理的低频场调制新纹理。
shade_mix只是2D外观近似，不保证真实3D接触阴影、反射或边界完全保留，不称堵死抠图捷径。
两配方背景侧羽化，fg内部alpha恒0，前景uint8像素逐位不变。温和增益/色温仅作用背景，不称全图光照增强。
全前景视角精确透传；零强度恒等；全部参数对象序列化可重建，apply不再抽RNG。
留出种子（同6生成器）与留出生成器（2种）分开统计；它们仍基于源帧，不叫未见物理状态。

## 原生训练图

独立post_action_tape：原生预处理不变，冻结SigLIP/Connector的post值缓存后detach；只在桥接器及后续冻结VLM/Flow中保留必要反传。
每次cached调用必须encoder=0/connector=0/cached_embed=2/prefill=1/flow=10；输入/图像/噪声hash绑定缓存。
原生完整50×32终点latent、50×7解归一化动作须与无桥接、零桥接的缓存路径逐位相等；不存在L0人为造叶。
噪声使用显式private CPU generator，各案例seed=31000000+task，teacher/student同一z0，完整原生10步积分。
动作训练仅取实际7维归一化终点，不约束padding25维；评测仍使用原生clip后命令，不能把训练归一化距离当物理米/弧度。

## 目标与源数据定标规则

F = 两视角均匀relative MSE的平均；每视角除teacher post的总体方差+1e-6。
A = 原生归一化Euler终点前7维、全部50步的mean squared error。
损失是mean，不是61,440项求和；不能由维数断言梯度占优。
基础目标：F_BG + lambda_A A_BG + [F_Clean + lambda_A A_Clean]，Clean权重固定1。
lambda_A只由5个零初始化源案例的median(||grad F_BG||/||grad A_BG||)决定，允许范围[1e-3,1e3]。
若任一梯度为0/非finite或lambda超范围，预检STOP，不悄悄截断，也不看贴图恢复率选权重。
这只是源数据梯度量级定标，不保证全训练过程平衡/最优。记录F与A的梯度cos，量级相近也可能方向冲突。

## 五案例与两种固定状态

案例配方预定：(task0,fourier,hard),(task1,fractal,shade_mix),(task2,stripes,hard),(task3,wood,shade_mix),(task4,checker,shade_mix)。
每视角seed=20261205+100*task+view。
初始模型从private seed0生成并序列化，up=0；所有训练前探针不更新它。
零初始化Clean损失/梯度应为0，这是身份初始化的正常结果，不称退化或据此设无限Clean权重。
另建固定压力副本，private seed20261205将up.weight初始化为std=.005（不是学习/优化更新），原初始模型不变。
5案例分别报告零初始化和压力副本的F/A/Clean范数、梯度范数、F–A以及BG–Clean梯度夹角。

计时另跑压力副本的常规缓存训练步：BG前后向、Clean前后向、梯度相加，不opt.step。
报告5步峰值allocated/reserved、同步计时；三项梯度诊断的额外多次反传不冒充常规单步时间。
不包含一次性视觉缓存/teacher标签预计算、I/O、优化器等成本；完整训练时间只作估计并列出这些排除项。
不存在已训练模型/候选选择，也不把压力副本称B0结果。
