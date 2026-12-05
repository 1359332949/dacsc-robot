# SOH 跨状态教师差分一致性：已完成，NO-GO

两臂30轮及1251次原生离线预测均已完成。训练/数据审计PASS，源域准入NO-GO。

最新结论见 [SOH_PAIR_ABLATION_V1_FINDINGS.md](SOH_PAIR_ABLATION_V1_FINDINGS.md)。以下保留此前预检与运行中快照，历史数据文件未修改。

## 已实现并执行

- 独立脚本直接读取并逐帧核验已封存214帧缓存；旧训练脚本和SOHModuleV2未修改。
- 同任务半段循环配对，共享序列化初始权重；两臂分别lambda0/.1。
- 每臂30轮、6420更新、12840次源帧曝光。显式保存两视角全部PerturbSpec张量。
- 原有feature/action/identity基项在两帧上对称平均；只新增跨状态误差差分项。
- 保留旧子空间与离轨Flow采样，不冒充真实执行动作或几何真值。

## 预检结果

- 6项配对/扰动/损失单测 PASS。
- 20次原生前缀输入对账 PASS；零初始化下，源任务0首帧的完整50×7原生动作逐位一致。
- lambda0时总损失和全部接口参数梯度等价检查 PASS，最大梯度绝对差5.5112e-7，在atol1e-6/rtol1e-5容差内。
- 前5步weighted-pair/base梯度范数比为约6.61%、14.05%、5.90%、5.37%、3.83%，全部有限。
- 独立重新前向计算i/j各自指纹，与主预检哈希完全一致，无复用串线。
  不把fps_i必须不等于fps_j当断言：相同数值允许，数据来源必须独立且可复算。
- 5项验收指标单测 PASS：恒等响应、共同偏差、塌缩计数、未定义教师响应、float64距离口径。

## 历史本地快照所记录的进度

Control与Treatment均已完整完成5轮；本快照正在第6轮第96步，累计1166/6420次更新。
前5轮的两臂实际扰动图、指纹、教师输出、noise/time输入流完全匹配。
每轮checkpoint与完整输入流证据保存在服务器，未放入小包。
这是读取时的进度快照；在线状态以服务器campaign_status.json为准。
实测两臂并行每轮约5分钟，全30轮约2.5小时，另加原生离线验收时间；不是完成承诺。

## 已执行完成的一次性工作流

run_soh_pair_campaign.py已完成以下流程，不是定时或重复任务：

1. 每轮比对输入流；不一致或训练异常即停止并保留错误。
2. 两臂完整30轮后，核对所有6420对训练记录及最终权重哈希。
3. 原生BF16 H50/E1/Euler10，Frozen/Control/Treatment三臂、外部门控强制常开。
4. 训练源帧Clean214、留种子通用扰动50、已知贴图20及受控位移Clean32/贴图64。
   额外参考输入复用，共417个输入、1251次完整原生预测；不是1251个闭环局。
5. 按预注册门槛输出PASS_SOURCE_SCREEN或NO_GO_SOURCE_SCREEN，均保留完整结果。
   不调lambda、不选中间checkpoint、不自动进入Dev/Blind/闭环。

服务器运行目录：`/hy-tmp/patch-diag/runs/soh_pair_ablation_v1/`

- 当前进度：`campaign_status.json`
- 训练：`control/`、`treatment/`
- 完成后的验收：`evaluation/summary.json`
- 完成后的紧凑报告：`delivery/REPORT.md`

后两项在历史快照时尚未生成，现已完成并归档到本地final/。不能从训练loss或预检PASS推断差分项有效。

完整定量契约见SOH_PAIR_ABLATION_V1_PROTOCOL.md。
核心训练代码封存提交352629f；工作流代码封存提交92f4b7e。
训练manifest SHA256：84883a98b9597c1958a9b94af3239d19ae7e2de038bf8b22f7fe1d53f7e7d969。
