# Spatial9配对确认运行状态

2026-12-03北京时间12:18启动正式4worker评测。方法仍是SOH v2 b4fe1ac8；v3仅指技术计数脚本版本。条件固定135对/270局，Clean45对、Sensor90对，各Sensor子族18对。

截至12:23的启动检查，3对已完整落盘，四worker正常。首批物理/渲染状态、双目像素、Torch CPU/CUDA共同前缀RNG、参数不变和实际encoder/prefill/Flow调用计数均通过，没有汇总中途胜率或根据结果改方案。

原生预检PASS：NumPy像素缩放CPU，随后原生观察张量/状态归一化在CUDA；拒绝分支动作位级等于Frozen；真正encoder本体2/4次、VLM prefill1次、Flow10次；底座及SOH参数/缓冲区不变；RTX3090NVIDIA EGL。

v1/v2的预检断言/计数器错误及0目标访问记录保留，最终manifest SHA为a57679e65aa0c33a29f3a20d232649b00cbbf17efdddb8cc0382d84c992022e8，封存和技术预检发布提交05bf75e，先于目标策略访问。

本轮是披露历史源拟合出处缺口的预注册配对确认，不称100%项目零历史曝光盲测。旧历史资格FAIL保留，技术原始审计PASS不能覆盖它。全部结果完成后一次性统计、独立审计并推送小包。

执行目录：/hy-tmp/patch-diag/runs/soh_spatial9_confirmation_v3。
有限收集器：scripts/collect_soh_spatial9_confirmation_v3_once.py。
运行期间保留manifest中锁定的执行源码和资产；新文档/结果输出不影响这些锁。
