# 原生曝光同步源缓存v2：采集协议

2026-12-05。选择原10个libero_spatial源任务、init_index=0、seed0，不扩初态。
原生Frozen BF16 SmolVLA，H50/E1/Euler10，max220，按旧collect_frames每6步采样、每任务最多32帧，原生done/success即结束。
不把成功/失败/轨迹长度作为模型输入或筛选依据；不同任务帧数可能不同，如实列出，不人为延长或删掉失败源片段。
旧a30d47dc封存214输入保持只读，只作来源/相同观测核对及源Clean保持诊断，不称独立未见集。

## 曝光旁路

在原生MjSim.render(...,segmentation=False)返回RGB后，不调用sim.forward，不推进物理步骤：
保存原始RGB副本及曝光时积分/派生状态；分割在独立GL framebuffer内绘制，读取该曝光的data副本，不再触碰原生framebuffer。
辅助场景的几何/相机投影与原生场景逐位核对，独立Renderer的(objid,objtype)/top-down输出显式转回原生约定。
原生RGB返回值逐位不变、积分/派生状态、原render flags与Python/NumPy/Torch RNG均必须保持不变。
任一不相等即停止，不允许1-LSB容差、强制复制旧图“纠正”或静默降级。
两视角对称，每视角按geometry ID分割保护所有非floor/wall/table几何，不是任务目标检测器。
seg mask和RGB同曝光；不要求本体观测与相机曝光绝对同时，分别保存曝光事件/时间、派生位姿与策略取样状态。
合法的全前景/全背景视角保留并报告；若全前景无背景可扰动，增强应精确恒等，不通过丢帧制造更好教材。
保留事件序号和观察RGB匹配证据；同一RGB若对应不一致前景mask则判歧义停止。
mask坐标必须明确：原生观测坐标与actor180度旋转坐标均存，采样后验证actor输入与实际观测RGB的逐位对应。

## 预检、采集与接受

1. 4项fake-render属性单测通过。
2. task0/task7 init0原生对照和旁路前缀，各最多6个显式环境步；0..6每步输入、RGB、积分/派生状态、动作及RNG完全匹配。
3. 通过后4个独立进程按task%4采原10个源任务。每任务原子落盘，已有完整receipt仅核对后跳过，不覆盖旧缓存。
4. 模型参数/buffer/version始终不变；NVIDIA RTX3090 EGL，拒绝Mesa；无训练、Dev50、Blind或目标域试错。
5. 独立核对输入/分割/状态文件SHA、mask方向、源曝光RGB匹配、采样步/上限、所有预检和原主干不变证据，才标记DATA_READY。
   与旧214帧数/逐位相等率如实报告；不是强行改数据的目标，也不由相等率筛选训练帧。

## 存储/边界

每任务：batches.pt、model_static.npz、帧级RGB/seg/fg/积分及派生快照npz、原生动作/RNG trace和task receipt。
sim.get_state数组与所记录派生量不是“整个历史动态环境都可复原”的证明；不声称所有控制器/观测缓存历史已恢复。
v2首先提供配对RGB/seg及原生输入，受控几何训练支持集必须另立不重叠协议，不回灌旧32个评测位移对。
采集不是新闭环胜率实验，不输出成功率表或用源结局选择模型；不进入B0训练。

## 实现修订记录

原共享framebuffer实现通过task0前缀，但在task7 reset触发重复RGB严格不等；整批停止。
源码174942b和完整/部分采集文件已先逐文件备份、tar复验再保留到shared_context_attempt，不混入修订后的v2。
改用独立GL上下文是采集隔离修复，不放宽任何原生输入、动作或物理状态一致性标准，也不改源任务范围。
