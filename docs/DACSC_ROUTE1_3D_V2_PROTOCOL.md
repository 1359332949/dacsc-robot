# 执行指令：`dacsc_route1_3d_v2`（保留已封存 C0 与新模块，预注册 1-LSB 光栅读回门并完成双臂训练验收）

## 0. 继承与不变量契约

1. `6fa1170`（`dacsc_route1_3d_v1`）保持 `STOP_RENDER_GUARD` 原始记录封存，不覆盖其目录、日志或失败证据。
2. 新建修订运行 `dacsc_route1_3d_v2`，**直接复用并校验 `dacsc_route1_3d_v1` 已通过的资产哈希（不重选初态、不改算法、不改预算）**：
   - 复用已封存 C0 验证集 `docs/data/dacsc_route1_3d_v1/review/validation_seal.json`（SHA256: `46374174bfc62d9c5e2a47a5df39a766e0269fe6e28ac6821bcbef17b1315976`，10 任务合格验证基准、8 任务 29 对 `VALID` 位移分母）；
   - 复用已封存抽样日程 `docs/data/dacsc_route1_3d_v1/planned_draws.json`（6,420 draws / 810 updates，每族 1,070、每范围 2,140、每任务 642、保留原 `noise_seed`）；
   - 复用已通过 8 项单测的 `dacsc/dacsc_channel_bridge.py`、`dacsc/route1_priors.py` 与 `dacsc/post_bridge.py`，两臂模型定义、损失函数、`LAMBDA_ACTION = 0.10331801156527444`、优化器、学习率倍率与终局验收门槛保持 100% 不变。

---

## 1. 唯一工程修订：分离“0容差状态/几何恢复”与“1-LSB GPU 光栅读回抖动门”

`6fa1170` 已定位：在物理快照、分割掩码与 CPU 纹理字节完全不变时，RTX 3090 EGL 离屏光栅化在极少数帧存在 `1–5` 像素、`max_abs = 1` uint8 灰度级的硬件浮点舍入抖动。为在不放松任何真实状态守卫的前提下消除光栅化伪停机，在**源训练池（2,280 份）与 `init_val` 验证/几何 3D 渲染两端统一预注册以下确定性契约**：

1. **继续保持严格 0 容差逐位断言（任一违背立即停机）**：
   - 渲染及恢复前后 MuJoCo 物理与派生状态快照（`same_snapshot`）逐位相等；
   - Python / NumPy / Torch / CUDA RNG 摘要逐位相等；
   - 独立 GL 整数分割投影（`seg`，`256×256×2`）在 `clean`、`cb`、`changed`、`after` 之间 `np.array_equal` 逐位相等（0 像素容差）；
   - 材质绑定数组（`mat_texid`, `mat_rgba`, `mat_texrepeat`）及恢复后的全部 CPU `tex_data` 字节逐位相等（0 字节容差）；
   - 归档原生 `rgb_view{v}` 经真实 `actor._build_observation` 重建与归档 `batches.pt` 图像张量逐位相等（0 容差）。

2. **GPU 光栅化 RGB 重复/恢复读回有界门（替代原 `np.array_equal(cb, after)`）**：
   - 保留 `mjr_uploadTexture` 与渲染边界的 `mjr_finish()` 同步栅栏；
   - 对每个视角 `v in {0, 1}`，定义两幅同状态 Clean 渲染 `(A, B)`（含 `clean vs cb` 及 `cb vs after`）满足 `1-LSB 光栅一致门` 当且仅当：
     `max_abs_diff = max(|int16(A) - int16(B)|) <= 1` **且** `changed_pixels = sum(any(A != B, axis=-1)) <= 16`（占 `65,536` 像素的 `<= 0.0244%`）。
   - 超出 `max_abs_diff > 1` 或 `changed_pixels > 16` 视为真实恢复异常，立即停机并保存原始数组。
   - **诚实披露要求**：所有 `1 <= changed_pixels <= 16` 且 `max_abs_diff == 1` 的事件必须逐条记录至 `egl_1lsb_jitter_events.json`（含任务、帧、纹理族、范围、视角、像素坐标与前后 RGB 值），报告中如实披露发生次数，**不得将其表述为“RGB 逐位零差恢复”**。

3. **修正 `visible_effect[v]` 判定（防止 1-LSB 光栅微抖污染 `u` 先验与激活率分母）**：
   - 原 `route1_3d_render_fenced.py` 使用 `np.any(changed[v] != cb[v])`，若无可见墙面的腕相机发生 1 像素 `1-LSB` 光栅抖动，会被误标为 `visible_effect=True`。
   - 统一修正为：仅当扰动图相对 `cb` **超出上述 1-LSB 光栅噪声界**，即：
     `visible_effect[v] = bool((max_abs_diff(changed[v], cb[v]) > 1) or (changed_pixel_count(changed[v], cb[v]) > 16))`
     才记为 `True`（同时记录目标修改表面的分割可见像素数 `target_surface_pixels[v]` 以供交叉核验）。补一条单测验证 `1` 像素 `1` 灰度差不会触发 `visible_effect=True`。

---

## 2. 执行流水线（单轮串行闭环，跑完一次性验收后停止）

按以下固定顺序执行，任一预检门失败即停机保留证据，全部通过则直接跑完双臂与终局评测：

1. **阶段 A（源训练 2,280 输入与 `init_val` 验证输入离线 3D 渲染）**：
   - 生成完整 10 任务 × 12 帧 × (1 Clean + 18 3D 扰动) = `2,280` 份源输入，以及 `validation_seal.json` 所需的 `init_val` 验证 Clean、程序 3D 扰动（含留出族 `voronoi` / `weave` 3D 渲染）和 29 对 `VALID` 新几何对（Clean / `table-only` / `table+wall`，几何对两端固定同一表面材质种子与同一私有 `z0`）。校验全部收据哈希。
2. **阶段 B（冻结 `post` 特征提取、120 帧真实原生雅可比与 10 折 LOTO 先验拟合）**：
   - 运行特征缓存与先验脚本（仅用 120 个 `init0` 训练状态，严禁混入任何 `init_val` 或历史几何样本）；
   - 检查每视角有效扰动（`visible_effect[v] == True`）下 `S_v(x_bg) > tau_src[v]` 激活率均 `>= 80%`；保存 `source_priors.pt`、10 折先验相关性与袋外激活率摘要。
3. **阶段 C（双臂开训前原生等价与错绑拒绝预检）**：
   - 生成固定初始化权重文件 `initial_arm_c.pt`（`PostConnectorBridge`）与固化真实 `source_priors` 后的 `initial_arm_t.pt`（`DACSCChannelBridge`）；
   - 在至少 5 个源样本（Clean + 3D BG）上核验两臂第 0 步与 Frozen 原生 `50×32` 归一化动作及 `50×7` 动作逐位相等（注意每次原生推理调用新建独立的 `ViewRoutedBridge(bridge)` 实例，确保 `calls` 从 `0->1` 精确路由双目，避免跨 `bg/clean` 两次调用累加报错）；核验输入/noise 错绑拒绝断言生效。
4. **阶段 D（双臂完全匹配 810 步训练：`Arm C` vs `Arm T`）**：
   - 建议两臂顺序独立运行以保证显存与计时纯净：共用完全相同的 810 步 `group_schedule`（逐更新核对 `draw_indices` 与 `data_sha256` 完全一致）、每 draw 专属 `noise_seed` 的同路径 Clean Teacher 动作、`batch=8`、`LAMBDA_ACTION = 0.10331801156527444`、`AdamW` + `CosineAnnealingLR(T_max=810)`；
   - 全程校验 SmolVLA 主干参数、buffer、`_version` 零变化；对 `Arm T` 额外逐轮记录训练批次中 Clean 与 BG 的真实死区激活比例及 `w_align` / `up.weight` 范数演化。
5. **阶段 E（最终第 810 步权重一次性固定验收与配对比较）**：
   - 仅评估 `epoch30 / step810` 最终检查点（原生 `B=1`，固定 `seed0`）；
   - 完整输出：（1）新留出 `init_val` 验证集 Clean 保持、29 对 `VALID` 新几何（Clean 与 3D Shift）、新种子及 `voronoi/weave` 3D 恢复率；（2）历史已用源诊断（`Clean214`、`Clean32`、`Shift64`、`known_style20` 真实贴图及 `fractal`/`gradient` 等各子族明细）；（3）`Arm T - Arm C` 的 10,000 次任务聚类 bootstrap 配对 95% CI（偶数样本中位数严格取两中间值均值）。
   - 评测与独立文件哈希审计完成后立即停机，保留 GPU 空闲，不自动启动 Stage-2 或新变体。

## 执行封存补充（不改算法、阈值或训练预算）

- 仅放宽指定RGB重复/恢复读回门，不对像素做替换、缓存回填、平均、量化或修图。`visible_effect`是本协议噪声界之外的操作性定义，不宣称界内差异一定来自硬件。
- GPU浮点/读回微差是观察到的现象；根因尚未唯一确定，不能写为已证明某驱动舍入Bug。
- 验证程序材质固定采用8族(6训练族+voronoi/weave)×3范围，各基准一份新种子；29对几何的Shift固定使用wood族、table-only/table+wall，基准与位移端点同材质种子。它们不是历史真实贴图，分开报告；几何统计缺Task0/Task5，不补零伪称10任务。
- 验证输入去重上限337：10基准Clean+240基准程序扰动+29个位移端点×3条件。训练2280与验证337目录、收据和统计访问严格分离。
- 程序验证种子使用SHA256("dacsc-route1-3d-v2-validation|20261206|task|init|family|surface")取63位正整数，故不同位移复用同一表面场。训练种子完全沿用v1。
- 99%分位数、LOTO与原生雅可比计量沿用v1；真实先验拟合与源激活门在CPU数学单测之外独立审计。源模型输出非同义于环境成功率。
- 仅在阶段A训练与验证收据全部通过后加载VLA。任一后续数值/激活/等价性门失败即停止该轮，不改阈值重开。
