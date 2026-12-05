# 立项指令：DACSC Route-1 原生3D源域双臂受控对照协议（`dacsc_route1_3d_v1`）

## 0. 背景与定位边界（严格遵守，不得夸大）

1. `fcc1a7a`（`DACSC_V3_C0_V2_FINDINGS.md`）保持 `STOP_C0` 诚实结案，不修改历史阈值、不覆盖任何既有目录与 SHA。
2. `source_catalog.json` 已证实 `libero_spatial` 部分任务的官方初始出生框极窄（如 `Task 2` 跨 `init 0..3` 的 X 跨度为 `0.0 mm`、Y 跨度仅 `18.1 mm`）。在窄区域内同时塞入 3 个训练初态、1 个验证初态及 `±15 mm` 位移端点并要求两两 `≥5 mm`，会因空间几何拥挤阻塞，且继续运行 `A00/A10/A11` 三臂仍只测试旧 `PostConnectorBridge`，无法检验本项目的核心通道保护机制。
3. 因此本轮另立新协议 `dacsc_route1_3d_v1`：**固定训练源状态为已验通的 `init0` 均衡前缀（10 任务 × 12 帧 = 120 状态）+ 原生 3D 材质替换缓存，直接做双臂模块级受控对照**：
   - `Arm C`（`control_post_bridge`）：原 `PostConnectorBridge`（`dacsc/post_bridge.py`，1,087,809 参数，`token_gate` 学习率倍率 `0.1`）；
   - `Arm T`（`dacsc_channel_bridge`）：新增 `DACSCChannelBridge`（基于源域敏感通道先验 `u` 与原生 Euler 动作拉回重要度先验 `v` 的死区门控 + 解析通道矩对齐 + 逐 token 无位置表通道恢复模块，去门外常驻偏置）。
4. **因果与定位声明边界**：
   - `Arm T` 相对 `Arm C` 同时改变了空间自注意力/位置表、门外偏置、死区门控与通道先验归一化，定性为**匹配数据与更新预算下的模块级对照（Matched Module Comparison）**，不得将收益或退化唯一归因于单一子组件。
   - 本轮属于**部署前离线源域鲁棒化（Pre-deployment Offline Source Robustification）**；模型预留测试期统计缓冲接口供后续 Stage-2 无标签校准使用，但本轮不执行目标期更新，**严禁将本轮离线结果称为已实现的在线 TTA 收益**。
   - 严禁声称“去掉显式 8×8 位置编码即可数学保证不记忆坐标”或“解析矩对齐/死区门控可无条件保证几何安全”；一切安全性均以冻结的受控挪碗几何门实测为准。
   - 全程严禁打开或读取 `Dev50`、`Blind`、`P1` 的像素/动作/成败结果；已知 20 张真实贴图与旧 32 对挪碗仅作一次性固定源诊断报告，不得用于计算 `u/v` 先验、死区阈值、调超参或挑检查点。

---

## 1. 训练源池与 C0 预检契约（先过 C0，再提特征与开训）

### 1.1 训练源状态与固定 3D 材质池（`2,280` 份双目输入）
- 复用已审计 `runs/dacsc_bridge_source_v2` 中 10 个任务 `init_index = 0` 的前 12 个保存帧（`frame = 0..11`，对应 `step = 0, 6, ..., 66`，共 `120` 个源状态；Step A 已核实 10 任务帧数均 `≥15`，且双目曝光 `body_xpos` 一致）。
- 材质族固定为既有 6 族：`('fourier', 'stripes', 'checker', 'gradient', 'fractal', 'wood')`；表面范围固定为 3 类：`('table-only', 'wall-only', 'table+wall')`。
- 表面材质子种子沿用确定性派生：`SHA256("dacsc-route1-3d-v1|20261206|{task}|0|{frame}|{family}|{surface}")` 取 63 位正整数（`surface in ('table', 'wall')`），保证 `table-only` 与 `table+wall` 的桌面材质完全相同、桌墙子种子不同、双相机观测同一 3D 世界。
- 每个训练状态独立执行（建议按 `dacsc_v3_nonzero_v2_isolated` 采用每任务独立进程 + RTX 3090 EGL 守卫）：
  - 恢复完整 `integration_state(time/qpos/qvel)` 及归档 `act/ctrl/mocap/warmstart` 与曝光派生字段，逐字段核验 `exposure_v0 == exposure_v1` 后再渲染，不额外调用改变状态的 `sim.forward()`；
  - 对每个 `(family, scope)` 独立执行 `clean-before -> 3D upload & render -> restore -> clean-after`，逐次断言：`clean-after == clean-before` 逐位一致、物理快照不变、RNG 不变、独立 GL 分割投影不变、CPU/GPU 纹理与材质数组完整恢复；
  - 新 Teacher 与 Clean 输入统一使用本次同路径重渲染的 `clean-before`，并逐帧校验经 `obs[::-1, ::-1]` 重建的张量与真实 `actor._build_observation` 图像路径逐位一致；本体与语言指令严格保持归档原生 `batches.pt` 关联。
  - `wall-only` 下腕相机无可见墙面导致的零像素变化属合法物理观测，原样保留并记录 `visible_effect=[True, False]`，不过滤、不叠加额外 2D 扰动。
- 去重规模上限：`120` 份 Clean + `120 × 6 × 3 = 2,160` 份 3D 扰动 = **`2,280` 份双目输入**。

### 1.2 C0 源验证初态与纯物理+距离几何分母锁定（不加载 VLA）
为避免先按接触筛出端点、再因个别边界点距训练点 `<5 mm` 触发整轮误停，在**不加载任何 VLA 权重**的前提下，一次性按纯物理与坐标规则确定源验证集：
1. 先从 `runs/dacsc_bridge_source_v2` 读取全部 120 个训练曝光帧（`task 0..9, init=0, frame 0..11`）的目标碗（`akita_black_bowl_1_main`）世界 XY 坐标集合 `TrainXY[task]`（共 12 个点/任务），以及旧 32 对位移参考端点 `Old32XY[task]`。
2. 对每个任务 `task in 0..9`，按确定性顺序扫描官方 `init_index in 1..19`（`FixedInitSuite(init_index)`）：
   - 候选基准合格条件：完整积分状态哈希与 `init0` 不同、目标碗具备合法向上法向支撑且无 `>0.1 mm` 穿透、且基准初始目标碗 XY 到 `TrainXY[task]` 全部 12 个训练曝光点的最小欧氏距离 `≥ 5.0 mm`。
   - 选择规则：在合格候选初态中，**确定性选取到 `TrainXY[task]` 最小距离最大的那个 `init_val[task]`**（并列取最小 `init_index`）。若某任务在 `1..19` 中无合格初态，如实标为 `NO_DISJOINT_VAL_INIT`（不得放宽 `5.0 mm`）。准入要求：至少 `8/10` 个任务获得合格 `init_val[task]`。
3. 在每个合格 `(task, init_val[task])` 首曝光状态上，测试目标碗自由关节 4 个偏移 `(+15,0), (-15,0), (0,+15), (0,-15) mm`（固定机械臂 `qpos` 与其他物体，仅改目标碗 XY 后 `sim.forward()`）：
   - 单个候选位移对定为 `VALID` 当且仅当同时满足：
     (a) 向上法向支撑几何集合非空且与基准完全一致；
     (b) 接触几何集合与基准完全一致，绝对穿透 `≤ 0.1 mm`，相对基准穿透恶化 `≤ 0.1 mm`；
     (c) 位移后目标碗 XY 到 `TrainXY[task]` 全部 12 个训练曝光点的最小距离 `≥ 5.0 mm`，且到 `Old32XY[task]`（若该任务存在旧对）的最小距离 `≥ 2.0 mm`。
   - 不满足任一条的候选记为 `EXCLUDED` 并完整落盘具体原因。
   - **C0 几何分母准入门**：`VALID` 总数 `≥ 24`、覆盖任务数 `≥ 8`、`x+/x-/y+/y-` 四个方向符号各 `≥ 4` 对。通过后将该 `VALID` 集合封存为本轮新几何验证唯一分母（严禁后续根据 VLA 响应大小或余弦增删样本；缺失任务在报告中显式注明，不称 40 对全任务）。
4. 对每个合格 `(task, init_val[task])`，采集源验证 Clean 帧与程序 3D 扰动帧（至少覆盖首曝光基准及 `VALID` 几何对所需的 Clean / `table-only` / `table+wall` 同路径重渲染输入；若同时采验证短轨迹，提前 `done` 原样记录，不插值凑帧）。

---

## 2. `DACSCChannelBridge`（`dacsc/dacsc_channel_bridge.py`）精确定义

### 2.1 先验统计与跨任务 LOTO 死区阈值（严格仅用 120 个 `init0` 训练状态）
**严禁使用任何 `init_val` 验证状态、任何新旧挪碗几何对、`known_style20` 或留出纹理族参与以下任何统计量计算。**

对每个视角 `v in {0, 1}`，设 `post-Connector` 原生特征（未乘 prefix 缩放前）为 `x in R^{B x 64 x 960}`（内部统一转 `float32` 计算，输出转回 `x.dtype`）：
1. **实例空间通道矩**（沿 `N = 64` token 轴，`eps = 1e-6`）：
   - `m(x)_{b,c} = mean_{n=0..63} x_{b,n,c}`
   - `s(x)_{b,c} = sqrt(var_{n=0..63, unbiased=False}(x_{b,n,c}) + eps)`
2. **源域 Clean 参考矩与自然波动尺度**（在源拟合集 Clean 帧上统计）：
   - `mu_src[v, c] = mean_frames(m(x)_{c})`
   - `std_src[v, c] = mean_frames(s(x)_{c})`
   - `omega_src[v, c] = sqrt(var_frames(m(x)_{c}) + var_frames(s(x)_{c}) + (0.05 * std_src[v, c])^2 + eps)`
   - 单通道无量纲偏移平方：`z2(x)_{b,v,c} = ((m(x)_{b,c} - mu_src[v,c])^2 + (s(x)_{b,c} - std_src[v,c])^2) / (omega_src[v,c]^2)`
3. **域敏感度 `u[v, c]` 与动作重要度 `v_imp[v, c]`**（在源拟合集上计算）：
   - `u[v, c]`：遍历该源拟合集内全部 `(x_clean, x_bg_3d)` 训练配对（排除 `visible_effect[v] == False` 的无变化视角样本，防止无变化视角稀释敏感度），计算：
     `u[v, c] = mean_pairs( mean_{n=0..63}( (x_bg[n,c] - x_clean[n,c])^2 ) / (std_src[v,c]^2 + eps) )`
   - `v_imp[v, c]`：遍历该源拟合集内全部 `x_clean` 帧，固定显式私有 `CPU seed=0` 的 `z0`，调用已验证的原生 10 步可微 Euler 动作磁带（同 `NATIVE_PULLBACK_CENSUS_FINDINGS.md` 口径：首步控制器缩放后 3 轴平移 `.05` 与 3 轴旋转 `.5` 共 6 个命令分量，不含夹爪），计算无量纲拉回敏感度：
     `v_imp[v, c] = (std_src[v,c]^2) * mean_frames( mean_{n=0..63} sum_{k=0..5} (d a_cmd[0,k] / d x[n,c])^2 )`
   - 均值归一化（跨 960 通道均值为 1）：
     `u_hat[v, c] = u[v, c] / (mean_c(u[v, :]) + 1e-8)`
     `v_hat[v, c] = v_imp[v, c] / (mean_c(v_imp[v, :]) + 1e-8)`
   - **通道敏感占比与偏移检测权重**：
     - `pi_prior[v, c] = (u_hat[v, c] + 0.1) / (u_hat[v, c] + v_hat[v, c] + 0.2)`，取值严格属于 `(0, 1)`（高域敏感且低动作敏感通道趋近 `1`，高动作关键通道趋近 `0`）；
     - 对数比 `p_score[v, c] = clip(log((u_hat[v, c] + 0.1) / (v_hat[v, c] + 0.1)), -3.0, 3.0)`；
     - 偏移评分通道权重：`u_prob[v, :] = softmax(p_score[v, :])`（跨 960 通道和为 1）。
4. **整图偏移统计量与 10 折跨任务 LOTO 死区阈值 `tau_src[v]`**：
   - 对任意输入 `x`，定义视角 `v` 的偏移得分：`S_v(x)_b = sum_{c=0..959} u_prob[v, c] * z2(x)_{b,v,c}`。
   - **为防同任务过拟合，`tau_src[v]` 必须由 10 折跨任务 LOTO 袋外 Clean 得分确定**：对每个留出任务 `h in 0..9`，仅用其余 9 个源任务（`108` 个 `init0` Clean 帧及其配对 3D 训练扰动与 Clean 雅可比）计算袋外 `(mu^{(-h)}, std^{(-h)}, omega^{(-h)}, u_prob^{(-h)})`，在任务 `h` 的 `12` 个 Clean 帧上评估袋外得分 `S^{(-h)}_v(x)`；汇总全部 `120` 个袋外 Clean 得分，取 **`0.99` 分位数**作为 `tau_src[v]`，并令 `kappa_src[v] = max(tau_src[v], 1e-3)`。
   - 随后在全部 `120` 个 `init0` 训练状态上算出全局源先验 `(mu_src, std_src, omega_src, pi_prior, u_prob)`，连同上述 LOTO `tau_src, kappa_src` 一并作为不可训练 `register_buffer` 固化进初始检查点（同时在审计 JSON 中保存 10 折先验相关性与袋外 BG 激活率）。

### 2.2 前向算子、零初始化恒等与双路径非零梯度设计
模块签名：`forward(self, x: Tensor, view: int) -> Tensor`（`PostActionTape` 与 `PostBridge` 按每次原生推理的第 `0/1` 次 `embed_image` 调用显式传入 `view in (0, 1)`，无需任务 ID 或分割掩码）。

对输入 `x`（`B x 64 x 960`）与视角 `v in {0, 1}`，转 `p = x.float()`：
1. **死区环境门（无学习参数，杜绝门控饱和塌缩）**：
   `g_env = tanh(relu(S_v(p) - tau_src[v]) / kappa_src[v])`  （形状 `[B, 1, 1]`）
   - 当 `S_v(p) <= tau_src[v]` 时，`g_env == 0` 精确成立。
2. **有界通道解析矩对齐候选**：
   `gamma = clamp(std_src[v] / s(p), 0.5, 2.0)`  （形状 `[B, 960]`）
   `p_align = gamma[:, None, :] * (p - m(p)[:, None, :]) + mu_src[v][None, None, :]`
   `delta_align = pi_prior[v][None, None, :] * (p_align - p)`
   - **分支 1（解析敏感通道对齐残差）**：`r_align = w_align[v][None, None, :] * delta_align`，其中可学习参数 `w_align = nn.Parameter(torch.zeros(2, 960))`（**零初始化**）。
3. **风格稳定化后的逐 token 无位置表通道恢复分支（`1x1` 跨 token 共享，无 8×8 自注意力，无 2D 位置表，无门外 bias）**：
   - 先构造通道先验稳定化输入：`p_stab = p + delta_align`（注意：此处用无参数先验 `delta_align` 为恢复网络提供去风格稳定输入，降低未见真实纹理下的输入分布偏移）；
   - `h = self.down(self.input_norm(p_stab))`  （`LayerNorm(960) -> Linear(960, 256)`）
   - `h = h + self.mlp(self.mlp_norm(h))`  （`LayerNorm(256) -> Linear(256, 512) -> GELU -> Linear(512, 256)`）
   - `gated = h * sigmoid(self.token_gate(h)) * sigmoid(self.channel_gate(h))`  （`token_gate: Linear(256, 1)`, `channel_gate: Linear(256, 256)`）
   - 动作重要通道软保护缩放：`prot_scale = 1.0 - 0.5 * (1.0 - pi_prior[v])`（即 `(0.5 + 0.5 * pi_prior[v])`，取值 `(0.5, 1.0)`，降低对高动作关键通道的非线性改写幅度）
   - **分支 2（逐 token 恢复残差）**：`r_rest = prot_scale[None, None, :] * self.up(gated)`，其中 `self.up = nn.Linear(256, 960, bias=False)`，且 **`nn.init.zeros_(self.up.weight)`（严格 `bias=False`）**。
4. **总输出**：
   `out = p + g_env * (r_align + r_rest)`，返回 `out.to(x.dtype)`。
5. **未来 Stage-2 校准接口预留（本轮保持 `calibrated_mode=False`）**：
   预留缓冲区 `target_mu, target_std, calibrated_mode`，本轮断言 `calibrated_mode == False`，绝不在本轮评测中偷偷启用。

### 2.3 开训前强制数学与梯度单元测试（`tests/test_dacsc_channel_bridge.py`）
开训前必须编写并跑通以下测试，任一不通过禁止进入训练：
1. **第 0 步逐位恒等**：在 `w_align == 0` 且 `up.weight == 0` 时，无论 `S_v(x) <= tau` 还是 `S_v(x) > tau`，在 BF16/FP32 下 `torch.equal(bridge(x, v), x)` 恒为 `True`。
2. **死区内精确恒等（含训练后非零权重）**：将 `w_align` 与 `up.weight` 置为随机非零值后，对任意满足 `S_v(x) <= tau_src[v]` 的输入（及满足两端均 `<= tau_src[v]` 的微位移对 `x, x + delta`），输出与 `x` 逐位相等，局部差分残差精确为 `0`。
3. **第 1 步与第 2 步梯度非零（反死鞍点检验）**：对满足 `S_v(x) > tau_src[v]` 的输入执行两步 AdamW 更新：
   - 第 1 步反传时：`w_align.grad` 范数 `> 0` 且 `up.weight.grad` 范数 `> 0`（无 `0 * 0` 死锁），所有参数 `grad is not None` 且数值有限；
   - 第 2 步反传时（第 1 步更新后 `up.weight != 0`）：`input_norm`、`down`、`mlp`、`token_gate`、`channel_gate`、`up.weight`、`w_align` **全部参数组梯度范数严格 `> 0`**。
4. **3D 缓存激活率预检**：在封存的 `init0` 3D 训练缓存中，统计 `visible_effect[v] == True` 的扰动视角上 `S_v(x_bg) > tau_src[v]` 的比例并落盘；若有效扰动激活率 `< 80%`，停止训练并报告先验分布诊断，不盲跑空梯度更新。

---

## 3. 双臂完全匹配训练契约（`Arm C` vs `Arm T`）

1. **共享随机抽样日程（6,420 draws / 810 updates）**：
   - 10 任务均衡：每任务 `642` 次 draw，每个 `(task, frame)`（`frame in 0..11`）曝光 `53` 或 `54` 次；`family`（6 类各 `1,070` 次）与 `scope`（3 类各 `2,140` 次）全局均衡；保留 `dacsc_v3_source_plan_v1` 的 `6,420` 个 `noise_seed` 序列。
   - 分为 `30` 个 `214-draw` 调度块，`batch_size = 8`（每块 `26` 批 `8` + 末批 `6`，共 `810` 次更新）。两臂每一步更新的 `draw_indices` 与 `data_sha256` 必须 `810/810` 完全相同。
2. **共享损失与优化器配置**：
   - 损失完全不变：`L = L_feat(bg) + LAMBDA_ACTION * L_act(bg) + L_feat(clean) + LAMBDA_ACTION * L_act(clean)`，保持已锁定 `LAMBDA_ACTION = 0.10331801156527444`；`L_feat` 按单样本各自 Teacher 方差归一化后再跨 batch 求均值；`L_act` 为 10 步可微原生 Euler 归一化动作前 7 维 MSE（每条 draw 使用其专属 `noise_seed` 对应的Clean Teacher动作，严禁跨 noise 复用 Teacher 动作）。
   - 优化器：`AdamW(lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)` + `CosineAnnealingLR(T_max=810, eta_min=0.0)` + 全局 `clip_grad_norm_(1.0, error_if_nonfinite=True)`。
   - 参数组学习率倍率：
     - `Arm C`（`PostConnectorBridge`）：`token_gate` 组 `lr = 1e-4`（`0.1x`），其余 `lr = 1e-3`；
     - `Arm T`（`DACSCChannelBridge`）：`token_gate` 与 `w_align` 放入门控/缩放组 `lr = 1e-4`（`0.1x`），其余主体参数 `lr = 1e-3`。
   - 训练全程断言冻结主干：`encoder=0, connector=0, cached_embed=2, prefill=1, flow=10`，SmolVLA 全部参数字节、buffer 与 `_version` 零变化。注意：由于 `Arm T` 在 Clean 死区内梯度可合法精确为 `0`，断言梯度有限（`isfinite`），**不要错误断言 Clean 单项反传梯度范数 `> 0`**。

---

## 4. 一次性固定源域验收、对比统计与全局止损判据

两臂均**仅使用最终第 810 步检查点**做一次性原生 `B=1`（`encoder=2, connector=2, embed=2, prefill=1, flow=10`）预测验收，不挑中途 epoch：

1. **主验收门（在新封存的留出 `init_val` 验证集与新 `VALID` 几何集上判定）**：
   - `Val-Clean` 首步 XYZ 平均漂移 `<= 0.015`（同时报告 P95、最大值、旋转及全 50 步指标，以及死区真实触发率）；
   - `Val-Clean` 新几何（封存 `VALID` 对）：非零响应、中位余弦 `> 0.98`、最小余弦 `>= 0.90`、中位幅度比 `[0.90, 1.10]`（偶数样本严格取两中间值平均作为标准中位数）；
   - `Val-3D-Shift` 新几何（封存 `VALID` 对 × `table-only` / `table+wall`）：非零响应、中位余弦 `> 0.85`、中位幅度比 `[0.75, 1.25]`；
   - 新生成种子程序 3D 扰动与留出纹理族（`voronoi` / `weave` 3D 渲染）：XYZ 恢复率 `> 0` 且旋转恢复率 `>= 0`（含 10,000 次任务聚类 bootstrap 95% CI）。
2. **历史同口径诊断集（单独列为“历史已用源诊断”，与过往 `B0` / `gate-lr 0.1` 纵向对齐，同时做 `Arm T - Arm C` 配对区间比较）**：
   - 历史 `Clean214`、`Clean32`、`Shift64`（真实 `table`/`scene` 贴图挪碗）、以及 `known_style20`（20 对真实 MuJoCo 贴图 XYZ/旋转恢复率及 `Arm T - Arm C` 任务聚类配对 95% CI），外加程序各子族（特别单列 `fractal`、`gradient` 与周期族）恢复明细。
3. **预设全局分叉与止损规则（跑完立即停止，不自动开新训练）**：
   - 若 `Arm T` 通过主验收门且在 `known_style20` 与几何门上显著优于 `Arm C`：下一阶段才允许单独封存 Stage-2 无标签目标校准协议（对照 `Frozen` / `Arm T` / `Arm T + Cal`）；
   - 若 `Arm T` 凭借死区与无偏置结构修复了 `Clean` 几何（如余弦 `> 0.98`），但 **`Arm C` 与 `Arm T` 在真实贴图 `known_style20` 或换背景挪碗几何（`Shift` 余弦 `< 0.85`）上双双失败**：**立即触发 `post-Connector` 末端路线工程止损**（不再追加任何 `post-Connector` 合成数据或末端结构变体；下一步直接另立协议，将同一套 `DACSC (u, v) + 死区通道校准` 算子前移至尚未经过 16 倍空间压缩混叠的 SigLIP 浅中层 `L3 / L6`）。

## 执行补充（开任何模型前固定，不改变上述机制）

- 本协议属于全新实验；保留fcc1a7a及v3 C0 v2全部失败。源验证是本轮训练留出，非项目历史未见。候选1..19只按纯物理和坐标选取，不用图像/模型响应排序，不声称这些源初态仍是未来独立Blind。模拟器reset隐含渲染不作视觉筛选；不读取Dev50/Blind/P1文件。
- 6420无法整除18个family×scope格，但可保持6族各1070、3范围各2140；每格356或357次，先创建此联合表再固定私有洗牌。保留v1 noise_seed逐draw序列，不沿用其不均衡scope序列。
- 分位数固定线性插值，所有frame维方差均用unbiased=False；前向矩计算FP32，跨源统计聚合可用FP64并明确转FP32缓冲。分母只用本轮120源状态，不复用214帧聚合Jacobian。
- C/T是不同架构，各自序列化固定初始化，不宣称跨架构权重逐位相同。数学测试中的两步优化是独立合成输入副本，正式训练更新仍为0，直到全部门通过。
- 被旧脚本哈希绑定的PostActionTape与旧训练入口不改；用本轮view适配器显式路由双目。
- 向上法向支撑判据为朝向碗的接触法向z>0.5；不假定body原点为质心。旧32坐标重建前需验证对应init0物理资产与历史源oracle指纹；不读历史图像或动作。
- 新验证扰动与几何纹理共用同一被封存的材质场，两端不重采纹理。任务聚类bootstrap种子20261206、10000次。旧诊断只在最终权重一次性运行，不参加u/v、tau或检查点选择。
- tau从袋外得分校准而前向用全源先验，两者分布未必一致；按原定义实施并报告，不自动改tau。80%激活门按每视角分别核验且报告汇总；任一有效视角不足80%就停止，不将清晰无变化视角视为更新故障。
- 数学性质限定数值矩有限的原生FP32/BF16特征；非有限输入拒绝，不宣称对任意极端浮点值也无溢出。
