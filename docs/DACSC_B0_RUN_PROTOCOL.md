# B0执行封存补充（2026-12-05）

继承`DACSC_B0_FINAL_PROTOCOL.md`全部设计；本文件只明确执行与恢复，不改变科学设计或验收门槛。

入口`train_dacsc_b0.py prepare/cache/train`，监督器`run_dacsc_b0.py`按顺序执行。任何子阶段失败立即停止，记录failure.json，不自动改参数、重试、换数据或推进下一阶段。

1. prepare验证全部214源帧/掩码资产哈希、预检及原序列化初始化，封存6420个draw。每draw具体两路BackgroundSpec与1份CPU noise直接写入random_tape.pt，使用既定私有种子；6420包含535个完整12案例块，每生成器×配方各一次，hard/shade_mix各3210。训练frame顺序用private numpy seed0连续permutation；配方使用private seed104729连续块permutation。
2. cache只读预计算214份Clean视觉常量、6420份扰动视觉常量和对应noise下的完整原生教师终点。预计算使用已验证的capture_native_post/cached_native_action；不新造归一化/视觉入口，教师和学生原生状态/指令/noise相同。BG视觉capture会额外执行一次原生Flow，换取代码路径复用，耗时独立记录。前5draw再次验证零桥接Clean/BG完整动作与原生逐位一致。所有缓存文件、输入/noise/Spec绑定及原生模型静态性检查完成后写cache_receipt.json；首个更新前对所有文件重验SHA256，写training_started.json绑定manifest/cache_receipt。
3. train每draw背景backward、Clean backward、clip1、opt.step一次、scheduler.step一次。仅终点前7维参与动作损失；每draw全部梯度/参数有限检查，原生参数无grad。每epoch检查原生参数/buffer哈希与版本不变。保存全部30个epoch检查点，每50更新和epoch边界额外原子保存latest，记录完整四项loss、clip前梯度范数和学习率。
4. 中断不静默续跑。显式train --resume从latest恢复优化器、调度器、CPU/CUDA RNG与完成计数。超出检查点的原日志先完整保存，再恢复日志前缀；检查点仅故障恢复，不能挑分。完整native闭环可重复性不作新保证。
5. 第30轮最终checkpoint仅代表训练完成；五门原生动作验收单独进行，不自动运行Stage1B/Stage2、Dev50或Blind。训练失败记录与早期检查点保留，不能改轮数后声称原协议完成。

准备缓存的磁盘/时间单列，原6.06小时仅纯前后向估计。模型主干不参与优化器。使用原GPU环境，不扩大源初态，不用基准贴图或结局筛帧。
