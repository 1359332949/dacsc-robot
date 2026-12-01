# 小包交付与代码审查

以后默认使用两个独立 ZIP，不再把运行目录、权重和历史证据一起打包。

- **源码审查包**：`review_packages/dacsc-robot-4682ba3-code-review.zip`，固定到提交4682ba3。包含仓库 Python/脚本/测试代码，以及当前相关报告和汇总 JSON。审查 ActMAD 从 `dacsc/smolvla_actmad.py`、`scripts/phase4_smolvla_actmad.py` 开始。
- **报告包**：`review_packages/dacsc-robot-4682ba3-reports.zip`。只包含主要报告与所选汇总 JSON，不含源码、原始轨迹、模型权重。
- ZIP 内的 `BUNDLE_MANIFEST.json` 给出源提交、文件清单与逐文件 SHA256，已实际解压读取并校验哈希。
- 包反映固定提交的状态。4682ba3 时 ActMAD 闭环尚未完成，不能把其中的前置检查或延迟数字当成成功率结论。完成后的结果由该作业独立报告小包交付。

重新生成小包：

```sh
python3 scripts/package_review_bundle.py --ref HEAD --profile review --out /tmp/dacsc-review.zip
python3 scripts/package_review_bundle.py --ref HEAD --profile reports --out /tmp/dacsc-reports.zip
```

默认上限5MiB，超限则失败；可通过 `--max-mib` 指定更小上限。脚本只读取已提交文件，不收集工作目录中的未完成结果，也不递归塞入其他 ZIP。固定旧版本时用 `--ref <commit>`。

`.gitattributes` 将历史数据、图像和交付 ZIP 排除在默认 Git 源码导出之外。默认源码导出用于读代码；实验结果请读报告包。实验复现还需要原有模型权重、模拟器资产和环境依赖，它们单独保存。

历史大文件的保存和恢复方法见 `LEGACY_EVIDENCE_STORAGE.md`。Git 历史未重写。
