# Changelog

## v0.4.0-rc1 (2026-12-29)
- 按 `BIO-0023` 交付 `UnifiedBioSubstrate`（S 级：`4,096` 神经元 / `131,072` 突触 / `4` 树突分支 / `4` 双稳态工作记忆槽 / `4,096` 情景槽 / 硬顶 `8,192`），纯英文字符级 I/O，零 `slot_texts`、零硬编码语义规则。
- 落实全部 7 项数学修正（预测先封存、WM 互斥竞争与中性态 `0.80`、普通静默神经元冷启动、成熟 `I→E` 冻结掩码、中心化抗噪盲区生长、双源绑定去重验证、`COMPRESS_ONLY` 仅改影子副本）。
- 完成 36/36 `pytest`、`U0–U4` 3 种子双 GPU 验证、100 轮 Bio 0.3 三因归因、36 周期双 GPU 影子睡眠浸泡及中文 WebUI（端口 `7862`，保留旧版 `7861`）。

## v0.3.0-rc1 (2026-12-29)
- 定稿并归档 `SynapFlow Bio 0.3 RC1` 极简内核规格书（`BIO-0012` / `BIO-0013`）。
- 实现四原语 GPU 内核（`bio03/kernel_gpu.py`）、`MiniGrid` 纠缠感知环境（`bio03/minigrid_world.py`）、GPU 1 异步巩固器（`bio03/sleep_consolidator.py`）。
- 完成 23/23 单元测试、Exp 0–6 全栈 3 种子基准验证、52 周期双 GPU 稳定性护栏实测及中文 WebUI（含 Bio World 页签与 5 张实景截图）。
- 修复 `worker_gpu1.py` 在 `cuda:1` 冷启动前调用 `reset_peak_memory_stats` 的顺序 bug。
