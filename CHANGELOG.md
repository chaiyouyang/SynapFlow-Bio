# Changelog

## v0.3.0-rc1 (2026-12-29)
- 定稿并归档 `SynapFlow Bio 0.3 RC1` 极简内核规格书（`BIO-0012` / `BIO-0013`）。
- 实现四原语 GPU 内核（`bio03/kernel_gpu.py`）、`MiniGrid` 纠缠感知环境（`bio03/minigrid_world.py`）、GPU 1 异步巩固器（`bio03/sleep_consolidator.py`）。
- 完成 23/23 单元测试、Exp 0–6 全栈 3 种子基准验证、52 周期双 GPU 稳定性护栏实测及中文 WebUI（含 Bio World 页签与 5 张实景截图）。
- 修复 `worker_gpu1.py` 在 `cuda:1` 冷启动前调用 `reset_peak_memory_stats` 的顺序 bug。
