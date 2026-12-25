# 产品化验收与压力测试

当前产品通过本机 API 串行调度 GPU 任务。完整验收要覆盖视频选区、任务状态恢复、输出媒体兼容性以及连续提交任务后的队列稳定性。

## 自动化任务状态检查

从仓库根目录运行：

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

检查任务状态原子保存、原文件名和选区配置恢复，以及服务重启时将处理中任务标记为中断失败。

## API 只读检查

先按 [产品界面说明](../product-ui/README.md) 启动本地服务，再执行：

```powershell
.venv\Scripts\python.exe scripts\stress_product_api.py
```

默认仅读取后端能力和任务记录，不会提交推理任务。

## GPU 队列压力检查

选用不超过 256 MB 的短视频，控制在 60 秒以内，并明确选择要运行的阶段：

```powershell
.venv\Scripts\python.exe scripts\stress_product_api.py `
  --submit `
  --video data\samples\preview.mp4 `
  --start-seconds 0 `
  --end-seconds 10 `
  --stages sr caption `
  --jobs 3 `
  --report outputs\stress-report.json
```

`--submit` 会实际创建 GPU 处理任务并在 `outputs/jobs/` 留下结果文件。脚本报告每个任务的终态、耗时和失败信息，并采样 GPU 显存与系统可用内存；指定 `--report` 时将汇总和采样点写入 JSON。GPU 显存数据需要 `nvidia-smi` 可用。超时后任务仍留在本机队列中，需在界面检查或取消。

## 发布前验收矩阵

| 场景 | 通过条件 |
| --- | --- |
| 空任务记录 | 计数为 0，空状态显示，任务列表隐藏 |
| 已完成任务 | 计数与卡片数一致；重启后保留原文件名、选区和结果 |
| 服务重启时仍在运行 | 任务恢复为失败并说明中断原因，不伪装成完成 |
| 单帧处理 | 原视频定位到选定帧，处理结果 PNG 可见；图片失败时显示可读错误 |
| 视频区间处理 | 两侧只在所选区间播放和拖动，播放、暂停、跳转保持同一时间位置 |
| 媒体格式 | 有音轨和无音轨视频都可处理；输出不黑屏、不偏色，音画时长合理 |
| GPU 队列 | 连续提交多个短任务后无状态错乱、结果串任务或无响应；失败可查看原因 |

还需用可变帧率、旋转视频、无音轨和损坏视频补充真实媒体兼容性检查。压力测试应记录 GPU 显存、系统内存和单任务耗时；不要用长视频作为队列样本。
