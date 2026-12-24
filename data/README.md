# 数据目录说明

预计存放：

| 路径 | 内容 | 获取方式 |
|---|---|---|
| `data/MSVD/` | 1970 片段 + 约 80K 描述 | Kaggle `chinmaybhangale/msvd-dataset` 或 HuggingFace `friedrichor/MSVD` |
| `data/DIV2K/` | 800 训练图 + 100 验证图（2K） | DIV2K 官网 |
| `data/benchmarks/` | Set5 / Set14 / B100 / Manga109 / Urban100 | 标准 SR benchmark |
| `data/MSR-VTT/` | 10K 视频（可选，阶段 4 用） | 官方 / 镜像 |
| `data/degraded/` | 由 `scripts/simulate_degradation.py` 生成的六种退化视频 | 本地生成 |

目录内数据文件不入 git。

## 质量分类数据

当前项目不准备质量分类训练数据，也没有 JSONL manifest 训练入口。若未来开展论文复现，再按 [可选扩展说明](../docs/quality_classifier.md) 单独制定数据协议。
