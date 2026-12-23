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

## 质量分类样本清单

质量分类训练脚本读取 JSONL manifest；每条记录指向已抽取的一张图像帧。图像路径相对 manifest 文件解析。数据划分必须按源视频进行，同一视频派生的不同帧、QP 和分辨率版本不可跨 train/val/test。

```json
{"source_video_id":"clip-0001","split":"train","path":"frames/train/clip-0001_000120.jpg","frame_index":120,"timestamp":4.0,"class_label":"medium","scale_condition":"original","qp":37}
```

`class_label` 可填 `high` / `medium` / `low`，也可填 `0` / `1` / `2`。QP 到类别的候选映射及生成参数见 [质量分类实施说明](../docs/quality_classifier.md)；正式批量生成前先核实论文退化协议。
