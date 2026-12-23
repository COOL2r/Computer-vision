# 质量分类模块

质量分类器将一帧划分为 `high`、`medium` 或 `low`。它可单独训练、评估和运行；输出类别顺序固定为 `high=0, medium=1, low=2`。分辨率和 QP 是 manifest 条件字段，不属于分类输出类别。

## 当前实现

- 输入为 OpenCV BGR、uint8 图像；模型输入为 RGB、float32、`[0, 1]`、`[N, 3, 64, 64]`。
- 代码实现四个卷积阶段，每阶段两层 3×3 卷积和平均池化，再接两个 256 维全连接层与三类 logits。
- 训练时每张图随机抽一个 patch；验证/测试采用固定 seed 抽 patch。推理默认每帧抽 5 个 patch，以各 patch 的 hard class index 均值四舍五入作为帧标签，并额外返回三类平均概率。
- 小于 patch 尺寸的帧会在边缘填充。图像颜色顺序、尺寸和输入类型在模块内校验。
- checkpoint 必须包含结构版本、类别顺序、输入尺寸和模型参数。没有训练权重时，推理拒绝运行。

当前网络结构沿用仓库已有的论文笔记草案。卷积/全连接宽度、训练 patch 规则、增广与训练计划需要对照论文全文确认后，才可称为严格论文复现；这些设置均通过 `configs/quality_baseline.yaml` 管理。

## Manifest 格式

每行一个 JSON 对象；图像路径可相对 manifest 文件所在目录。路径应指向已经抽取好的图像帧，不是视频文件。

```json
{"source_video_id":"clip-0001","split":"train","path":"frames/train/clip-0001_000120.jpg","frame_index":120,"timestamp":4.0,"class_label":"medium","scale_condition":"original","qp":37}
```

类别也可用整数 `0`、`1`、`2`。同一源视频产生的帧和所有退化版本必须处于同一个 split。样本源数据及 checkpoint 不纳入 Git。

## 训练与评估

数据准备好后，先调整配置中的 manifest 路径，再运行：

```powershell
python scripts/train_quality_classifier.py --config configs/quality_baseline.yaml
python scripts/evaluate_quality_classifier.py --config configs/quality_baseline.yaml --manifest data/quality/test.jsonl --weights weights/quality_classifier/best.pth --output outputs/quality/test_metrics.json
```

训练脚本会保存 `best.pth`、`last.pth` 和逐 epoch 的 `history.json`。best checkpoint 按验证集 accuracy、再按 macro F1 选择。评估报告包含 accuracy、macro F1、分类别 precision/recall/F1、混淆矩阵，并在 manifest 有 `scale_condition` 或 `qp` 时输出分组指标。

## 图片和视频推理

```powershell
python scripts/classify_quality.py --input data/samples/sample01.jpeg --config configs/quality_baseline.yaml --weights weights/quality_classifier/best.pth
python scripts/classify_quality.py --input "data/samples/sample-Mine - Taylor Swift.mp4" --config configs/quality_baseline.yaml --weights weights/quality_classifier/best.pth --frame-step 30 --max-frames 20 --output outputs/quality/preview.json
```

视频推理按帧读取，不把整个视频装进内存。`--frame-step` 控制采样间隔，`--max-frames` 控制最多处理帧数。完整主流程当前仍由 `LQVCPipeline` 使用字符串标签接口；启用该阶段时必须提供训练 checkpoint。当前 `configs/default.yaml` 仍指定 CUDA，若要在 CPU 环境运行完整流程，需将 `project.device` 改成 `cpu`；独立分类脚本默认 `auto`。

## 当前边界

仓库尚未提供训练/验证/测试 manifest 和分类器 checkpoint。已有样本图片只适合在模型训练完成后做推理示例，不足以训练或评估。论文具体设置完成核验之前，现有代码应视为工程基线实现，不能宣称复现了论文报告的精度。
