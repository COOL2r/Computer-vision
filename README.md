# 视频人脸身份识别与画质复原评估

当前研究主线是**不同画质条件下的视频人脸身份识别**：检测并关联视频中的人脸，在有登记图库时匹配身份；没有图库时只输出视频内匿名身份 ID。项目同时评估 CodeFormer 等复原步骤能否提升或损害身份识别结果。

仓库已经完成 Real-ESRGAN、CodeFormer、Qwen2-VL 视频描述和本地产品 UI/API 的增强/描述基线；这些组件作为现有能力和识别实验的可选输入分支保留。YuNet + SFace 特征提取、embedding gallery 匹配、短间隔匿名轨迹关联、可选长间隔重连和轨迹级结果汇总核心已实现。产品 API/UI 现可选运行匿名轨迹并下载 JSONL；它不查询姓名。真实身份图库、重连阈值校准和身份评测结果尚待数据，标注阶段暂缓。

范围和数据协议见 [视频人脸身份识别协议](docs/identity_recognition_protocol.md)。参考论文按视频描述、视频人脸复原和身份识别关联整理在 [参考文献](docs/参考文献.md)。

身份清单校验：`python scripts/validate_identity_manifest.py`；加入 `--check-files` 后会额外检查清单中的媒体路径是否存在。

准备身份标注帧：`python scripts/extract_identity_frames.py --input path/to/video.mp4 --media-id clip01 --sample-every-seconds 2`。脚本在 `data/identity/annotation_work/` 生成抽样帧和人工标注 CSV 模板。填好身份、轨迹、框和划分后，转换并校验清单：

```powershell
python scripts/convert_identity_annotations.py --input data/identity/annotation_work/clip01/annotation_template.csv --output data/identity/annotations/manifest.jsonl --media-path videos/clip01_HO.mp4 --split validation
```

`--media-path` 相对 `data/identity/`；CSV 的 `media_path` 列可按行填写，未填写时使用该参数。已有 manifest 要追加时加 `--append`。转换器会跳过未标注的人脸行并校验条件、框、标签和清单字段。

登记图库使用静态图片 CSV，每行一张脸，字段至少为 `media_id,media_path,identity_id,split`；多人图片可加 `bbox_x1,bbox_y1,bbox_x2,bbox_y2` 指定目标框：

```powershell
python scripts/convert_identity_annotations.py --role gallery --input data/identity/annotations/gallery.csv --output data/identity/annotations/manifest.jsonl --split test --append
```

图库记录会固定写成 `condition=HQ`、`qp=null`、`scale=1.0`，静态图的 `bbox_xyxy` 可以留空；不带目标框的图片应只检测到一张人脸。

下载本地 YuNet + SFace 模型：`python scripts/download_identity_models.py`。权重位于 Git 忽略的 `weights/identity/`；特征 API 见 `src/lqvc/face_embedding.py`。匹配阈值仍需真实验证集校准。

运行匿名视频轨迹基线：

```powershell
python scripts/track_video_faces.py --input demo.mp4 --media-id clip01 --embedding-threshold 0.45 --iou-threshold 0.2 --max-gap-frames 48 --relink-embedding-threshold 0.8 --relink-max-gap-frames 720 --relink-margin 0.05
```

这些门槛是显式演示参数，尚未校准。输出写入 `outputs/identity/`，包含逐帧结果、轨迹级汇总和运行清单，不保存 embedding；没有 gallery 时不匹配真实身份。跨镜头/长间隔重连默认关闭；需要时传入 `--relink-embedding-threshold` 与 `--relink-max-gap-frames`，只有余弦分数达到门槛且候选差距满足 `--relink-margin` 才复用旧 track ID。产品 UI 也提供默认关闭的实验开关。门槛要在验证视频上校准。

准备好 gallery manifest 后，可加 `--gallery-manifest data/identity/annotations/gallery.jsonl --identity-threshold 0.5` 输出逐帧 gallery 匹配。每条 gallery 记录对应一张静态图片，图片应只有一张可检测人脸；多人图片需在 manifest 中提供 `bbox_xyxy`。`0.5` 仅为命令示例，实际阈值要用独立验证集校准。

有轨迹真值后，可按条件评估视频轨迹：

```powershell
python scripts/evaluate_video_tracks.py --manifest data/identity/annotations/manifest.jsonl --predictions outputs/identity/demo_tracks.jsonl --media-id clip01 --condition HO --split test --iou-threshold 0.5
```

该脚本先按逐帧 bbox IoU 做检测匹配，再报告 IDF1 和 ID Switch；未标注轨迹、样例不足时不要把指标当作正式结果。

有 gallery/probe 身份标注后，可先用验证集校准身份阈值，再将该阈值用于测试集：

```powershell
python scripts/evaluate_identity.py --manifest data/identity/annotations/manifest.jsonl --condition HO --split validation
python scripts/evaluate_identity.py --manifest data/identity/annotations/manifest.jsonl --condition HO --split test --verification-threshold 0.6 --identity-threshold 0.5
```

验证报告会写出 AUC、EER、TAR@FAR、Rank-1、Rank-5、mAP 和阈值。测试命令里的两个数字只是格式示例，需分别替换为验证报告中的 `verification.threshold` 与 `open_set_identification.threshold`。该 CLI 与合成单测已实现；真实 manifest 和识别效果尚未验证。

## 系统架构

工程模块边界、错误处理、资源管理和演进顺序见 [docs/architecture.md](docs/architecture.md)。身份识别目标流程如下；标为规划的部分尚未实现。

```
输入视频
   │
   ▼
[YuNet 检测 / SFace 对齐与特征（已实现）]
   │
   ▼
[图库原型匹配与 unknown 拒识（核心已实现）]
   │
   ▼
[短间隔轨迹关联 + gallery 匹配核心（已实现）；长间隔重连（可选实现，门槛待验证）]
   │
   └──► 帧级结果、视频级身份轨迹和评测清单

可选输入消融：原始帧 ─► Real-ESRGAN / CodeFormer ─► 同一身份识别流程
```

现有增强/描述基线仍可通过下方命令运行；其处理链为全局超分 → 人脸复原 → 视频描述。

## 目录结构

```
Computer-vision/
├── README.md                     # 项目说明与快速开始
├── requirements.txt              # Python 依赖
├── configs/                      # 默认配置及阶段基线
├── data/                         # 本地样本（不随仓库分发）
├── docs/                         # 架构、部署和验收说明
├── product-ui/                   # 产品界面、API 客户端与接口契约
├── scripts/                      # 推理、服务和环境工具
├── src/lqvc/                     # 配置、推理、视频 I/O 与本地 API
├── tests/                        # 任务状态自动化检查
├── weights/                      # 预训练权重（不入库）
└── outputs/                      # 本地处理结果（不入库）
```

## 可选扩展：质量分类

质量分类训练、数据审计和独立推理代码已从当前主项目移除。若未来需要论文复现或质量分组 SR 消融，再单独准备数据和权重，并作为独立扩展实现；详见 [可选扩展说明](docs/quality_classifier.md)。

身份识别实验的合成退化条件来自 `degrade.py`，每个样本的 QP 和缩放比例已知；第一版直接使用生成条件分组，不需要训练质量分类器。

## 快速开始

本机部署与环境预检步骤见 [docs/deployment.md](docs/deployment.md)。

```bash
pip install -r requirements.txt
# 另需系统安装 ffmpeg（带 libx265）

# 1) 生成六种退化条件
python scripts/simulate_degradation.py --input demo.mp4 --out_dir outputs/degraded

# 2) 独立运行人脸复原（需安装 CodeFormer 依赖并准备模型权重）
python scripts/run_pipeline.py --input demo.mp4 --config configs/face_baseline.yaml --output outputs/demo_face.mp4
python scripts/enhance_face_image.py --input data/samples/04.jpg --output outputs/demo_face.png

# 长视频逐帧流式处理，指定可用的 CUDA PyTorch 环境；--max-frames 可限制预览帧数
python scripts/enhance_face_video_stream.py --input demo.mp4 --output outputs/demo_face_gpu.mp4 --device cuda

# 3) 运行主路线（首次运行前先下载 SR 权重）
python scripts/run_pipeline.py --input outputs/degraded/demo_LD.mp4 --output outputs/demo_LD_enhanced.mp4

# 30帧短片端到端预览：SR → CodeFormer → Qwen 描述
python scripts/enhance_sr_face_video_stream.py --input demo.mp4 --output outputs/demo_full_preview.mp4 --max-frames 30 --caption --caption-max-frames 4 --caption-max-new-tokens 128

# 仅运行 Qwen2-VL 描述基线（首次运行会下载模型）
python scripts/run_pipeline.py --input demo.mp4 --config configs/caption_baseline.yaml
```

流式脚本逐帧处理视频以控制处理过程中的内存占用。可以用 `--start-frame` 和 `--end-frame` 指定任意连续片段，帧号从 0 开始且包含终点；单帧处理将两者设为同一个帧号。SR 与 SR + CodeFormer 入口默认处理所选区间中的 30 帧，增加 `--all-frames` 会处理整个所选区间（不指定终点时处理到视频末尾）；CodeFormer 单独入口默认处理到区间末尾，可用 `--max-frames` 限制。输出音轨会从选定起点截取并与处理后的视频同步；系统需安装同时包含 `ffmpeg` 和 `ffprobe` 的 FFmpeg 发行版。通用内存管线的有界化仍在后续实施。

## 当前状态

- [x] 目录骨架、配置、退化模拟、视频 I/O
- [x] 初步工程化：配置校验、视频写入校验、运行清单与阶段耗时记录
- [x] P1 Qwen2-VL 描述基线接口与均匀抽帧
- [x] CodeFormer 单帧/视频帧人脸检测、对齐、复原和贴回
- [x] CodeFormer 视频流式 GPU 处理入口，支持限制预览帧数
- [x] 主路线固定为单一 SR + CodeFormer + Qwen2-VL，不依赖质量分类
- [x] 本机部署说明、描述依赖清单与环境预检脚本
- [x] SR、CodeFormer 与 Qwen2-VL 的 30 帧 CUDA 短片串联
- [x] 本地产品 UI/API：选区提交、任务进度、取消/重试、结果对比与任务记录恢复
- [x] 产品 API/UI 可选匿名人脸轨迹：沿用选定区间、展示轨迹摘要并下载逐帧/汇总 JSONL；权重就绪时可用，识别阈值待数据校准
- [x] 变帧率片段处理：按所选时间范围检查 PTS，使用无损 CFR 临时片段进入增强流程，并保留音轨
- [x] 产品媒体错误处理：无法解码的上传返回明确的 422 `invalid_video` 错误
- [x] 视频身份识别目标、图库/查询集划分、退化条件和指标协议（P0）
- [x] JSONL 身份清单校验器（数据集建设进行中）
- [x] 视频抽帧与人工身份/轨迹标注模板（真值尚待人工标注）
- [x] 人工标注 CSV 到校验后 JSONL manifest 的转换入口（真实标注数据尚待准备）
- [x] embedding gallery 余弦匹配与显式 unknown 阈值（仅合成向量测试）
- [x] YuNet + SFace 单帧人脸特征提取（本地模型；单图 smoke test）
- [x] embedding + IoU 短间隔视频内匿名轨迹关联（合成向量测试）
- [x] 实现可选的 embedding 长间隔/跨镜头轨迹重连（合成向量测试；真实门槛待标注视频校准）
- [x] 汇总每条轨迹的多帧 embedding，输出轨迹级 gallery 结果和观测帧数
- [x] 实现 1:1 验证和 1:N 检索指标函数（仅合成数据测试，未报告真实结果）
- [x] 实现 IDF1 / ID Switch 指标核心（输入需为逐帧已匹配的 GT/pred 轨迹对）
- [x] 实现从 manifest + 视频预测 JSONL 计算轨迹指标的 CLI（真实指标待标注数据）
- [x] 实现从 manifest 提取 gallery/probe embedding 并计算身份验证/检索指标的 CLI（真实指标待标注数据）
- [ ] 建立带身份与轨迹真值的图库/视频验证集
- [x] 接入单帧身份嵌入和图库匹配基线（真实效果待数据）
- [ ] 在标注视频上验证轨迹关联与跨镜头重连，并报告 IDF1 / ID Switch
- [ ] 报告单帧 1:1 / 1:N 和跨画质身份识别指标
- [ ] 比较原始低质量输入与 CodeFormer 复原后的识别效果
- [ ] P3 时序稳定处理与复原效果评测；GFPGAN 暂未接入
- [ ] S2VT 论文基线与指标评测脚本
- [ ] 可选部署强化：长时负载与取消、跨浏览器交互和完整模型组合压力测试（不阻塞本机单用户 MVP）

产品界面和本地 API 服务入口见 [product-ui/README.md](product-ui/README.md)。在本地环境中运行 `.\.venv\Scripts\python.exe scripts\serve_product.py`，浏览器打开 `http://127.0.0.1:8000`；API 任务可提交选定视频区间并调用现有流式推理脚本。

产品界面的任务恢复、媒体兼容性和 GPU 队列验收方式见 [产品化验收与压力测试](docs/product_readiness.md)。

详细阶段安排、评测指标、风险应对见 [docs/project_plan.md](docs/project_plan.md)。
