# 视频人脸身份识别：范围与数据协议

> 状态：单帧特征提取、gallery 匹配、身份验证/检索评测 CLI 和视频轨迹评测 CLI 已实现；真实身份数据与真实效果验证待实施。
> 更新日期：2026-12-30

## 1. 项目目标

项目主目标调整为：**研究不同画质条件下的视频人脸身份识别，并评估人脸复原对识别效果的影响。** 输入为视频，输出为逐帧人脸检测结果、视频内稳定身份轨迹，以及可选的身份库匹配结果。

“身份”分为两层：

1. **视频内身份关联**：同一视频中，跨帧或跨镜头属于同一个人的检测结果使用同一个匿名 `identity_id`，例如 `person_001`。
2. **身份库识别**：将视频中的人脸轨迹与带标签的登记图库匹配，输出登记身份或 `unknown`。没有登记图库时，系统只输出匿名身份 ID，不推断现实姓名。

第一版研究闭环：固定登记图库和测试视频，在原始及受控退化条件下识别人物；再对相同输入运行现有复原链，比较复原前后的身份指标。当前的超分、CodeFormer 和视频描述能力保留为已完成的基线/辅助分支。

## 2. 当前代码基础与边界

### 已有、可复用

- `src/lqvc/degrade.py` 与 `scripts/simulate_degradation.py` 可按 HEVC QP 和缩放比例生成六种受控退化条件。
- `src/lqvc/face_enhancer.py` 已实现 RetinaFace 检测、五点对齐、CodeFormer 复原和贴回，可用作复原消融分支。
- `src/lqvc/sr_enhancer.py` 已实现 Real-ESRGAN x2，可作为可选的全局超分前处理。
- `src/lqvc/character_focus.py` 已有视频抽帧检测、匿名人物标签和相邻帧关联原型，可复用部分可视化或检测思路。
- `src/lqvc/face_embedding.py` 使用 OpenCV YuNet 检测五点并对齐、SFace 提取 128 维向量；模型通过 `scripts/download_identity_models.py` 下载并校验 SHA-256。
- `src/lqvc/identity_matcher.py` 已实现向量归一化、gallery 原型聚合、余弦匹配和显式 unknown 阈值；没有真实验证集校准阈值。
- `src/lqvc/identity_tracker.py` 已实现按检测框 IoU 和 embedding 相似度做短间隔、一对一关联，并可选用 embedding 对过期轨迹做长间隔/跨镜头重连；重连门槛尚未用真值数据校准。
- `src/lqvc/identity_aggregation.py` 将同一匿名轨迹的多帧向量做归一化均值，再输出一条轨迹级 gallery 结果；当前没有真值数据验证关联或聚合效果。
- `src/lqvc/identity_metrics.py` 已实现 1:1 AUC/EER/TAR@FAR、1:N Rank-1/Rank-5/mAP，以及基于逐帧已匹配轨迹对的 IDF1/ID Switch 函数；当前只有合成单测，没有真实评测结果。
- `scripts/evaluate_identity.py` 已实现按条件与划分提取 gallery/probe 特征并输出 1:1、1:N 指标；验证集可按 FAR 目标分别校准 1:1 pair 阈值和 1:N prototype 拒识阈值，测试集必须传入两个验证阈值。

### 尚未实现

- 真实身份图库和标注数据尚未建立；CodeFormer 的 RetinaFace 继续只用于复原支路的检测和对齐。
- 没有按身份标注的图库、查询集和视频轨迹真值。
- 跨镜头轨迹重连已有可选实现，但没有真实轨迹真值校准和评测；真实验证集阈值与身份效果结果待数据，现有端到端 CLI 尚未在带真值数据上运行。
- `character_focus.py` 的手工外观描述子和相邻帧贪心关联仅为描述原型，不作为身份识别准确率基线。

第一版不训练质量分类器。合成退化条件已知时直接使用生成条件作为实验标签；真实视频的自动质量估计另行立项。

当前模型文件来自 OpenCV Zoo：YuNet 检测模型采用 MIT 许可，SFace 识别模型目录采用 Apache 2.0 许可；模型文件保存在 Git 忽略的 `weights/identity/`，脚本按 SHA-256 验证文件内容。[YuNet 模型与许可](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)、[SFace 模型与许可](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)。

## 3. 受控画质条件

沿用仓库现有六条件。质量压缩等级与空间分辨率是两个独立实验因素：

| 条件 | HEVC QP | 缩放比例 | 解释 |
|---|---:|---:|---|
| HO | 0 | 1.0 | 原尺寸、高质量基线 |
| MO | 37 | 1.0 | 原尺寸、中等压缩 |
| LO | 47 | 1.0 | 原尺寸、强压缩 |
| HD | 0 | 0.5 | 半尺寸、高质量压缩基线 |
| MD | 37 | 0.5 | 半尺寸、中等压缩 |
| LD | 47 | 0.5 | 半尺寸、强压缩 |

每个退化样本必须能追溯到源视频、源帧号和条件设置。先报告这六种受控条件；姿态、光照、遮挡、运动模糊和镜头切换作为后续标注/分组因素，不与六条件混成一个质量标签。

## 4. 数据目录与清单

建议目录：

```text
data/identity/
├── gallery/                 # 登记图库裁剪图或其清单
├── videos/                  # 源视频与退化视频，本地数据不入 Git
└── annotations/
    ├── manifest.jsonl       # 每行一个人脸观测
    └── protocol.yaml        # 划分规则与条件定义
outputs/identity/            # 推理 JSON、汇总指标和可视化
```

`manifest.jsonl` 每行描述一个图库人脸或视频帧中的一个人脸观测。字段如下：

| 字段 | 类型/示例 | 含义 |
|---|---|---|
| `sample_id` | 字符串 | 唯一观测记录 ID |
| `media_id` | 字符串 | 源图像或源视频 ID |
| `media_path` | 字符串 | 相对 `data/identity/` 的媒体路径 |
| `role` | `gallery` / `probe` | 登记样本或查询样本 |
| `condition` | `HQ`、`HO`…`LD` | 已知实验条件；图库原图用 `HQ` |
| `qp` | 整数或 `null` | HEVC QP；图库原图为 `null` |
| `scale` | 数值 | 相对源画面的缩放比例 |
| `source_frame_index` | 整数或 `null` | 对应源视频的零起始帧号；静态图库图为 `null` |
| `timestamp_sec` | 数值或 `null` | 视频观测时间戳；静态图库图为 `null` |
| `identity_id` | `person_001` | 数据集内部身份标签，不填姓名 |
| `track_id` | 字符串或 `null` | 真实视频轨迹标签；图库样本为 `null` |
| `bbox_xyxy` | `[x1,y1,x2,y2]` 或 `null` | 在该媒体原始帧坐标系中的人脸框 |
| `split` | `train` / `validation` / `test` | 模型开发划分；纯预训练推理也要标注评测划分 |
| `tags` | 对象 | 可选姿态、光照、遮挡、镜头切换标签 |

示例：

```json
{"sample_id":"clip01_f0123_ld_face0","media_id":"clip01","media_path":"videos/clip01_LD.mp4","role":"probe","condition":"LD","qp":47,"scale":0.5,"source_frame_index":123,"timestamp_sec":5.13,"identity_id":"person_001","track_id":"clip01_track_01","bbox_xyxy":[102,48,178,137],"split":"test","tags":{"pose":"frontal","lighting":"normal","occlusion":"none","shot_id":"shot_03"}}
```

合成退化版本使用相同的 `media_id` 和 `source_frame_index`，条件写入 `condition`、`qp`、`scale`。`bbox_xyxy` 始终使用对应视频当前帧的原始像素坐标，不混用检测器内部缩放坐标。

清单字段和六条件参数由 `scripts/validate_identity_manifest.py` 校验：

```powershell
python scripts/validate_identity_manifest.py
python scripts/validate_identity_manifest.py --check-files
```

第一条校验 JSONL、字段类型、唯一 `sample_id` 和条件参数；第二条还检查媒体文件能否从 `data/identity/` 下找到。当前尚无身份真值数据，因此校验器建立了数据入口，不代表图库或验证集已经完成。

开始人工标注前，可用 `scripts/extract_identity_frames.py` 按时间间隔抽帧并生成 CSV 工作模板：

```powershell
python scripts/extract_identity_frames.py --input path/to/video.mp4 --media-id clip01 --sample-every-seconds 2
```

默认结果写入 `data/identity/annotation_work/clip01/`，包含抽样图片、帧索引和 `annotation_template.csv`。模板每帧先放一行；同一帧有多张脸时复制该行，为每张脸单独填身份、轨迹和原视频坐标系下的框。模板是人工工作文件，不是正式 manifest；VFR 视频的时间戳目前按帧号/FPS估算，正式标注时应以可靠 PTS 为准。

人工完成 probe 模板后，用 `scripts/convert_identity_annotations.py` 转成正式 manifest。必填标注行应包含身份 ID、轨迹 ID、四个框坐标、condition 和 split；`media_path` 可逐行写入，也可通过参数提供默认值。空白人脸行会跳过，输出会先通过 manifest schema 校验，再原子写入目标文件：

```powershell
python scripts/convert_identity_annotations.py --input data/identity/annotation_work/clip01/annotation_template.csv --output data/identity/annotations/manifest.jsonl --media-path videos/clip01_HO.mp4 --split validation
```

追加另一份 CSV 时加 `--append`；传入 `--check-files` 会同时检查引用的媒体文件是否存在。转换器也支持静态图库 CSV，每行至少提供 `media_id`、`media_path`、`identity_id` 和 `split`，可选提供目标人脸框：

```powershell
python scripts/convert_identity_annotations.py --role gallery --input data/identity/annotations/gallery.csv --output data/identity/annotations/manifest.jsonl --split test --append
```

图库记录自动固定为 HQ 原图协议；未提供 bbox 时，图片应只有一张可检测人脸。转换器不创建身份标签或轨迹真值，仍需人工完成标注。

## 5. 划分和图库协议

- `identity_id` 使用稳定的不透明编号；同一人物跨视频应使用同一 ID，前提是标注确实能确认身份。
- 对需要训练/微调的识别器，训练、验证、测试身份互斥。验证集用于阈值校准，测试集只用于最终报告。
- 对固定预训练识别器，测试身份可以登记到测试图库，但图库与查询必须来自不同帧段或不同拍摄片段；不得用查询帧本身或相邻重复帧登记。
- 先建立高质量图库，再用 HO/MO/LO/HD/MD/LD 视频人脸作为 probe，形成跨画质检索矩阵。
- 视频轨迹真值与身份标签分开：一个身份可以有多个 `track_id`；镜头切换后是否重连由模型决定，标注保留真实同一性。
- `unknown` 不作为真实身份写入数据清单；它是模型对图库外/低置信匹配的推理输出。

## 6. 评测协议

### 身份匹配

- 1:1 验证：ROC-AUC、TAR@FAR、EER。
- 1:N 图库检索：Rank-1、Rank-5；有多查询样本时报告 mAP。
- 指标函数见 `src/lqvc/identity_metrics.py`；gallery 外查询从 closed-set Rank-k/mAP 统计中排除并单独计数，开放集拒识另用 1:1 阈值指标评价。IDF1/ID Switch 函数接收逐帧已通过空间匹配的 GT/pred 轨迹对，不负责检测框分配。
- `scripts/evaluate_video_tracks.py` 从 probe manifest 和 `track_video_faces.py` 的 JSONL 读取框与 track ID，要求按 `media_id`、split 和画质条件筛选，再按每帧 IoU 做一对一检测匹配后调用 IDF1 / ID Switch。它不会自动把抽样帧以外的真值补入统计。
- `scripts/evaluate_identity.py` 对指定 split/condition 的 gallery 与 probe 提取 SFace 特征，报告 1:1 AUC、EER、TAR@FAR，以及按图库样本排名的 Rank-1、Rank-5 和 mAP。验证集分别校准 1:1 pair 阈值和 1:N 原型匹配拒识阈值；后者需要同时存在图库内和图库外 query。测试集运行强制复用 `--verification-threshold` 与 `--identity-threshold`，避免在测试集上重新选门槛。
- 先在验证划分上运行并记录输出阈值，再以同条件/协议在测试划分上复用该阈值：

```powershell
python scripts/evaluate_identity.py --manifest data/identity/annotations/manifest.jsonl --condition HO --split validation
python scripts/evaluate_identity.py --manifest data/identity/annotations/manifest.jsonl --condition HO --split test --verification-threshold 0.6 --identity-threshold 0.5
```

第二条两个数值仅作命令格式示例，必须替换为验证报告中对应的 pair 阈值和 1:N 身份阈值。若验证 query 没有图库外身份，CLI 仍输出 pair 验证阈值，但会将 1:N 拒识阈值标为未校准；目前没有真实 manifest 可供效果验证。
- 按 HQ/MO/LO/HD/MD/LD 分组报告，至少比较高质量图库到各条件 probe 的结果。

### 视频身份关联

- 在有轨迹真值的视频上报告 IDF1、身份切换次数和轨迹碎片数。
- `track_video_faces.py` 可选启用长间隔重连：设置 `--relink-embedding-threshold` 和大于 `--max-gap-frames` 的 `--relink-max-gap-frames`。它只比较过期轨迹更新后的 embedding，不使用跨镜头空间框；当 top-1 与次优候选的余弦差小于 `--relink-margin` 时拒绝连接。默认关闭，所有门槛需在 validation 上校准。
- 分开报告检测召回与身份识别指标，防止漏检被算成身份混淆。

### 复原影响

- 对相同 query 帧分别评估原始退化输入和 CodeFormer 复原结果；Real-ESRGAN + CodeFormer 作为独立可选消融。
- 复原前后使用相同识别器、图库和验证集阈值。
- 图像 PSNR/SSIM/LPIPS 可以作为复原指标，不能代替身份匹配指标。
- 先跑基线并记录置信区间/样本数，再与导师确认是否设定数值验收阈值；P0 不预设缺少依据的准确率目标。

## 7. 推理输出契约

`scripts/track_video_faces.py` 已可对视频逐帧抽样运行检测、特征提取、短间隔关联和可选长间隔重连。建议通过 `--media-id` 传入与 manifest 一致的媒体 ID；逐帧 JSONL 会记录该 ID。逐帧 JSONL 至少包含：`media_id`、`frame_index`、`timestamp_sec_estimate`、`bbox_xyxy`、`detection_score`、`track_id`、`predicted_identity_id`、`similarity`、`decision`、`condition`、`restoration_variant`。没有 gallery 时，`predicted_identity_id` 和 `similarity` 为 `null`，`decision` 为 `track_only`。视频级清单记录模型和权重 SHA-256、图库状态、关联门槛、条件、处理帧数、耗时和输出路径。

传入 `--gallery-manifest` 和 `--identity-threshold` 后，CLI 还会对每帧检测独立做 1:N 匹配，并在轨迹汇总 JSONL 中加入多帧向量均值的 gallery 结果。gallery 记录目前必须引用静态图片；没有 `bbox_xyxy` 时图片必须只检测到一张脸，多人图片需要提供框选目标。逐帧结果仍可能变化；轨迹级均值和阈值尚未用真实数据验证。

可用 `--sample-every-frames` 控制处理帧间隔，默认每 5 帧检测和提取一次特征；快速运动片段可调小间隔，静态片段可调大间隔。`--max-frames` 用于短时 smoke test；`max-gap-frames` 仍按源视频帧号计算。VFR 视频的时间戳目前按帧号/FPS估算。

身份向量属于中间特征：评测调试时可另存为受控产物；常规运行清单只保存匹配结果和分数。

## 8. P0 完成条件与下一步

P0 在以下内容落地后完成：

1. README、项目计划和路线图以视频身份识别为研究主线，并清楚标记现有增强/描述代码的状态。
2. 数据清单 schema、图库/查询规则、六种退化条件和评测指标在本文件中固定。
3. 数据集缺口明确记录，不把当前样例视频或匿名角色标签描述成已具备身份真值。

I1 数据与真值标注目前暂缓。数据准备完成后，先校准 I2 的图库拒识阈值和跨画质匹配指标，再验证 I3 轨迹关联、跨镜头重连和轨迹级指标。
