# 项目框架安排：低质量视频增强与描述系统

> 制定日期：2026-12-22
> 参考论文：Le & Lee, "Quality Enhancement Based Video Captioning in Video Communication Systems", IEEE Access 2024

> **当前范围说明（2026-12-30）：**当前研究主线已调整为视频人脸身份识别及跨画质评估；本文件中的“超分 → 人脸增强 → 视频描述”路线作为已完成的工程基线保留。新目标的数据协议见 [identity_recognition_protocol.md](identity_recognition_protocol.md)，实施状态以 [implementation_roadmap.md](implementation_roadmap.md) 为准。质量分类训练仍为可选扩展。

## 1. 已完成基线与当前项目目标

### 已完成的增强与描述基线

仓库已有一条低质量视频增强与描述链：固定全局超分 → CodeFormer 人脸增强 → Qwen2-VL 视频描述，输出增强视频和文本描述。该链路用于保留既有工程成果，也可在身份识别实验中作为复原输入消融。

### 当前研究目标

研究视频人脸在不同画质下的身份识别：建立身份图库和视频查询集，提取人脸身份特征，关联帧内/帧间轨迹并匹配身份；随后比较原始退化帧与现有复原分支对身份识别的影响。范围、数据字段、图库规则和验收指标见 [视频人脸身份识别协议](identity_recognition_protocol.md)。

没有带身份图库时只输出视频内匿名身份 ID；不能把检测框、人物 A/B 标签或人脸复原结果当成实名识别。

## 2. 已有增强/描述系统架构

```
原始视频帧
   │
   ▼
[1 全局超分 SuperResolver]（当前：Real-ESRGAN x2）
   │
   └► [2 人脸增强 FaceEnhancer]
        RetinaFace 检测 → 5 点对齐 512×512 → CodeFormer → 逆仿射+羽化贴回
                                                       │
                                                       ▼
[3 视频描述 VideoCaptioner]（当前：Qwen2-VL）──► 文字描述 + 增强视频
```

阶段说明：

| # | 阶段 | 输入 → 输出 | 关键设计 |
|---|---|---|---|
| 1 | 全局超分 | 帧 → 2× 增强帧 | 当前使用 Real-ESRGAN x2 |
| 2 | 人脸增强 | 帧 → 人脸区域复原后的帧 | RetinaFace 检测 → 5 点对齐 → CodeFormer → 逆仿射 + 羽化贴回 |
| 3 | 视频描述 | 帧序列 → 文本 | 当前使用 Qwen2-VL-2B 中文描述 |

## 3. 目录结构与模块职责

```
Computer-vision/
├── README.md
├── requirements.txt
├── configs/default.yaml          # 各阶段开关与模型选择
├── data/                         # 数据集
├── weights/                      # 预训练权重
├── outputs/                      # 退化视频 / 增强结果
├── docs/project_plan.md          # 本文档
├── scripts/
│   ├── simulate_degradation.py   # 六种退化条件生成
│   └── run_pipeline.py           # 端到端入口
└── src/lqvc/
    ├── config.py                 # 配置加载
    ├── degrade.py                # HEVC QP + 下采样模拟（已实现）
    ├── io.py                     # 视频读写（已实现）
    ├── pipeline.py               # 四阶段编排
    ├── sr_enhancer.py            # 全局超分
    ├── face_enhancer.py          # CodeFormer 推理实现
    └── captioner.py              # 视频描述
```

接口约定：

- `SuperResolver.enhance_video(frames) -> list[ndarray]`
- `FaceEnhancer.enhance_video(frames) -> list[ndarray]`
- `VideoCaptioner.caption(frames, fps) -> str`
- `LQVCPipeline(config).run(video_path, save_path=None) -> {"caption", "run_id"}`

### 当前人脸分支实现范围

- 已实现：CodeFormer 权重加载；RetinaFace ResNet50/Mobile 检测；置信度和最小脸尺寸筛选；五点对齐、逐脸复原、逆仿射羽化贴回。
- 暂未实现：GFPGAN、轨迹时序稳定、推理效果与速度评测和真实身份图库。YuNet + SFace 特征提取、embedding 匹配、短间隔关联与可选长间隔/跨镜头重连核心已实现；重连门槛需用验证视频校准。权重可通过 `scripts/download_identity_models.py` 获取。独立配置见 `configs/face_baseline.yaml`。

## 4. 数据、模型与依赖

| 用途 | 资源 |
|---|---|
| 描述数据集 | MSVD（1970 片段，MSVD 镜像）；可选 MSR-VTT |
| 超分训练/测试 | DIV2K（800 训练图）；Set5/Set14/B100/Manga109/Urban100 |
| 全局超分权重 | Real-ESRGAN x2plus / RealViformer |
| 人脸复原权重 | CodeFormer（FaceLib 提供 RetinaFace 检测与五点对齐） |
| 描述模型 | Qwen2-VL-2B-Instruct（或 VideoLLaMA2 / S2VT 基线） |
| 外部工具 | ffmpeg + libx265（退化模拟） |

硬件约束：16GB 内存、8GB 独立显存 → 以预训练推理为主、优先轻量模型；训练时控制 batch 与分辨率。

## 5. 阶段计划（里程碑）

从 2026-12-22 起，共约 8 周：

| 阶段 | 时间 | 主要任务 | 交付物 | 验收标准 |
|---|---|---|---|---|
| P0 环境与数据 | 第 1 周 12/22–12/28 | 装依赖、验证 ffmpeg/libx265、下载 MSVD 与 DIV2K、跑退化脚本 | 环境 + 数据 + 6 种退化视频 | 六条件视频可生成，QP 越大画质越差 |
| P1 退化影响基线 | 第 2 周 12/29–1/4 | 接入首个描述模型（Qwen2-VL 或 S2VT），评测六条件 | 复现 Table III 趋势的结果表 | LO/LD 指标明显低于 HO/HD |
| P2 固定 SR 主路线 | 第 3–4 周 1/5–1/18 | 接入预训练 Real-ESRGAN，完成固定模型推理 | 可运行的全局超分模块 | 输出尺寸与帧数正确 |
| P3 人脸增强分支 | 第 5 周 1/19–1/25 | 已接入 CodeFormer 检测/对齐/复原/贴回；待加时序稳定与消融评测 | face_enhancer.py + 消融结果 | 人脸裁剪 PSNR/IDS 提升，端到端描述指标不降 |
| P4 描述升级 | 第 6 周 1/26–2/1 | Qwen2-VL-2B 中文描述；与 S2VT 对比 | 描述模块 | 生成中文描述样例 |
| P5 系统集成与评测 | 第 7–8 周 2/2–2/15 | 全流程脚本、指标统计、消融实验、报告与演示 | 演示视频 + 报告 | 一条命令跑通全流程；消融表齐全 |
| P6 可选扩展 | 第 9 周起 2/16 起 | KEEP 视频级人脸对比、ERBN 复现、PDVC 密集描述 | — | 视时间而定 |

## 6. 实验设计与评测指标

退化条件（与论文一致）：

- HO / MO / LO = 原分辨率 + HEVC QP 0 / 37 / 47
- HD / MD / LD = 0.5× 下采样 + HEVC QP 0 / 37 / 47
- Random = 六种条件随机混合

以下消融表来自初始视频描述研究设想；当前身份识别评测协议以 [identity_recognition_protocol.md](identity_recognition_protocol.md) 为准。带质量分类的条件属于未来可选论文复现，不是当前项目验收项：

| 配置 | 质量分类 | 全局超分 | 人脸增强 | 描述器 | 说明 |
|---|---|---|---|---|---|
| A 原始输入 | - | - | - | 基线描述器 | 下界 |
| B + 质量分类 | ✓ | - | - | 同上 | 仅分类 |
| C + 全局增强 | ✓ | ✓ | - | 同上 | 论文主方法对比 |
| D + 人脸增强（全帧） | ✓ | ✓ | ✓ | 同上 | 人脸分支收益 |
| E + 人脸增强（门控） | ✓ | ✓ | ✓ 门控 | 同上 | 效率对比 |
| F 换视频大模型 | ✓ | ✓ | ✓ | Qwen2-VL | 系统最终方案 |

评测指标：

- 视频增强：PSNR / SSIM / LPIPS（每帧均值）
- 人脸：裁剪区域 PSNR / SSIM / LPIPS；身份相似度 IDS（ArcFace 余弦）；帧间闪烁 σ_IDS、σ_AKD
- 视频描述：BLEU-4 / METEOR / ROUGE-L / CIDEr（pycocoevalcap）
- 效率：单帧耗时、显存峰值、参数量

## 7. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| MSVD 原始链接失效 | 数据准备受阻 | 使用 Kaggle / HuggingFace 镜像（1970 片段） |
| 论文无官方代码、ERBN 细节缺失 | 无法逐数字复现 | 用预训练 Real-ESRGAN/RealViformer 作为全局增强主线，ERBN 仅作可选复现 |
| basicsr / facexlib 与新版 torchvision 不兼容 | 人脸分支跑不起来 | 固定依赖版本（按 CodeFormer 官方 requirements）或使用维护分支 |
| 8GB 显存不足（7B 模型 / 大 batch） | 无法运行 | 用 Qwen2-VL-2B 或 4-bit 量化；缩小 batch / 分段推理 |
| 人脸逐帧闪烁 | 视频观感差 | 关键点平滑 + 光流 EMA 融合；对比 KEEP |
| 训练耗时超出预期 | 进度延误 | 当前主路线使用预训练推理，不安排质量分类训练 |

## 8. 当前下步行动

以 [implementation_roadmap.md](implementation_roadmap.md) 为准：先完成音轨保留、长视频有界处理和失败恢复，再实现本地任务后端并连接产品界面。质量分类不在当前行动清单中。
