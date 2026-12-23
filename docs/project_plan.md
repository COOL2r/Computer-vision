# 项目框架安排：低质量视频增强与描述系统

> 制定日期：2026-12-22
> 参考论文：Le & Lee, "Quality Enhancement Based Video Captioning in Video Communication Systems", IEEE Access 2024

## 1. 项目目标

构建一个端到端系统：

- **输入**：低质量视频（HEVC 压缩、低分辨率、含人脸）
- **处理**：质量评估 → 全局增强 → 人脸增强 → 视频描述
- **输出**：增强后的视频 + 自然语言描述

与参考论文的关系：沿用其"质量分类 → 自适应超分 → 视频描述"三段式框架，
在此基础上新增**图像级人脸增强分支**（论文未涉及），并将描述网络升级为视频大模型。

## 2. 系统架构

```
原始视频帧
   │
   ▼
[1 质量分类 QualityClassifier] ──► high / medium / low
   │
   ▼
[2 全局超分 SuperResolver]（Real-ESRGAN / RealViformer / ERBN，2×）
   │
   ├── 无脸 / 高质量帧（门控跳过）──────────────────┐
   │                                                │
   └► [3 人脸增强 FaceEnhancer]                     │
        RetinaFace 检测 → 5 点对齐 512×512 → CodeFormer → 逆仿射+羽化贴回
                                                       │
                                                       ▼
[4 视频描述 VideoCaptioner]（Qwen2-VL / S2VT）──► 文字描述 + 增强视频
```

阶段说明：

| # | 阶段 | 输入 → 输出 | 关键设计 |
|---|---|---|---|
| 1 | 质量分类 | 帧 → high/medium/low | 64×64 patch，N=5 patch 投票；也可替换为连续 IQA 分数 |
| 2 | 全局超分 | 帧 → 2× 增强帧 | Real-ESRGAN（单帧基线）/ RealViformer（时序）/ ERBN（论文复现） |
| 3 | 人脸增强 | 帧 → 人脸区域复原后的帧 | RetinaFace 检测 → 5 点对齐 → CodeFormer → 逆仿射 + 羽化贴回；按配置做质量门控 |
| 4 | 视频描述 | 帧序列 → 文本 | Qwen2-VL-2B（中文）/ S2VT（论文基线） |

## 3. 目录结构与模块职责

```
low_quality_video_system/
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
    ├── quality_classifier.py     # 阶段 1 接口（TODO）
    ├── sr_enhancer.py            # 阶段 2 接口（TODO）
    ├── face_enhancer.py          # 阶段 3 CodeFormer 推理实现
    └── captioner.py              # 阶段 4 接口（TODO）
```

接口约定：

- `QualityClassifier.classify_video(frames) -> list[str]`
- `SuperResolver.enhance_video(frames) -> list[ndarray]`
- `FaceEnhancer.enhance_video(frames, quality_labels=None) -> list[ndarray]`
- `VideoCaptioner.caption(frames, fps) -> str`
- `LQVCPipeline(config).run(video_path, save_path=None) -> {"caption", "frame_quality"}`

### 当前人脸分支实现范围

- 已实现：CodeFormer 权重加载；RetinaFace ResNet50/Mobile 检测；置信度和最小脸尺寸筛选；五点对齐、逐脸复原、逆仿射羽化贴回；有质量标签时可跳过 high 帧。
- 暂未实现：GFPGAN、跨帧跟踪/时序稳定、推理效果与速度评测。独立配置见 `configs/face_baseline.yaml`；模型权重需由部署者放入 `weights/`。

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
| P2 质量分类 + 全局增强 | 第 3–4 周 1/5–1/18 | 训练质量分类网络；接入 Real-ESRGAN/RealViformer；实现门控与随机条件评测 | 分类器权重 + 增强管线 + 随机条件对比 | 分类准确率 ≥ 90%；随机条件下描述指标提升 |
| P3 人脸增强分支 | 第 5 周 1/19–1/25 | 已接入 CodeFormer 检测/对齐/复原/贴回；待加时序稳定与消融评测 | face_enhancer.py + 消融结果 | 人脸裁剪 PSNR/IDS 提升，端到端描述指标不降 |
| P4 描述升级 | 第 6 周 1/26–2/1 | Qwen2-VL-2B 中文描述；与 S2VT 对比 | 描述模块 | 生成中文描述样例 |
| P5 系统集成与评测 | 第 7–8 周 2/2–2/15 | 全流程脚本、指标统计、消融实验、报告与演示 | 演示视频 + 报告 | 一条命令跑通全流程；消融表齐全 |
| P6 可选扩展 | 第 9 周起 2/16 起 | KEEP 视频级人脸对比、ERBN 复现、PDVC 密集描述 | — | 视时间而定 |

## 6. 实验设计与评测指标

退化条件（与论文一致）：

- HO / MO / LO = 原分辨率 + HEVC QP 0 / 37 / 47
- HD / MD / LD = 0.5× 下采样 + HEVC QP 0 / 37 / 47
- Random = 六种条件随机混合

消融实验（核心结果表）：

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
| 训练耗时超出预期 | 进度延误 | 以预训练推理为主；训练仅做质量分类器（轻量）与必要微调 |

## 8. 下步行动（本周）

1. 安装依赖，确认 `ffmpeg -version` 有 libx265，跑通 `scripts/simulate_degradation.py`。
2. 下载 MSVD 与 DIV2K，按 `data/README.md` 放到对应目录。
3. 实现 P1：选定首个描述模型（建议先 Qwen2-VL-2B 快速出结果，再补 S2VT 基线）。
