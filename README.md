# 低质量视频增强与描述系统（Low-Quality Video Enhancement & Captioning）

课程项目：输入低质量视频（HEVC 压缩 / 低分辨率 / 含人脸），依次完成
**质量评估 → 全局增强 → 人脸增强 → 视频描述**，输出增强后的视频与文字描述。

参考论文：Le & Lee, *Quality Enhancement Based Video Captioning in Video
Communication Systems*, IEEE Access 2024（参考文献清单见 [docs/参考文献.md](docs/参考文献.md)）。
本系统在论文"质量分类 + 超分 + S2VT"三段式管线上，**新增图像级人脸增强分支**。

## 系统架构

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
        检测 → 5 点对齐 512×512 → CodeFormer/GFPGAN → 逆仿射+羽化贴回
                                                       │
                                                       ▼
[4 视频描述 VideoCaptioner]（Qwen2-VL / S2VT）──► 文字描述 + 增强视频
```

## 目录结构

```
low_quality_video_system/
├── README.md
├── requirements.txt
├── configs/default.yaml          # 管线配置（各阶段开关、模型选择）
├── data/                         # 数据集（见 data/README.md）
├── weights/                      # 预训练权重（不入库）
├── outputs/                      # 退化视频 / 增强结果
├── docs/
│   ├── project_plan.md           # 项目框架安排与进度计划
│   └── 参考文献.md                # 参考文献清单
├── scripts/
│   ├── simulate_degradation.py   # 生成 HO/MO/LO/HD/MD/LD 六种退化条件
│   └── run_pipeline.py           # 端到端运行入口
└── src/lqvc/
    ├── config.py                 # 配置加载
    ├── degrade.py                # 退化模拟（HEVC QP + 下采样）
    ├── io.py                     # 视频读写
    ├── pipeline.py               # 四阶段编排
    ├── quality_classifier.py     # 阶段 1：质量三分类
    ├── sr_enhancer.py            # 阶段 2：全局超分
    ├── face_enhancer.py          # 阶段 3：人脸增强（新增）
    └── captioner.py              # 阶段 4：视频描述
```

## 快速开始

```bash
pip install -r requirements.txt
# 另需系统安装 ffmpeg（带 libx265）

# 1) 生成六种退化条件
python scripts/simulate_degradation.py --input demo.mp4 --out_dir outputs/degraded

# 2) 运行完整管线（需先实现各阶段 TODO）
python scripts/run_pipeline.py --input outputs/degraded/demo_LD.mp4 --output outputs/demo_LD_enhanced.mp4
```

## 当前状态

- [x] 目录骨架、配置、退化模拟、视频 I/O
- [ ] P1 描述基线（S2VT / Qwen2-VL）
- [ ] P2 质量分类网络 + 全局超分接入
- [ ] P3 人脸增强分支（检测 / 对齐 / 复原 / 贴回）
- [ ] P4 中文描述与系统集成

详细阶段安排、评测指标、风险应对见 [docs/project_plan.md](docs/project_plan.md)。
