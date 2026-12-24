# 低质量视频增强与描述系统（Low-Quality Video Enhancement & Captioning）

课程项目：输入低质量视频（HEVC 压缩 / 低分辨率 / 含人脸），依次完成
**质量评估 → 全局增强 → 人脸增强 → 视频描述**，输出增强后的视频与文字描述。

参考论文：Le & Lee, *Quality Enhancement Based Video Captioning in Video
Communication Systems*, IEEE Access 2024（参考文献清单见 [docs/参考文献.md](docs/参考文献.md)）。
本系统在论文"质量分类 + 超分 + S2VT"三段式管线上，**新增图像级人脸增强分支**。

## 系统架构

工程模块边界、帧数据契约、错误处理、资源管理和演进顺序见 [docs/architecture.md](docs/architecture.md)。下图是功能流程；其中多个模型阶段仍为待实现接口。

```
输入视频
   │
   ▼
[配置校验 / 运行记录]
   │
   ▼
[视频解码 / 帧元数据]
   │
   ▼
[1 质量分类 QualityClassifier] ──► 标签与类别概率
   │
   ▼
[2 全局超分 SuperResolver]
   │
   ├── 无脸 / 高质量帧（门控跳过）──────────────────┐
   │                                                │
   └► [3 人脸增强 FaceEnhancer]                     │
        RetinaFace 检测 → 5 点对齐 512×512 → CodeFormer → 逆仿射+羽化贴回
                                                       │
                                                       ▼
[4 抽帧与视频描述 VideoCaptioner] ──► 文字描述
   │
   ▼
[视频写出 + 运行清单]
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
│   ├── implementation_roadmap.md # 当前实施顺序、交付物与验收门槛
│   ├── quality_classifier.md     # 质量分类输入协议、manifest 与命令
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

## 质量分类基线

质量分类代码、独立训练/评估/推理命令和 JSONL manifest 格式见 [docs/quality_classifier.md](docs/quality_classifier.md)。训练集和 checkpoint 当前尚未提供；分类命令需要先有训练好的权重，不能用随机初始化网络给出质量结论。

```bash
python scripts/train_quality_classifier.py --config configs/quality_baseline.yaml
python scripts/evaluate_quality_classifier.py --config configs/quality_baseline.yaml --manifest data/quality/test.jsonl --weights weights/quality_classifier/best.pth
python scripts/classify_quality.py --input data/samples/sample01.jpeg --weights weights/quality_classifier/best.pth
```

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

# 3) 运行完整管线（质量分类和全局超分仍待实现）
python scripts/run_pipeline.py --input outputs/degraded/demo_LD.mp4 --output outputs/demo_LD_enhanced.mp4

# 仅运行 Qwen2-VL 描述基线（首次运行会下载模型）
python scripts/run_pipeline.py --input demo.mp4 --config configs/caption_baseline.yaml
```

流式脚本逐帧处理长视频以控制内存；当前 OpenCV 输出不复制源音轨。

## 当前状态

- [x] 目录骨架、配置、退化模拟、视频 I/O
- [x] 初步工程化：配置校验、视频写入校验、运行清单与阶段耗时记录
- [x] P1 Qwen2-VL 描述基线接口与均匀抽帧
- [x] P3 CodeFormer 单帧/视频帧人脸检测、对齐、复原、贴回及质量标签门控
- [x] CodeFormer 视频流式 GPU 处理入口，支持限制预览帧数
- [x] P2 质量分类器网络、manifest 数据接口、训练/评估/推理脚本（未训练，暂无分类权重）
- [x] 本机部署说明、描述依赖清单与环境预检脚本
- [ ] P3 时序稳定处理与复原效果评测；GFPGAN 暂未接入
- [ ] S2VT 论文基线与指标评测脚本
- [ ] P2 真实数据准备、质量分类训练与质量分类/SR主流程验证
- [ ] P4 中文描述与系统集成

独立产品界面预览与前后端 API 契约见 [product-ui/README.md](product-ui/README.md)。该界面当前不连接推理后端。

详细阶段安排、评测指标、风险应对见 [docs/project_plan.md](docs/project_plan.md)。
