# 低质量视频增强与描述系统（Low-Quality Video Enhancement & Captioning）

项目处理低质量视频，主路线固定为
**全局超分 → 人脸增强 → 视频描述**，输出增强后的视频与文字描述。质量分类是未来可选扩展，不属于当前运行链路。

参考论文：Le & Lee, *Quality Enhancement Based Video Captioning in Video
Communication Systems*, IEEE Access 2024（参考文献清单见 [docs/参考文献.md](docs/参考文献.md)）。
本系统参考论文中的质量感知增强思路，并新增图像级人脸增强分支。当前主路线采用固定 SR 模型，不训练质量分类器。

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
[1 全局超分 SuperResolver]
   │
   └► [2 人脸增强 FaceEnhancer]
        RetinaFace 检测 → 5 点对齐 512×512 → CodeFormer → 逆仿射+羽化贴回
                                                       │
                                                       ▼
[3 抽帧与视频描述 VideoCaptioner] ──► 文字描述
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
│   ├── quality_classifier.md     # 未来可选扩展说明，不含可运行训练代码
│   └── 参考文献.md                # 参考文献清单
├── scripts/
│   ├── simulate_degradation.py   # 生成 HO/MO/LO/HD/MD/LD 六种退化条件
│   └── run_pipeline.py           # 端到端运行入口
└── src/lqvc/
    ├── config.py                 # 配置加载
    ├── degrade.py                # 退化模拟（HEVC QP + 下采样）
    ├── io.py                     # 视频读写
    ├── pipeline.py               # 主路线编排
    ├── sr_enhancer.py            # 全局超分
    ├── face_enhancer.py          # 人脸增强（新增）
    └── captioner.py              # 视频描述
```

## 可选扩展：质量分类

质量分类训练、数据审计和独立推理代码已从当前主项目移除。若未来需要论文复现或质量分组 SR 消融，再单独准备数据和权重，并作为独立扩展实现；详见 [可选扩展说明](docs/quality_classifier.md)。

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
- [ ] P3 时序稳定处理与复原效果评测；GFPGAN 暂未接入
- [ ] S2VT 论文基线与指标评测脚本
- [ ] P4 长视频边界、变帧率音画同步与产品级错误恢复

产品界面和本地 API 服务入口见 [product-ui/README.md](product-ui/README.md)。在本地环境中运行 `.\.venv\Scripts\python.exe scripts\serve_product.py`，浏览器打开 `http://127.0.0.1:8000`；API 任务可提交选定视频区间并调用现有流式推理脚本。

产品界面的任务恢复、媒体兼容性和 GPU 队列验收方式见 [产品化验收与压力测试](docs/product_readiness.md)。

详细阶段安排、评测指标、风险应对见 [docs/project_plan.md](docs/project_plan.md)。
