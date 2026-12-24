# 固定 SR 基线

## 实现

主路线采用官方预训练 `RealESRGAN_x2plus`，输入为 OpenCV BGR `uint8` 图像，输出保持 BGR 并放大到 2 倍。视频按帧顺序独立处理；该模型不提供时序一致性。实现使用 `codeformer-pip` 随包提供的 RRDBNet 和 RealESRGANer，因此没有新增 Python 依赖。

默认配置使用 CUDA；检测到 CUDA 时自动启用 FP16，并使用 400 像素 tile、40 像素 tile pad。显存不足时可在 `configs/default.yaml` 降低 `tile`，设为 0 会关闭分块。

## 权重

权重来自 [Real-ESRGAN v0.2.1 官方发布](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1)。在仓库根目录运行：

```powershell
.\.venv\Scripts\python.exe scripts\download_sr_weights.py
```

默认保存到 `weights/RealESRGAN_x2plus.pth`。本机已下载 67,061,725 bytes，SHA256 为 `49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb`。脚本使用临时文件完成下载后再替换目标文件，并打印文件大小和 SHA256。权重位于 Git 忽略目录，不会被提交。

## 单图推理

```powershell
.\.venv\Scripts\python.exe scripts\enhance_sr_image.py --input data\samples\sample01.jpeg --output outputs\sr\sample01_x2.png
```

可通过 `--device`、`--weights` 覆盖配置。主流程通过 `LQVCPipeline` 使用固定的 Real-ESRGAN 模型，不做质量分类或质量组路由。

## 视频短片预览

预览入口按流读取视频，并默认只处理前 30 帧，避免将整段视频载入内存：

```powershell
.\.venv\Scripts\python.exe scripts\enhance_sr_video_stream.py --input "data\samples\sample-Mine - Taylor Swift.mp4" --output outputs\sr\preview_x2.mp4 --max-frames 30
```

`--frame-step` 可隔帧采样；输出帧率按采样间隔相应调整。处理后会将源音轨复用到输出；需要 FFmpeg/ffprobe 在 `PATH` 中。
可用原视频中的 0 起始帧号选择任意区间，起止帧都包含在结果里。下面从第 1200 帧处理到第 1499 帧：

```powershell
.\.venv\Scripts\python.exe scripts\enhance_sr_video_stream.py --input "data\samples\sample-Mine - Taylor Swift.mp4" --output outputs\sr\segment.mp4 --start-frame 1200 --end-frame 1499 --all-frames
```

只处理一个指定帧时，将 `--start-frame` 和 `--end-frame` 设为相同数字。若未指定 `--all-frames`，仍最多处理从起点开始的 30 个采样帧。`--frame-step` 从所选起点开始计数。音轨从起始帧对应的时间点截取，并按输出片段时长同步裁切。

## SR + CodeFormer 串联预览

该入口按帧流式执行 SR → CodeFormer，不会加载 Qwen 或质量分类器；默认最多处理 30 帧，并检查两阶段的帧尺寸与数据类型。要处理整个输入视频，可传 `--all-frames`：

```powershell
.\.venv\Scripts\python.exe scripts\enhance_sr_face_video_stream.py --input "data\samples\sample-Mine - Taylor Swift.mp4" --output outputs\sr_face\preview.mp4 --max-frames 30
```

例如增加 `--start-frame 1200 --end-frame 1499 --all-frames` 可处理视频中间的这段 300 帧。起止帧都包含；单帧处理时两个参数设成相同值。`--frame-step 2` 会从所选起点开始隔帧取样。音轨也会按选定起点和输出长度截取。

脚本会在输出旁生成 JSON 运行清单；可用 `--manifest path\to\run.json` 指定位置。清单记录设备、输入输出元数据、帧数、阶段耗时和音轨处理状态。模型加载、视频读写、帧处理或音轨复用失败时也会写失败清单；Ctrl+C 会标记为取消并清理未完成视频。

配置启用描述模型时，可以追加 `--caption`。脚本会均匀抽取增强后的帧，并在描述阶段前释放 SR 与人脸模型，降低显存占用。Qwen 权重未缓存时，首次运行会访问 Hugging Face 下载模型。

若 SR + CodeFormer 预览已经生成，可单独运行描述阶段，不必重新做两段增强：

```powershell
.\.venv\Scripts\python.exe scripts\caption_video.py --input outputs\sr_face\sample-Mine_sr_face_preview30.mp4 --max-frames 4 --max-new-tokens 128 --output outputs\sr_face\sample-Mine_caption_zh.json
```

结果 JSON 保存描述文本、采样时间戳、GPU 设备和模型加载/推理耗时。本机 CUDA 冒烟运行抽取 4 帧，模型加载约 26.6 秒，推理约 12.2 秒，生成了完整中文描述。

本机 CUDA 冒烟运行处理 30 帧，输出为 1708x960、23.976 fps；SR 阶段约 19.2 秒，CodeFormer 阶段约 28.2 秒。与同帧 SR-only 输出对比，18 帧有像素变化，尺寸、帧数和通道颜色保持正常。安装 FFmpeg 后复测 30 帧输出：视频 1.251 秒、音频 1.238 秒，时长差约 14 毫秒，清单记录音轨已保留。

## 当前限制

- 只实现 `realesrgan` + x2plus；RealViformer、BasicVSR++ 和 ERBN 仍未实现。
- 目前没有自动质量分类或模型路由。
- 主路线 `LQVCPipeline` 仍将整段帧加载到内存；三条独立视频流入口支持从指定帧开始处理任意区间。长时间任务的恢复和变帧率音画同步还未验收。
- 本机 CUDA 冒烟运行：样例图 903x843 → 1806x1686；单命令 SR + CodeFormer + Qwen 连续处理 30 帧，输出 1708x960、23.976 fps，Qwen 均匀使用其中 4 帧。实测 SR 20.5 秒、CodeFormer 29.8 秒、Qwen 加载 15.8 秒、描述 11.8 秒，总计约 87.7 秒。
