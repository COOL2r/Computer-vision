# 本机部署（初步）

当前主路线不包含质量分类，配置为单一全局 SR、CodeFormer 人脸复原和 Qwen2-VL 描述。30 帧短片已通过单命令完成 SR → CodeFormer → Qwen CUDA 推理，总计约 87.7 秒，并生成视频和运行清单。视频入口现已接入 FFmpeg 源音轨复用；通用 `run_pipeline.py` 仍会把整段视频载入内存。

## 1. 创建虚拟环境

在新环境中于仓库根目录用 PowerShell 执行：

```powershell
python -m venv --system-site-packages .venv
```

本机项目 `.venv` 使用 Python 3.13.12 和 CUDA 版 PyTorch。后续命令使用 `.venv\Scripts\python.exe`，避免调用到系统中的其他 Python 环境。换机器时应新建独立虚拟环境，并先按目标 GPU 安装匹配的 PyTorch。

## 2. 安装 PyTorch 和描述依赖

先按机器的 CPU/CUDA 环境选择并安装 PyTorch，再安装本项目的描述依赖：

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-caption.txt
```

本机项目环境已安装 CUDA 版 PyTorch。新机器部署时，先从 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)选择对应的 CUDA wheel，再安装项目依赖。描述模型首次加载时会从 Hugging Face 获取权重；应确保网络可访问并预留模型缓存空间。默认主路线配置使用 CUDA。

视频输出保留原音轨和退化模拟需要 FFmpeg。Windows 可使用 Winget 安装：

```powershell
winget install --id Gyan.FFmpeg --exact
```

安装后重新打开终端，再运行预检以刷新 PATH。

## 3. 预检

```powershell
.venv\Scripts\python.exe scripts\check_environment.py --config configs\default.yaml
```

该命令按完整主路线检查 Python 包、CUDA 可见性、模型权重、ffmpeg/ffprobe、音轨复用能力和 libx265。预检通过表示具备加载模型的本地条件；真实音画同步仍要用输入视频验收。

## 4. 运行描述基线

```powershell
.venv\Scripts\python.exe scripts\run_pipeline.py --input path\to\video.mp4 --config configs\caption_baseline.yaml
```

默认从视频时间轴均匀抽取最多 16 帧。运行会输出描述和 JSON 清单；清单默认保存在 `outputs/run-manifests/`。也可以用 `--manifest path\to\run.json` 指定清单位置。

## 5. 当前环境预检快照

本机 `.venv` 为 Python 3.13.12、PyTorch CUDA 13.0 build，`torch.cuda.is_available()` 已确认可用，设备为 RTX 4060 Laptop GPU。Qwen2-VL-2B 权重已缓存且通过 SHA256 校验；离线描述推理已验证。Gyan FFmpeg 9.1 已安装并检测到 `ffmpeg`、`ffprobe`、`libx265`；30 帧输出实测源音轨成功复用。

## 6. 运行人脸复原基线

人脸模块使用 CodeFormer，配合 FaceLib 的 RetinaFace 检测和五点对齐。首次安装人脸依赖：

```powershell
.venv\Scripts\python.exe -m pip install codeformer-pip==0.0.4
```

从 [CodeFormer 官方发布页](https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth) 下载 `codeformer.pth`，放到仓库的 `weights\CodeFormer\codeformer.pth`。FaceLib 的检测与解析权重会在首次运行时下载到 `weights\facelib`。

```powershell
.venv\Scripts\python.exe scripts\check_environment.py --config configs\face_baseline.yaml
.venv\Scripts\python.exe scripts\enhance_face_image.py --input data\samples\04.jpg --output outputs\face_restored.png
.venv\Scripts\python.exe scripts\run_pipeline.py --input path\to\video.mp4 --config configs\face_baseline.yaml --output outputs\face_restored.mp4
```

`face_baseline.yaml` 只启用人脸复原，跳过全局 SR 和视频描述模块。主路线配置使用固定 SR + 人脸增强 + 视频描述，不包含质量分类。视频脚本现会尝试复用源音轨；需要 FFmpeg/ffprobe 可执行文件在 `PATH` 中。
