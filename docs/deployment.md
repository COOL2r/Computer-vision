# 本机部署（初步）

当前可独立部署 Qwen2-VL 描述基线和 CodeFormer 人脸复原基线。质量分类网络与全局 SR 推理仍未实现，因此完整默认管线尚不能端到端运行。

## 1. 创建虚拟环境

在仓库根目录用 PowerShell 执行：

```powershell
python -m venv --system-site-packages .venv
```

当前开发机已有 CPU 版 PyTorch、OpenCV、PyYAML 和 Pillow；`--system-site-packages` 让虚拟环境复用这些已安装包。后续命令直接使用 `.venv\Scripts\python.exe`，避免 PowerShell 执行策略影响虚拟环境激活。换机器部署时，仍需先安装匹配机器的 PyTorch 和基础依赖。

## 2. 安装 PyTorch 和描述依赖

先按机器的 CPU/CUDA 环境选择并安装 PyTorch，再安装本项目的描述依赖：

```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-caption.txt
```

PyTorch 安装命令需按目标机器选择，参考 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)。CPU 可以用于验证流程，但多帧视觉模型推理会较慢。当前 `caption_baseline.yaml` 使用 CPU，适配本次检测到的 CPU-only PyTorch；如果换成 CUDA 环境，应把 `project.device` 改为 `cuda`。描述模型首次加载时会从 Hugging Face 获取权重；应确保网络可访问并预留模型缓存空间。

## 3. 预检

```powershell
.venv\Scripts\python.exe scripts\check_environment.py --config configs\caption_baseline.yaml
```

该命令检查 Python 包、CUDA 可见性、ffmpeg/libx265，并指出配置里启用但尚未实现的阶段。基线配置通过预检后，才表示具备加载 Qwen2-VL 的软件条件；仍需真实视频才能验证端到端推理。

## 4. 运行描述基线

```powershell
.venv\Scripts\python.exe scripts\run_pipeline.py --input path\to\video.mp4 --config configs\caption_baseline.yaml
```

默认从视频时间轴均匀抽取最多 16 帧。运行会输出描述和 JSON 清单；清单默认保存在 `outputs/run-manifests/`。也可以用 `--manifest path\to\run.json` 指定清单位置。

## 5. 当前环境预检快照

本机 `.venv` 已安装描述依赖，Qwen2-VL 模型类及 `qwen-vl-utils` 可以导入，环境预检通过。该环境使用 Python 3.13.12 和 CPU 版 PyTorch，没有 CUDA；因此模型推理可尝试运行，但速度会较慢。Qwen2-VL 权重尚未下载，首次实际推理仍需要网络和足够的磁盘空间。ffmpeg 未安装，只影响退化数据生成，不影响描述基线。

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

`face_baseline.yaml` 只启用人脸复原，跳过尚未接入的质量分类、全局 SR 和描述模块。该配置默认使用 CPU；CPU 可运行但处理速度取决于视频分辨率和时长。
