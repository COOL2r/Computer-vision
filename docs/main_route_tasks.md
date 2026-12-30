# 主路线任务清单（不含质量分类）

## 当前研究范围（2026-12-30）

当前研究主线为不同画质条件下的视频人脸身份识别，并评估现有复原模块对身份识别的影响。已完成的固定 SR → CodeFormer → Qwen2-VL 链路继续作为工程基线和可选复原/描述分支。

质量分类与质量组 SR 路由继续保留为独立实验，不作为身份识别或当前增强基线的依赖。合成退化的条件标签从 `degrade.py` 直接取得。

## 当前身份识别主线

- [x] 固定视频内匿名身份关联与登记图库匹配的范围定义；无图库时不输出真实姓名。
- [x] 定义 gallery/probe、身份/轨迹标注、HO/MO/LO/HD/MD/LD 条件及评测指标，见 [identity_recognition_protocol.md](identity_recognition_protocol.md)。
- [x] 实现 JSONL 清单字段、六条件参数和媒体路径校验：`scripts/validate_identity_manifest.py`。
- [x] 实现按间隔抽帧和人工标注 CSV 模板：`scripts/extract_identity_frames.py`。
- [x] 实现人工标注 CSV 转 JSONL manifest 并在写出前校验：`scripts/convert_identity_annotations.py`。
- [ ] （暂缓，等待数据）建立有身份真值和轨迹真值的图库与视频验证集。
- [x] 实现 L2 归一化、按身份聚合原型、余弦匹配和显式拒识阈值：`src/lqvc/identity_matcher.py`。
- [x] 接入本地 YuNet 检测和 SFace 特征提取；模型下载有 SHA-256 校验，样例图 smoke test 输出一个 128 维特征。
- [x] 将 gallery 1:N 帧级匹配接入视频 CLI；真实图库和拒识阈值验证待数据。
- [x] 实现 1:1 AUC / EER / TAR@FAR 与 1:N Rank-1 / Rank-5 / mAP 计算：`src/lqvc/identity_metrics.py`。
- [x] 实现按 manifest 的 gallery/probe 特征提取和身份评测 CLI，验证划分校准 FAR 阈值、测试划分复用显式阈值：`scripts/evaluate_identity.py`。
- [x] 实现基于逐帧空间匹配对的 IDF1 和 ID Switch 计算核心。
- [x] 实现按逐帧 bbox IoU 对齐 GT/pred 并输出 IDF1 / ID Switch 的评测 CLI：`scripts/evaluate_video_tracks.py`。
- [ ] 在真实验证集上校准拒识阈值并报告跨画质单帧匹配指标。
- [x] 实现基于人脸框 IoU 与 SFace embedding 的短间隔轨迹关联、轨迹级 embedding 汇总和流式 CLI：`src/lqvc/identity_tracker.py`、`src/lqvc/identity_aggregation.py`、`scripts/track_video_faces.py`。
- [x] 实现可选的 embedding 长间隔/跨镜头重连；使用余弦阈值、间隔上限和歧义 margin 控制匹配。
- [ ] 在标注视频上校准重连门槛并验证轨迹级身份聚合、IDF1 / ID Switch。
- [ ] 对原始退化帧、CodeFormer 复原帧和可选 SR + CodeFormer 帧做身份识别消融。
- [x] 将匿名轨迹基线接入本地 API/UI：独立阶段、按所选帧区间运行、显示轨迹/检测计数并下载 JSONL；长间隔重连默认关闭，可实验开启；真实身份效果与阈值校准仍待标注数据。

合成向量单测只验证匹配和轨迹逻辑，不代表真实人脸识别或跟踪精度；重连阈值校准、轨迹效果验证和跨画质指标等待数据准备后继续。

## 已有增强与描述链任务状态

- [x] 在 `configs/default.yaml` 关闭质量分类。
- [x] 将 SR 路由设为 `single`，避免依赖质量分类标签。
- [x] 关闭人脸增强的质量门控，让 CodeFormer 独立处理检测到的人脸。
- [x] 更新架构、部署和快速开始文档，说明主路线与论文质量分类实验的区别。
- [x] 实现固定 SR 模型加载、单帧推理和图像 CLI；当前支持 RealESRGAN_x2plus。
- [x] 从官方 v0.2.1 发布下载权重到 Git 忽略的 `weights/` 目录。
- [x] 增加限帧的流式 SR 视频预览入口。
- [x] 为流式 SR 与 SR → CodeFormer 入口增加 `--all-frames`，可处理到输入结束；合成 3 帧视频回归验证通过。
- [x] 为 SR、CodeFormer 和 SR → CodeFormer 视频流入口增加任意起止帧选择；支持单帧、任意中段和区间内全量处理，并按起点与片段时长同步裁切音轨。
- [x] 在 CUDA 上处理样例图和 30 帧视频预览；输出尺寸符合 2x，帧数与通道颜色检查通过。
- [x] 增加 SR → CodeFormer 流式串联入口；CUDA 处理 30 帧，检查尺寸、帧数、颜色和阶段耗时。
- [x] 给串联短片入口增加 JSON 运行清单，并让环境预检识别已实现的 Real-ESRGAN 权重状态。
- [x] 给串联入口增加可选 Qwen 描述阶段和增强帧时间戳采样。
- [x] 增加对已增强视频单独生成描述和耗时清单的入口。
- [x] 下载并 SHA256 校验 Qwen2-VL 权重；在 CUDA 上离线完成 4 帧描述，保存 JSON 结果。
- [x] 完成短片端到端运行，单命令处理 30 帧并运行 Qwen 描述；记录 SR 20.5 秒、CodeFormer 29.8 秒、Qwen 加载 15.8 秒、描述 11.8 秒及 JSON 清单。
- [x] 在通用管线和流式视频入口接入源音轨复用与原子输出；30 帧样例实测音轨保留，音视频时长差约 14 毫秒。
- [x] 串联预览在模型加载、帧处理、音轨复用或中断时清理未完成视频并写入失败/取消清单。
- [x] 产品 API 的变帧率区间按 PTS 选择并转为无损 CFR 工作片段；含/无音轨短样本通过，损坏视频明确返回 422。
- [x] 三个短 SR 任务连续入队并按序完成；任务状态、VFR 选区和无效视频回归共 5 项通过。
- [x] 本机单用户 MVP 验收：核心模型链、任意区间 API、VFR/音轨样本、片尾区间和最后一帧均已跑通；基础 SR 串行队列及 5 项回归通过。

## 可选部署强化（不阻塞本机 MVP）

- [ ] 长时间大区间的内存、临时磁盘和取消/重试边界。
- [ ] 不同音轨起始时间及更多容器/编码组合。
- [ ] 完整 SR + CodeFormer + Qwen 队列压力和跨浏览器交互。

## 当前可直接运行的功能

- CodeFormer 图像和逐帧视频增强已有代码与本地权重。
- `scripts/enhance_face_video_stream.py` 支持流式处理和预览帧数上限；输出会尝试将源音轨复用到增强视频。
- `scripts/enhance_sr_face_video_stream.py` 已验证单命令 SR → CodeFormer → Qwen 短片流程；产品 API 的 VFR 短片、音轨同步和长视频片尾短选区也已验收。`scripts/run_pipeline.py` 仍会把整段视频载入内存；长区间内存行为和不同音轨起始时间列为部署强化项。

## 未来可选扩展

质量分类训练、评估、推理和数据审计代码已从当前项目移除。只有后续明确开展论文复现或质量分组消融时，才另行准备数据和模型实现；该扩展不会成为主路线运行的前置条件。
