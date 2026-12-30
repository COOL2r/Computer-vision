# 实验报告：FocusedAD 角色聚焦描述在视频描述阶段（Qwen2-VL-2B）上的适配实现

> 日期：2026-12-28
> 参考论文：FocusedAD: Character-centric Movie Audio Description（arXiv:2504.12157，见 [参考文献.md](参考文献.md) 第 38 条）
> 相关模块：阶段 3 视频描述（`src/lqvc/captioner.py`、`src/lqvc/character_focus.py`）

## 摘要

导师提供的 FocusedAD 面向"角色中心的电影音频描述"。本实验在不联网下载新模型、不训练、8GB 显存的约束下，将其核心思想（角色感知 CPM、动态先验与动态指令模板 DPM、聚焦描述 FCM）适配到本项目阶段 3 的 Qwen2-VL-2B 描述器上，形成可开关的 **角色聚焦描述（character focus）** 实现，并在样例视频的 6 个片段上与原始基线做了对比。

主要结果：

- 6 个片段上，角色聚焦描述 **6/6** 都以"人物A / 人物B"的显式人物结构组织描述（基线 0/6），逐人物描述外貌、动作与互动；
- 每片段平均耗时从 2.91 s 增至 4.41 s（含角色感知 0.14–1.36 s），推理峰值显存从 5.04 GB 增至 5.15 GB（模型加载后 4.42 GB），8GB 显存余量充足；
- **前文先验（DPM 文本先验）在 2B 模型上无效**：加入上一片段描述后 6 个片段中 5 个输出与不加先验完全相同；
- **硬切镜头是失败场景**：clip04 中同一男主角被拆成两个角色（人物B/人物C），描述因此虚构了 4 人的空间关系，反而不如基线准确；
- 未实现的 FocusedAD 组件：可学习 soft prompt、SAM2 区域传播、真实身份识别（姓名/跨镜头身份合并，需 ArcFace/FaceNet 权重）、在 Storyboard-v2 上训练——原因均为离线环境与算力约束，列入后续工作。

该功能默认关闭（`configs/default.yaml` 中 `caption.character_focus: false`），不影响主路线既有行为。

## 1. 背景与目标

### 1.1 项目当前描述阶段

阶段 3 使用 `VideoCaptioner`（`src/lqvc/captioner.py`）：对增强后视频均匀抽取至多 `max_frames` 帧，配一条固定中文指令

> "以下图像是同一段视频按时间顺序抽取的帧，时间戳（秒）为 [...]. 请用简洁自然的中文概括主要事件及其先后变化，不要逐张说明，也不要补充画面中无法确认的信息。"

交给 Qwen2-VL-2B-Instruct 生成描述。实测（原 `outputs/sr_face/sample-Mine_caption_zh.json`）描述偏向泛化的场景叙述，不点名人物、不区分多个角色。

### 1.2 FocusedAD 的要点

- **Character Perception Module (CPM)**：FaceNet 人像聚类得到 character best query bank；MTCNN 检脸并按阈值匹配角色名；SAM2 式 memory bank 做双向区域传播得到角色 masklet。
- **Dynamic Prior Module (DPM)**：前文 AD + 字幕作文本先验；随角色数量变化的动态指令模板（0 / 1 / 多）；可学习 soft prompt。
- **Focused Caption Module (FCM)**：场景 token + 角色 token（mask pooling + 时序 token 合并）+ 文本 token 送入 LLM（Qwen2-7B）生成角色中心 AD。
- 依赖 Storyboard-v2（11,250 triplets）训练，并在 MAD-eval-Named、Cinepile-AD 上评测。

### 1.3 目标与约束

目标：在原项目内尽量复现 FocusedAD 的思想骨架，使描述阶段"以角色为中心"且可回退；约束：离线环境（Hugging Face 不可达，仅本地 Qwen2-VL-2B 缓存与 CodeFormer 附带的 RetinaFace 权重）、RTX 4060 Laptop 8GB、无带描述的标注数据。

## 2. FocusedAD 方法与本项目适配的映射

| FocusedAD 组件 | 原实现 | 本项目适配（training-free） | 状态 / 原因 |
|---|---|---|---|
| Character best query bank | FaceNet 128 维嵌入 + 类内/类间距离聚类 | **轻量外观描述子**（48×48 裁剪：HSV 12×4×4 直方图 + Lab 4×4 网格均值 + 9 档梯度方向直方图，共 249 维，L2 归一化）+ 相邻帧 IoU/相似度关联聚类 | 近似替代。本机无 ArcFace/FaceNet 权重且离线；Qwen2-VL 视觉塔特征也试验过，身份区分度不足（不同人余弦相似度 ~0.9，与同人重叠），未采用 |
| Character recognition（匹配姓名） | best query 距离阈值 τ=1.3 赋名 | 无姓名库 → 匿名标签 **人物A / 人物B / 人物C / 人物D**（最多 4 个） | 已实现（匿名化） |
| 双向时序区域传播 | SAM2 memory bank → masklet | 不做像素级 mask 传播；用**跨帧轨迹 + best-query 头像**表达角色 | 未实现（无 SAM2 权重，且描述阶段只用采样帧） |
| 动态指令模板 | 按角色数 0 / 1 / 多的模板 | **已实现**：0 人时与原基线指令完全一致；1 人 → 单人物模板；≥2 人 → 多人物模板 | 已实现 |
| Text prior（前文 AD + 字幕） | 前 3 条 AD + 字幕 | 可选 `prior_context`（上一片段描述，CLI `--prior-context` / `--prior-context-file`），在指令开头以"前文描述（同一视频上一片段）"注入 | 已实现，但实测无效果（见 5.3） |
| Soft prompt | 可学习向量 | 未实现（需训练且要改 LLM 输入嵌入） | 未实现 |
| Focused Caption Module | 角色 token 注入 LLM | Qwen2-VL-2B 输入 = 带彩色框和标签的视频帧 + 每个角色的 **best-query 参考头像** + 动态指令；无模型改动 | 已实现（提示级注入） |
| 训练数据 / 评测集 | Storyboard-v2 训练，MAD-eval-Named、Cinepile-AD 评测 | 未复现；改用样例视频 6 个片段的人工对照 + 文本代理指标 | 无数据、无 GT |

## 3. 实现

### 3.1 新增与修改文件

| 文件 | 变更 |
|---|---|
| `src/lqvc/character_focus.py`（新增） | 角色感知与模板：`CharacterPerception`（RetinaFace 检测 → 外观描述子 → 跨帧关联聚类 → best-query 选择）、`annotate_frame` / `annotate_crop`（彩色框 + 中文标签，PIL 微软雅黑渲染）、`build_instruction`（动态指令模板）、`default_labels` |
| `src/lqvc/captioner.py` | `VideoCaptioner` 新增 `character_focus`、`focus_options` 参数与 `caption(..., prior_context=None)`；新增 `_caption_focused`、`_get_perception`、`last_focus_info`；基线文本与生成路径保持不变 |
| `scripts/caption_video.py` | 新增 `--character-focus`、`--prior-context`、`--prior-context-file`；结果 JSON 增加 `character_focus`、`prior_context`、`focus`（角色、边界框、出现帧、感知耗时、所用指令） |
| `configs/default.yaml` | `caption.character_focus: false` 与 `caption.character_focus_options`（conf_threshold 0.7、iou_gate 0.30、sim_gate 0.86、max_characters 4、mark_frames true、append_crops true） |
| `src/lqvc/pipeline.py`、`scripts/enhance_sr_face_video_stream.py` | 透传配置；串联脚本 manifest 增加 `caption_character_focus` |
| `scripts/caption_focus_experiment.py`（新增） | 实验运行器：6 片段 × 4 变体，输出 `outputs/caption_focus/experiment_results.json` |
| `tests/test_character_focus.py`（新增） | 5 个 CPU 单元测试（标签、IoU、裁剪、关联聚类、指令模板），全部通过；`tests/test_product_job_state.py` 5 项回归不受影响 |

### 3.2 处理流程

```
采样帧 (BGR)
  → RetinaFace 检脸 (conf ≥ 0.7, retinaface_resnet50, 复用 facelib 检测器)
  → 每人脸裁剪 (框×1.35) → 249 维外观描述子 + 清晰度(Laplacian 方差) + 面积 + 置信度
  → 相邻帧关联聚类：IoU ≥ 0.30 或 描述子相似度 ≥ 0.86 视为同一人物（贪心最大分配；每簇每帧至多一张脸）
  → 按 (出现帧数, 平均面积) 排序，取前 4 个簇命名为 人物A/B/C/D
  → 每人物 best query = 面积 × 置信度 × √清晰度 最大的成员 → 裁剪并加标签角标
  → 生成输入：标注帧（彩框+标签）+ best-query 头像（可选）+ 动态指令（可选前文）
  → Qwen2-VL-2B 生成描述；focus 元信息写入 JSON
```

### 3.3 用法

```powershell
# 角色聚焦描述（不启前文先验）
.\.venv\Scripts\python.exe scripts\caption_video.py --input "outputs\sample-Mine - Taylor Swift_codeformer_gpu_full.mp4" --start-frame 719 --end-frame 748 --max-frames 4 --max-new-tokens 128 --character-focus --output outputs\caption_focus\smoke_clip02_focus.json

# 带前文先验（上一片段描述）
.\.venv\Scripts\python.exe scripts\caption_video.py --input ... --character-focus --prior-context "上一片段的描述文本" --output ...
```

也可以在 `configs/default.yaml` 把 `caption.character_focus` 设为 `true` 使 `run_pipeline.py` / 串联流式入口默认启用。`outputs/caption_focus/annotated_clip01.jpg`、`annotated_clip02.jpg` 为标注帧与 best-query 头像的可视化样例。

## 4. 实验设置

- **硬件/环境**：RTX 4060 Laptop GPU（8 GB，CUDA）；Qwen2-VL-2B-Instruct（bfloat16，加载后显存 4.42 GB）；`max_new_tokens=128`、`max_frames=4`、贪心解码；离线运行。
- **输入**：`outputs/sample-Mine - Taylor Swift_codeformer_gpu_full.mp4`（854×480，23.976 fps，5653 帧 = 235.8 s；全片 CodeFormer 人脸增强输出，与主路线阶段 3 的输入形态一致）。
- **片段**：6 个 30 帧窗口（1.25 s），帧偏移 `[0, 9, 19, 29]`（与项目 preview30 的 4 帧均匀采样一致）：

| 片段 | 起始帧 | 时间戳 (s) | 内容说明 |
|---|---|---|---|
| clip01_room_0s | 0 | 0.00 / 0.38 / 0.79 / 1.21 | 开场室内，两人 + 人台模特（前两帧为黑场） |
| clip02_closeup_30s | 719 | 29.99 / 30.36 / 30.78 / 31.20 | 女主角近景特写 |
| clip03_forest_60s | 1439 | 60.02 / 60.39 / 60.81 / 61.23 | 树林远景（小脸），镜头切换到小女孩 |
| clip04_cut_90s | 2158 | 90.01 / 90.38 / 90.80 / 91.22 | 男主角特写 → 硬切到女主角 + 手持照片（3 张脸） |
| clip05_beach_180s | 4316 | 180.01 / 180.39 / 180.81 / 181.22 | 海边双人接吻 |
| clip06_mother_210s | 5035 | 210.00 / 210.38 / 210.79 / 211.21 | 女主角与小女孩 |

- **变体**（4 个）：

| 变体 | 说明 |
|---|---|
| `baseline` | 现有基线：原指令 + 原始采样帧 |
| `focus` | 完整方案：角色感知 + 标注帧 + best-query 头像 + 动态指令（模板 v2） |
| `focus_prior` | `focus` + 前一片段的 `focus` 描述作为文本先验（clip01 无前文） |
| `focus_frames_only` | 消融：只用标注帧、不附参考头像 |

- **指标**：
  - 文本代理指标（无 GT）：字数；"人物A–D"标签提及次数 / 去重标签数；人物词（她/他/女孩/男孩…）次数；元描述词（头像/标注/参考图/彩色框/方框，用于检查"描述头像本身"的泄漏）次数；字符 bigram 去重率 distinct-2；分句数。
  - 效率：单次 `caption()` 耗时（focus 含感知）与推理峰值显存（`torch.cuda.max_memory_allocated`，含已加载模型）。
  - 角色感知：每帧人脸数、聚类数、各人物出现帧数与 best frame、感知耗时。
  - 定性：逐片段对照画面帧判断准确性。

## 5. 结果

### 5.1 角色感知结果

| 片段 | 每帧人脸数 | 聚类数 | 标注人物（出现帧数；best frame） | 感知耗时 (s) |
|---|---|---|---|---|
| clip01_room_0s | 0, 0, 2, 2 | 2 | 人物A×2（f3）、人物B×2（f2） | 1.36（含首次加载 RetinaFace） |
| clip02_closeup_30s | 1, 1, 1, 1 | 1 | 人物A×4（f3） | 0.23 |
| clip03_forest_60s | 1, 1, 2, 2 | 2 | 人物A×4（f2）、人物B×2（f2） | 0.14 |
| clip04_cut_90s | 1, 1, 2, 2 | **5** | 人物A×2（f3）、人物B×1（f1）、人物C×1（f0）、人物D×1（f2） | 0.14 |
| clip05_beach_180s | 2, 2, 2, 2 | 2 | 人物A×4（f2）、人物B×4（f1） | 0.14 |
| clip06_mother_210s | 2, 2, 2, 2 | 2 | 人物A×4（f1）、人物B×4（f0） | 0.15 |

RetinaFace 稳态检测约 0.03–0.05 s/帧；除 clip04 外，聚类结果与画面人物一致。

### 5.2 定量对比（6 片段均值 / 峰值）

| 指标 | baseline | focus | focus_prior | focus_frames_only |
|---|---|---|---|---|
| 描述字数均值 | 75.0 | 114.3 | 111.8 | 94.7 |
| 人物标签提及均值（次） | 0 | 6.2 | 6.0 | 5.5 |
| 使用人物标签的片段数 | 0/6 | **6/6** | **6/6** | **6/6** |
| 人物词提及均值（次） | 3.5 | 2.8 | 2.8 | 1.7 |
| 元描述词均值（次） | 0 | 0 | 0 | 0 |
| distinct-2 均值 | 0.870 | 0.748 | 0.746 | 0.755 |
| 分句数均值 | 6.8 | 11.2 | 11.0 | 8.8 |
| 平均耗时 (s) | 2.91 | 4.41 | 3.87 | 3.67 |
| 峰值显存最大值 (GB) | 5.044 | 5.154 | 5.154 | 5.044 |
| 与前文先验输出相同的片段数 | — | — | 5/6（对比 focus） | — |

逐片段明细见附录 A。要点：

- **人物中心化**：`focus` / `focus_prior` / `focus_frames_only` 在全部 6 个片段都输出了明确的人物指代（人物A、人物B…），基线为 0。
- **前文先验基本无效**：`focus_prior` 与 `focus` 6 个片段中 5 个输出逐字相同；唯一不同是 clip05 少了一句"人物A的右手手腕上有一个纹身"。即便模板要求"与前文描述保持情节连贯、不要重复前文"，Qwen2-VL-2B 也几乎不利用该先验。
- **头像提示的消融**：去掉 best-query 头像后（`focus_frames_only`）仍保留人物标签结构，字数更短（94.7 vs 114.3）、分句更少（8.8 vs 11.2），distinct-2 略高（0.755 vs 0.748）。头像对"是否人物聚焦"影响不大，主要让描述在单人物片段上给出更多外貌/妆容细节（clip02）。两者各有取舍，可作可选项保留。

### 5.3 逐片段描述对照（原文）

**clip01_room_0s（开场室内，两人）**

- baseline：这张图片展示了一位女士和一位男士在交谈，背景是一个木制的房间，墙上挂着一个时钟和一个装饰画。女士穿着白色T恤，男士穿着灰色衣服。房间的窗户透进光线，背景中可以看到一些模糊的物体。
- focus：在这段视频中，人物A和人物B是主要的两个人物。人物A穿着白色上衣，坐在椅子上，表情显得有些惊讶或困惑。人物B则站在人物A的后面，似乎在观察或倾听。人物A的头发是黑色的，人物B的头发是棕色的。人物A的姿势显得有些放松，而人物B则显得更为专注。
- focus_frames_only：人物A：他/她有着一头黑色的短发，穿着一件白色的T恤，正在与人物B进行交谈。人物B：他/她有着一头棕色的长发，穿着一件蓝色的衬衫，正在倾听人物A的谈话。

**clip02_closeup_30s（女主角特写）**

- baseline：这张图片展示了一位女性，她有着金色的头发和蓝色的眼睛，穿着白色的上衣。她的表情看起来很平静，背景是模糊的绿色植物。
- focus：在这张图像中，人物A正对着镜头，表情平静。她的头发是金色的，披散在肩上，显得非常自然。她的妆容精致，眼妆和唇妆都做得非常漂亮，显得非常有魅力。背景模糊，给人一种宁静的感觉，可能是户外的自然环境。
- focus_frames_only：人物A有着金色的长发，头发自然地垂落，显得非常柔顺。她的眼睛大而明亮，睫毛浓密，显得非常有神。她的嘴唇涂着粉色的口红，显得非常娇艳。背景是一片模糊的绿色植物，给人一种清新自然的感觉。

**clip03_forest_60s（树林 → 女孩镜头切换）**

- baseline：在这段视频中，画面中的人站在一片树林中，周围挂着许多照片和旗帜，她穿着白色的连衣裙，表情看起来有些忧郁。随后，画面切换到海滩上，她和一个男孩坐在沙滩上，男孩亲吻了她的脸颊，两人看起来很开心。
- focus：在这段视频中，人物A和人物B是主要的拍摄对象。人物A穿着白色连衣裙，站在一片树林中，双手放在胸前，表情显得有些紧张或困惑。人物B则坐在人物A的旁边，双手交叉放在胸前，表情显得有些惊讶或困惑。人物A和人物B之间的互动显得有些紧张或困惑，可能是由于某种原因导致的。
- focus_frames_only：在这段视频中，人物A穿着白色连衣裙，站在一片树林中，显得非常优雅。人物B则坐在沙滩上，穿着毛衣，看起来很放松。他们似乎在享受大自然的宁静，人物A似乎在与人物B互动，可能是交谈或分享一些有趣的事情。

**clip04_cut_90s（男主角 → 硬切女主角 + 照片）**

- baseline：视频中展示了一个男人和一个女人。男人留着金色短发，穿着灰色T恤，面带微笑，看向左侧。女人穿着白色连衣裙，站在一片绿色的森林中，背景中挂着几张照片。
- focus：在这段视频中，人物A是一位金发女性，她穿着白色连衣裙，正在森林中摆弄着一根绳子。她的动作显得非常自然，仿佛在进行某种活动或游戏。人物B是一位金发男性，他站在人物A的后面，似乎在观察或等待。人物C是一位金发男性，他站在人物A的前面，似乎在与人物A互动。人物D是一位金发男性，他站在人物A的后面，似乎在观察或等待。
- focus_frames_only：在这段视频中，人物A穿着白色连衣裙，正在摆弄手中的物品。人物B则站在人物A的后面，似乎在观察人物A的动作。人物C和人物D则在人物A的后面，人物C似乎在与人物A互动，而人物D则在观察人物A的动作。

**clip05_beach_180s（海边双人）**

- baseline：在这段视频中，一开始是一对情侣在海边亲吻，然后画面切换到另一对情侣在夜晚亲吻，最后画面切换到第一对情侣在夜晚亲吻。
- focus：在这段视频中，人物A和人物B是主要的拍摄对象。人物A穿着深色上衣，头发是浅色的，他正在亲吻人物B的额头。人物B穿着浅色上衣，头发是金色的，她正在亲吻人物A的额头。人物A的右手手腕上有一个纹身。
- focus_prior：在这段视频中，人物A和人物B是主要的拍摄对象。人物A穿着深色上衣，头发是浅色的，他正在亲吻人物B的额头。人物B穿着浅色上衣，头发是金色的，她正在亲吻人物A的额头。
- focus_frames_only：在这段视频中，人物A和人物B是主要的两个人物。人物A穿着深色上衣，头发是浅色的，他正在亲吻人物B的额头。人物B穿着浅色的衬衫，头发是深色的，她正在用手轻轻地抚摸人物A的额头。他们的互动显得非常亲密和温柔。

**clip06_mother_210s（女主角与小女孩）**

- baseline：在这段视频中，一位女士和一个小男孩在室内互动。女士穿着白色吊带裙，头发是金色的，她微笑着看着小男孩，小男孩也笑着看着她。背景中可以看到一幅画和一个木制的架子。
- focus：在这段视频中，人物A是一位金发女性，她穿着白色背心，表情专注，似乎在与人物B交流。人物B是一位金发小男孩，他看起来很开心，正在微笑。人物A和人物B之间的互动显得非常亲密和温暖。
- focus_frames_only：在这段视频中，人物A和人物B是主要的两个人物。人物A有着金色的卷发，穿着白色的上衣，正在与人物B互动。人物B有着金色的短发，穿着白色的衬衫，正在微笑。人物A和人物B都显得非常开心和亲密，似乎在享受彼此的陪伴。

### 5.4 定性分析

**成功之处**

1. 人物主体显式化：focus 系列在 6/6 片段输出 人物A / 人物B 结构，逐人物给出外貌（发色、衣着）与动作/互动（如 clip01 两人分述、clip06 母子互动），符合 FocusedAD"角色中心"的目标。
2. 细节更具体：clip02 的外貌/妆容细节、clip05 的手腕纹身等；基线多为泛化场景叙述。
3. 长度可控、无提示泄漏：最终模板下 6 个片段字数 88–155，无截断，元描述词 0 次。

**问题与失败案例**

1. **硬切镜头跨镜头身份关联失败（clip04）**：无真实人脸识别嵌入，同一男主角在 f0 与 f1（景别变化很大）外观相似度仅 0.31，被拆成 人物C 与 人物B（同一人），再加硬切后的 人物A（女主角）、人物D（照片中的脸）共 4 个"人物"；描述随之虚构出"人物B/C/D 站在人物A 前后"的四层关系。该片段基线反而更准确（一男一女）。
2. **跨镜头场景混淆（clip03）**：树林镜头（人物A）与沙滩镜头（人物B，女孩）属于不同镜头，但按人物聚合后 focus 写成"人物B坐在人物A的旁边"，丢失了原基线中"画面切换到海滩"的镜头变化信息；`focus_frames_only` 保留了"沙滩"。
3. **细节幻觉**：clip05 出现"人物A亲吻人物B的额头"与"人物B亲吻人物A的额头"的自相矛盾表述；clip01 称 人物B"站在人物A的后面"（基于单帧的推断）；clip02 以"在这张图像中"开头（把视频帧当单图描述）。
4. **文本先验无效**：`focus_prior` 5/6 与 `focus` 逐字相同，说明 2B 模型在强图像/模板条件下基本忽略指令开头的上一片段描述。
5. **匿名标签**：无法像 FocusedAD 那样"叫出角色名字"——本机无姓名库与识别模型，只能以 人物A/B 指代。
6. **描述变长导致冗余词增加**：字数从 75 增至 114，distinct-2 从 0.870 降至 0.748（"人物A/人物B"重复出现是部分原因）。

**模板迭代记录**：初版模板（无"不要提及头像"与句数约束）下，3/6 片段写满 128 token 被截断（195–220 字），且 clip03 末尾出现对参考图本身的元描述（"……人物A的头像被标注为'人物A'……"）。第二版模板加入"参考头像仅用于辨认身份，不要在描述中提及或描述这些头像""用 2 到 3 句""不要提及标注或头像本身"后，上述问题消失（本报告全部为 v2 结果）。

### 5.5 效率

| 项目 | 数值 |
|---|---|
| 模型加载（Qwen2-VL-2B，磁盘缓存） | 约 13–27 s；加载后显存 4.42 GB |
| 每片段描述耗时（含抽帧后处理） | baseline 2.91 s → focus 4.41 s（+1.5 s，其中感知稳态 0.14–0.23 s，其余为 1–4 张附加图像带来的预填充与生成增量） |
| 感知首次调用 | 1.36 s（含 RetinaFace 初始化）；之后 0.14–0.23 s/片段 |
| 推理峰值显存 | 5.044 GB → 5.154 GB（+0.11 GB，8GB 显存内安全） |

## 6. 局限与后续工作

1. **身份嵌入**：接入 ArcFace / InsightFace 人脸嵌入模型（需联网获取权重）替换手工描述子 → 跨镜头/跨帧真身份聚类、与角色名库（字幕/演员表）对齐，才可能复现 FocusedAD 的"叫出名字"与抗硬切能力。
2. **字幕/对白先验**：FocusedAD 的文本先验包含字幕；项目未做 ASR，可接 Whisper 生成字幕并作为 `prior_context` 或模板的一部分。
3. **前文先验无效**：可尝试把先验放到指令末尾、做摘要，或换 7B 量化模型后重测（本机 8GB 显存可尝试 4-bit 量化）。
4. **可学习 soft prompt 与训练**：需要带描述标注的视频数据（MSVD 等）与训练算力，超出当前本机主路线范围，列为未来工作。
5. **评测体系**：本报告只有无 GT 的文本代理指标与定性对照。完整定量需 MSVD 等带 GT 数据集，报告 BLEU-4 / METEOR / ROUGE-L / CIDEr，并可移植 FocusedAD 的冗余度指标 R。
6. **默认关闭**：未做 GT 定量验证前不建议把 `character_focus` 设为主路线默认开启；需要角色中心描述时用 CLI 开关或按配置启用。

## 7. 复现命令

```powershell
# 单元测试（5 项，CPU，无需模型）
.\.venv\Scripts\python.exe tests\test_character_focus.py

# 基线 / 角色聚焦 CLI 冒烟（clip02，4 帧，128 token）
.\.venv\Scripts\python.exe scripts\caption_video.py --input "outputs\sample-Mine - Taylor Swift_codeformer_gpu_full.mp4" --start-frame 719 --end-frame 748 --max-frames 4 --max-new-tokens 128 --output outputs\caption_focus\smoke_clip02_baseline.json
.\.venv\Scripts\python.exe scripts\caption_video.py --input "outputs\sample-Mine - Taylor Swift_codeformer_gpu_full.mp4" --start-frame 719 --end-frame 748 --max-frames 4 --max-new-tokens 128 --character-focus --output outputs\caption_focus\smoke_clip02_focus.json

# 全量实验（6 片段 × 4 变体，约 2–3 分钟，加载一次模型）
.\.venv\Scripts\python.exe scripts\caption_focus_experiment.py
```

产出：`outputs/caption_focus/experiment_results.json`（全部字幕、统计、focus 元信息）、`outputs/caption_focus/annotated_clip01.jpg`、`annotated_clip02.jpg`（标注帧 + best-query 头像可视化）、`smoke_clip02_*.json`。

## 附录 A：逐片段逐变体指标

| 片段 | 变体 | 秒 | 峰值GB | 字数 | 标签次 | 去重标签 | 人物词 | 元描述词 | distinct-2 | 分句 |
|---|---|---|---|---|---|---|---|---|---|---|
| clip01_room_0s | baseline | 3.782 | 4.848 | 89 | 0 | 0 | 2 | 0 | 0.875 | 7 |
| clip01_room_0s | focus | 7.245 | 5.050 | 120 | 9 | 2 | 0 | 0 | 0.739 | 11 |
| clip01_room_0s | focus_prior | 4.841 | 5.050 | 120 | 9 | 2 | 0 | 0 | 0.739 | 11 |
| clip01_room_0s | focus_frames_only | 3.822 | 5.044 | 76 | 4 | 2 | 4 | 0 | 0.693 | 6 |
| clip02_closeup_30s | baseline | 3.452 | 5.044 | 57 | 0 | 0 | 3 | 0 | 0.964 | 5 |
| clip02_closeup_30s | focus | 5.041 | 5.123 | 97 | 1 | 1 | 2 | 0 | 0.906 | 12 |
| clip02_closeup_30s | focus_prior | 4.509 | 5.123 | 97 | 1 | 1 | 2 | 0 | 0.906 | 12 |
| clip02_closeup_30s | focus_frames_only | 5.356 | 5.044 | 91 | 1 | 1 | 2 | 0 | 0.867 | 10 |
| clip03_forest_60s | baseline | 3.068 | 5.044 | 95 | 0 | 0 | 5 | 0 | 0.904 | 10 |
| clip03_forest_60s | focus | 3.621 | 5.061 | 130 | 7 | 2 | 0 | 0 | 0.698 | 11 |
| clip03_forest_60s | focus_prior | 3.475 | 5.061 | 130 | 7 | 2 | 0 | 0 | 0.698 | 11 |
| clip03_forest_60s | focus_frames_only | 3.157 | 5.044 | 98 | 4 | 2 | 1 | 0 | 0.897 | 10 |
| clip04_cut_90s | baseline | 2.404 | 5.044 | 73 | 0 | 0 | 4 | 0 | 0.944 | 8 |
| clip04_cut_90s | focus | 4.311 | 5.154 | 155 | 8 | 4 | 9 | 0 | 0.623 | 15 |
| clip04_cut_90s | focus_prior | 4.307 | 5.154 | 155 | 8 | 4 | 9 | 0 | 0.623 | 15 |
| clip04_cut_90s | focus_frames_only | 3.008 | 5.044 | 97 | 11 | 4 | 0 | 0 | 0.625 | 8 |
| clip05_beach_180s | baseline | 2.150 | 5.044 | 57 | 0 | 0 | 0 | 0 | 0.661 | 4 |
| clip05_beach_180s | focus | 3.320 | 5.064 | 96 | 7 | 2 | 2 | 0 | 0.674 | 9 |
| clip05_beach_180s | focus_prior | 3.119 | 5.064 | 81 | 6 | 2 | 2 | 0 | 0.662 | 8 |
| clip05_beach_180s | focus_frames_only | 3.373 | 5.044 | 102 | 6 | 2 | 3 | 0 | 0.762 | 9 |
| clip06_mother_210s | baseline | 2.589 | 5.044 | 79 | 0 | 0 | 7 | 0 | 0.872 | 7 |
| clip06_mother_210s | focus | 2.947 | 5.077 | 88 | 5 | 2 | 4 | 0 | 0.851 | 9 |
| clip06_mother_210s | focus_prior | 2.992 | 5.077 | 88 | 5 | 2 | 4 | 0 | 0.851 | 9 |
| clip06_mother_210s | focus_frames_only | 3.293 | 5.044 | 104 | 7 | 2 | 0 | 0 | 0.689 | 10 |

> 注：clip01 的 focus 耗时 7.245 s 含 RetinaFace 首次加载（感知 1.36 s）；其余片段感知 0.14–0.23 s。`focus_prior` 的指令中带前一片段的 `focus` 描述（clip01 无前文，等同 focus）。指标均为无参考代理量，用于横向对比，不代表语义准确性。
