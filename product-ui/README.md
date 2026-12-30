# 清晰视界 · 独立产品界面

该目录是独立产品界面；通过同源 v1 API 连接本地 Python 服务。处理任务在独立 worker 中调用现有 GPU 流式脚本；界面支持选片、选区间、查看帧级进度、取消或重跑失败任务和下载输出。区间结果两侧按帧率和所选区间同步；单帧结果使用 PNG 预览。任务记录保存在本机，服务重启后恢复完成、失败和取消记录，并把中断中的任务标记为失败。任务列表支持按状态筛选和按文件名搜索，对比结果在点击「查看结果」时按需加载；处理预设与阶段参数保存在浏览器本地，顶部连接状态可点击重新检测后端。接口定义见 [`contracts/api-v1.md`](contracts/api-v1.md)。人脸模块提供检测器、复原器、检测阈值和保真度配置；仅定义检测/复原工作流，不做身份识别。

## 本地预览

从仓库根目录启动界面与本地 API：

```powershell
.\.venv\Scripts\python.exe scripts\serve_product.py
```

浏览器打开 `http://127.0.0.1:8000`。任务默认在本地 GPU 队列中串行运行，避免多个视频任务同时占用显存。输出与任务清单保存在 Git 忽略的 `outputs/jobs/`。

若 8000 端口已被旧服务占用，可在项目虚拟环境中执行 `python scripts\serve_product.py --port 8001` 启动新版服务，并打开 `http://127.0.0.1:8001`。

## 目录边界

- `index.html`、`styles.css`：页面结构与视觉样式。
- `src/app.js`：交互状态、文件选择、表单参数和提示。
- `src/api/client.js`：同源 HTTP 客户端。
- `scripts/serve_product.py` 与 `src/lqvc/api_server.py`：本地静态页面、任务 API、上传队列、进度/取消和结果下载。
- `contracts/api-v1.md`：前后端约定的 v1 API。

自动化验收和可选 GPU 队列压力测试见 [`docs/product_readiness.md`](../docs/product_readiness.md)。压力脚本默认只读；添加 `--submit` 才会提交真实推理任务并占用 GPU、写入输出文件。
