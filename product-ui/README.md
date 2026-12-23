# 清晰视界 · 独立产品界面

该目录是独立静态 Web 前端，不依赖 Python 后端，也不包含模型推理。页面交互、参数状态和 API 客户端已拆开；接口定义见 [`contracts/api-v1.md`](contracts/api-v1.md)。没有后端时页面会显示离线状态，任务按钮不会伪造推理结果。人脸模块提供检测器、复原器、检测阈值和保真度的 UI 配置；仅定义检测/复原工作流，不做身份识别。

## 本地预览

从仓库根目录运行：

```powershell
python -m http.server 8080 --directory product-ui
```

浏览器打开 `http://localhost:8080`。页面会尝试访问同源 `/api/v1/capabilities`；目前没有对应服务，因此会显示“后端未连接”。

## 目录边界

- `index.html`、`styles.css`：页面结构与视觉样式。
- `src/app.js`：交互状态、文件选择、表单参数和提示。
- `src/api/client.js`：独立 HTTP 客户端；仅定义契约调用，不实现后端。
- `contracts/api-v1.md`：前后端约定的 v1 API。
