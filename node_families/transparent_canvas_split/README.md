# 透明图拆分与粒子重组

两个节点分类为 `RH-Nodes/matting`，搜索「透明图拆分」「粒子重组」。使用支持 V3/DynamicCombo 的 ComfyUI；NumPy、Pillow、SciPy、PyTorch 均为已有宿主依赖，不安装新包、不加载模型。

## 输入与输出

- `TransparentCanvasSplit`（透明图拆分）：`image` 输入 IMAGE（支持批次、RGB/RGBA）；可选 `mask` 使用 **Load Image 的白色=透明** 约定，连接时替换输入 Alpha。输出独立 RGBA 画布列表和粒子布局字符串。
- 网格型：`rows` / `columns` 为 0–128，0 自动估计，正数等分；`center_content=False`，只对小画布生效。行列不得超过对应像素数。自动估计依赖透明间隙，密集/不规则素材可能不适合。
- 粒子型：`alpha_threshold` 1–255（默认193），按8邻域分离核心并保留淡边；`padding` 0–512（默认8），四边透明留边。阈值过高可能丢失纯半透明素材，过低可能把相邻粒子连起来；找不到前景时明确报错。
- `full_canvas=False`：默认每片裁为小画布；开启时每片保持原图尺寸与位置。
- `TransparentCanvasParticleReorder`（粒子重组）：连接上述 RGBA 列表及 **粒子型** 布局，`spacing` 0–10、步长0.05、默认1；1保持原位，0.5收拢，2拉开。输出重排后的 RGBA 列表及新布局，并显示合成预览；完整/小画布形式跟随拆分节点。网格型布局为空，不能接入粒子重组。

批次中的每张图独立拆分、保留各自布局；输出是列表，不强制把不同尺寸的碎片合并成一个张量。粒子重组预览最长边2048，预览采用8位量化，输出碎片仍为浮点；不要将预览视为无损输出。

## 示例与兼容性

`example_workflows/透明图拆分示例.json` 和 `transparent_split_demo.png` 来自源快照。导入后选择你自己的输入图，可用标准 Save Image 保存 RGBA 列表。使用去背节点的 MASK 时需先反相：这里的 mask 白色代表透明，不是前景覆盖度。

节点 ID、参数/默认值、端口和计算保持源版一致，只调整分类与注册。安装 RH-nodes 后，**不要同时启用原独立插件**，否则同名 ID 的最终实现取决于加载顺序；本次整合不会自动删除或修改原插件目录。

## 来源与许可

2026-12-29 本地文件快照，源目录无独立 Git/许可证/README。用户已确认公开再分发及根 MIT 集成授权；原文件和示例哈希在 `source_snapshot.json`，依赖许可见根 `THIRD_PARTY_NOTICES.md`。
