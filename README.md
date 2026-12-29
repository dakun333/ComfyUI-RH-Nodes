# ComfyUI-RH-Nodes

统一维护的 ComfyUI 图像节点集合。当前包含参考图颜色还原、原像素恢复、UnMult 抠图、鲁棒遮罩校色、漫画轮廓检测与 BBOX 参考/还原工具；后续节点统一在此仓库接入、测试、发布。

## 安装

```powershell
cd ComfyUI\custom_nodes
git clone https://github.com/dakun333/ComfyUI-RH-Nodes.git
cd ComfyUI-RH-Nodes
# 必须使用启动 ComfyUI 的同一个 Python；标准 venv 安装通常是：
..\..\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Windows Portable 版通常使用 `..\..\python_embeded\python.exe -m pip install -r requirements.txt`。如果你的目录布局不同，请用实际启动 ComfyUI 的 Python 解释器执行安装，不要直接使用另一个系统 Python。

重启 ComfyUI 后，在节点搜索中输入下面的任一名称。ComfyUI 自带 PyTorch，因此依赖文件不重复安装 `torch`。

从原来的独立目录迁移时，请先移除或停用 `ComfyUI-Original-Pixel-Restore`、`ComfyUI-Robust-Masked-Color-Match` 和 `ComfyUI-Mekajiki-UnMult`，避免 ComfyUI 同时加载重复节点 ID。保留本仓库这一份即可。

## 节点一览

| 节点 | 分类 | 用途 |
| --- | --- | --- |
| `Reference Color Restore (Occlusion Seam)` | `RH-Nodes/color` | 将 AI 编辑图的颜色还原到对齐的参考图；局部处理物体移除产生的遮挡接缝。 |
| `Reference Color Restore (Occlusion Seam Advanced) V0` | `RH-Nodes/color` | 保持原 Advanced 节点 ID 与 0805 的最近可信像素/Voronoi 接缝传播行为。 |
| `Reference Color Restore (Occlusion Seam Advanced) V0.8` | `RH-Nodes/color` | 使用 V1 的可信区域拟合与连续接缝场，关闭结构化 unchanged 掩码清理；支持小前景，证据不足时自动输出原 AI 图。 |
| `Reference Color Restore (Occlusion Seam Advanced) V1` | `RH-Nodes/color` | 完整的可信仿射颜色拟合、结构清理、连续接缝场与校正边缘热力图。 |
| `🎨 漫画轮廓检测 (Comic Outline)` | `RH-Nodes/comic` | 纯 OpenCV 的漫画/动漫轮廓检测：亮度边缘、LAB 颜色边缘和前景外轮廓融合，无模型下载。 |
| `BBOX: Mask → 1M Reference Image` | `RH-Nodes/bbox` | 将原图 + 黑白掩码转为约 1M 像素、16 对齐的红框参考图、裁切与元数据。 |
| `BBOX: Restore Crop to Canvas` | `RH-Nodes/bbox` | 将编辑后的 BBOX 裁切贴回画布，可选撤销 16 对齐拉伸。 |
| `Robust Masked Color Match / 鲁棒遮罩校色` | `RH-Nodes/color` | 只用排除遮罩外的对应背景像素拟合鲁棒 RGB 仿射变换。 |
| `Core-Preserving Feather Mask / 保核外羽化` | `RH-Nodes/color` | 保持物体核心为 1，只在安全边距外侧羽化。 |
| `OPR · 原像素恢复 / Restore Pixels (B/A)` | `RH-Nodes/restore` | 在原图网格上定位编辑并限制融合范围，遮罩外精确保留原图张量值。 |
| `OPR · 大物体删除遮罩 / Large Object Mask` | `RH-Nodes/restore` | 分离大物体编辑候选、拟合排除、融合和复核遮罩。 |
| `OPR · 仅遮罩合成 / Restricted Composite` | `RH-Nodes/restore` | 只按融合遮罩合成，不隐式配准或校色。 |
| `OPR · 加载图像＋ICC / Load Image` | `RH-Nodes/restore` | 加载 8 位图像或 16 位 RGB/灰度 PNG，并单独传递 ICC。 |
| `OPR · 高精度保存＋ICC / Save Precision PNG` | `RH-Nodes/restore` | 保存 16 位 RGB PNG 或仅在 support 内抖动的 8 位 PNG。 |
| `OPR · 旧版8位保存 / Legacy Save PNG` | `RH-Nodes/restore` | 兼容旧工作流的 8 位就近舍入保存。 |
| `OPR · 九步诊断图 / Diagnostic Steps` | `RH-Nodes/restore` | 将已捕获中间结果渲染为九步诊断图。 |
| `UnMult (Auto Background)` | `RH-Nodes/matting` | 从黑底或自动估计的近似纯色底图构造 straight-alpha RGBA。 |
| `Mask-Guided UnMult (Uniform Background)` | `RH-Nodes/matting` | 使用已知前景不透明度遮罩和统一底色近似，反算半透明区域 RGB。 |

所有节点统一挂在 `RH-Nodes/<子类>` 分类下（`color`、`restore`、`matting`、`bbox`、`seedream`、`comic`）。工作流保存的是节点 ID 而不是分类，因此分类调整不影响已有工作流。

## Reference Color Restore（遮挡接缝）

将 AI 编辑后的图像接到 `ai_image`，原始且构图对齐的图像接到 `reference_image`。默认节点会输出：

- `corrected_image`：颜色还原后的结果；
- `foreground_mask`、`safe_unchanged_mask`：分析掩码；
- `occlusion_core_mask`、`occlusion_zone_mask`、`occlusion_seam_mask`：局部遮挡接缝诊断掩码；
- `report`：每个批次的分析摘要。

两张图必须对齐。尺寸不同默认会报错；只有构图和宽高比仍然对齐时，才打开 `resize_reference`。高级节点中的 `occlusion_residual_blur` 和 `occlusion_bridge_width` 只影响保守检测出的遮挡区域，设为 `0` 可关闭对应局部处理。

### Advanced 版本选择

- **V0**：注册 ID 仍为 `CCROcclusionColorRestoreAdvanced`，用于保持既有 Advanced 工作流不变。
- **V0.8**：保留 V1 的连续加权残差场、热力图和可选 handoff 控制，关闭 `structural_unchanged_cleanup`；支持0.01%小前景和证据不足时自动原图回退。
- **V1**：默认开启可信区域仿射拟合和多尺度结构清理。比其他颜色还原节点多一个 `generated_correction_edge_heatmap` IMAGE 输出；它显示最终校正场的锐利边缘，红色表示每像素至少约 2 个 RGB 级别的校正梯度，是检查接缝的候选信号而非单独的缺陷判据。

V1 的 `component_internal_handoff` 与 `seam_handoff_smoothing` 默认关闭，便于直接比较连续场结果；只有需要研究独立 unchanged 岛或局部连续场交接时才开启。

**1.10.2：**V0.8 的总前景和单个连通区域比例下限改为0.01%，保留每个区域至少100像素及总前景80%上限。前景不足0.01%（包括未检测到前景）、可信未改变区域不足前景的20%，或 `boundary_guard` 排空前景内部时，该批次项自动输出原 AI RGB 图，不增加开关，其他批次项继续正常还原。保留检测到的前景掩码，其余还原掩码和热力图置零；`report` 标记 `skipped_low_foreground` 或 `skipped_low_similarity` 并说明原因。尺寸/批次错误、前景超过80%、数值拟合失败和内存不足仍会报错。

## Comic Outline Detect（漫画轮廓）

输入 `图像`，输出黑线白底的 `轮廓图`。节点支持 IMAGE 批次，逐张处理并保持批次大小。

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `line_width` | 3 | 轮廓线宽，范围 1–8。 |
| `edge_percentile` | 90 | LAB 颜色边缘的阈值分位数；提高可减少细碎线条，降低可保留更多细节。 |
| `alpha_thr` | 24 | 有透明通道时，超过此值的像素视为前景。 |
| `bg_threshold` | 18 | 无透明通道时，前景与边界背景的颜色距离阈值。 |
| `add_outer_contour` | 开启 | 叠加前景外轮廓。 |
| `min_edge_area` | 自动 | 最小连通边缘面积；`-1` 根据图像尺寸自动计算。 |
| `invert` | 关闭 | 输出白线黑底，便于特殊合成。 |

调参建议：线条碎或噪点多时，提高 `edge_percentile`（92–95）或增大 `min_edge_area`；细节不足时降低到 84–88；透明 PNG 出现白边时，尝试把 `alpha_thr` 降到 10–20。

## BBOX Tools（BBOX 掩码参考图 + 还原）

### BBOX: Mask → 1M Reference Image

输入 `image`（原图）和 `bbox_mask`（同尺寸黑白掩码 IMAGE），输出 5 个端口：

- `reference_image`（IMAGE）：缩放到约 1M 像素、宽高为 16 倍数的红框参考图。
- `bbox_crop`（IMAGE）：红框内部精确裁切，可无损贴回。
- `crop_info`（BBOX_CROP_INFO）：裁切坐标元数据，接给还原节点。
- `crop_info_json`（STRING）：同一元数据的可读 JSON 文本。
- `stretch_info`（BBOX_STRETCH_INFO）：缩放/对齐元数据，可选接给还原节点。

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `mask_threshold` | 0.5 | 掩码中 ≥ 此值的像素视为白色前景，围成 BBOX。 |
| `target_area` | 1048576 | 目标总像素面积（约 1M）。 |
| `allow_upscale` | 开启 | 允许小图放大到目标面积。 |
| `alignment_mode` | `stretch` | `stretch`：直接拉伸到 16 倍数；`pad_gray`：保持宽高比缩到 logical 尺寸后在右/下补 #808080 灰至 16 倍数，不拉伸真实内容。 |

### BBOX: Restore Crop to Canvas

将编辑后的 `bbox_crop` 贴回画布，并可选撤销 16 对齐拉伸。

| 输入 | 类型 | 说明 |
| --- | --- | --- |
| `crop` | IMAGE | 编辑后的裁切图，像素原样贴回不缩放。 |
| `crop_info` | BBOX_CROP_INFO | 来自参考图节点。 |
| `background` | 下拉 | 画布背景：`alpha`/`black`/`white`/`red`/`green`/`blue`/`yellow`/`custom`。 |
| `custom_color` | STRING | `background=custom` 时的十六进制颜色，如 `#FF8800`。 |
| `stretch_info`（可选） | BBOX_STRETCH_INFO | 接入后撤销 16 对齐：`stretch` 模式反拉伸至 logical 尺寸；`pad_gray` 模式仅裁去灰边，零重采样。 |

输出：`restored_image`（IMAGE）、`alpha_mask`（MASK）、`working_image_16`（IMAGE）、`working_alpha_mask`（MASK）、`crop_region_mask`（MASK）。

**1.11.0 新增第5个输出 `crop_region_mask`：**尺寸与 `restored_image` 相同，白色（1）表示裁切矩形在整张画布中的位置，黑色（0）表示其余区域；不受裁切图alpha或所选背景颜色影响。连接 `stretch_info` 时，`stretch` 使用像素中心对齐的最近邻缩放，`pad_gray` 同步去除右/下灰边，保持纯黑白。可接 ComfyUI 的 `MaskToImage` 查看；原4个输出顺序保持不变。

注意：`bbox_mask` 必须接 **IMAGE** 输出（非 MASK），且与 `image` 尺寸完全一致。节点支持 IMAGE 批次；若批次内裁切尺寸不同会报错。缩放使用 Pillow Lanczos。

## Robust Masked Color Match（鲁棒遮罩校色）

`reference` 接希望保持颜色的原图，`target` 接尚未合成回原背景的 AI 编辑图，`exclude_mask` 中白色表示不参与颜色拟合的编辑区域。节点将同一个校色变换应用到完整 `target`，然后由下游节点决定合成范围。

- `reference` 和 `target` 接受 RGB 或 RGBA；4 通道只取前 3 通道参与计算，`target` 为 RGBA 时输出保留其 alpha（原样复制）。
- 输入带透明 alpha 时（`alpha < 0.999`），透明/半透明像素自动并入排除区、不参与拟合；`reference` 与 `target` 任一张透明都算。alpha 全不透明或没有 alpha 时行为与旧版完全一致。
- `exclude_mask` 可省略（等价空遮罩）；此时只有 alpha 提供排除依据，两者都存在时取并集。排除区（含透明区）仍会按 `exclude_expand` 外扩，细长物体或文字建议减小该值。
- `report` 新增 `alpha_excluded_pixels` 与 `exclusion_source`（`mask` / `alpha` / `mask+alpha` / `none`），便于确认拟合区来源。
- `reference` 和 `target` 必须尺寸相同、内容位置对应；节点不自动配准图像。
- `mask_resize=nearest` 只处理遮罩尺寸差异，不能修复平移、裁切或构图差异。
- `exclude_expand` 默认 32；若遮罩已经由 OPR Large Object Mask 外扩，设为 0。
- `fit_region_not_blend_mask` 是拟合区域诊断图，不是最终合成遮罩。
- 支持 `target` 批次；`reference` 和 `exclude_mask` 可使用单帧广播或与其批次相同。
- JPEG 等不含透明通道的黑白遮罩，应把 `Load Image.IMAGE` 转为 `MASK`；不要误用其通常来自 alpha 的 `Load Image.MASK` 输出。

`Core-Preserving Feather Mask` 使用 `core_expand` 保持物体与安全边距严格为 1，并在 `feather_width` 范围内向外平滑过渡到 0。全局 RGB 变换不能修复几何错位、局部光照变化、阴影或 AI 重画纹理。

## Original Pixel Restore（原像素恢复）

### 细小编辑与水印

`OPR · 原像素恢复` 将 `original` 和 `edited` 对齐到原图网格，检测候选编辑区域，并只在 `support_mask` 内写入结果。`original` 与 `edited` 批次相同，或任一为单帧时向另一侧广播；输出批次取两者较大值（例如 1 张原图 + 4 张编辑结果会输出 4 张）。`edit_mask` 同样支持单帧或输出批次。

- `method=B`：全局配准、受限局部光流、鲁棒校色和图割；需要 PyMaxflow。
- `method=A`：只使用全局配准的基线方法，不执行局部光流和图割。
- `high` / `low`：提高阈值更保守，降低阈值可覆盖较弱细节但会增加误选；必须满足 `0 < low <= high`。
- `padding` / `feather`：控制核心外扩及过渡；严格遵守人工 `edit_mask` 时均设为 0。
- `capture_steps=false`：大图或批次处理时可减少中间数组占用。
- 自动差异遮罩不是语义分割真值。AI 意外重画、阴影和配准误差仍需检查。

### 大物体路径

大面积不透明物体推荐拆分处理：

```text
original ─► Robust.reference ─────────────────────┐
                                                  ├─ OPR · 仅遮罩合成 ─► restored
aligned_edited ─► Robust.target ─► corrected ─────┤
blend_mask ───────────────────────────────────────┘

exclude_mask ─► Robust Masked Color Match.exclude_mask
```

`OPR · 大物体删除遮罩` 的 `original` 与 `edited` 批次相同，或任一为单帧时向另一侧广播；输出批次取较大值，`include_mask` / `protect_mask` 支持单帧或输出批次。将 `aligned_edited` 接到 Robust 节点的 `target`，`exclude_mask` 接到同名输入，并把 Robust 的 `exclude_expand` 设为 0。最后只用 `blend_mask` 决定覆盖范围。`include_mask` 可强制纳入区域，`protect_mask` 可强制保留原图且优先级最高。

### ICC 与保存

`OPR · 加载图像＋ICC` 不进行色彩空间转换，只保留解码样本并单独传递 ICC。不要在一个批次中混用不同色彩空间。它接受 SDR 8 位 RGB/灰度图及 16 位 RGB/灰度 PNG，拒绝透明、动画/多页、CMYK、HDR 和高位深 TIFF。`OPR · 高精度保存＋ICC` 支持 `16bit`、`8bit_dither` 和 `8bit_round`；8 位输入不会因此恢复已经丢失的精度。

保存节点默认遵循 ComfyUI 行为，将 prompt、workflow 和诊断信息写入 PNG 元数据。对外分享图片前，如不希望暴露工作流或提示词，请使用 ComfyUI 的禁用元数据选项。

OPR 为 CPU 管线。全分辨率光流、图割、Poisson 和诊断缓存可能占用较多 RAM，单张图内部的长耗时 OpenCV 或求解器调用不会立即响应中断。

## UnMult（纯色底反算透明）

这两个节点输出四通道 straight-alpha `IMAGE` 和单独的 `MASK`。内部 ID 仍为 `MekajikiUnMult` 与 `MekajikiMaskedUnMult`，用于兼容已有工作流；界面使用通用名称。本实现是非官方兼容实现，与同名第三方产品或其权利人不存在隶属、授权或背书关系。

### UnMult (Auto Background)

输入一张 SDR `IMAGE`，支持批次及 1/2/3/4 通道。`auto_background=true` 时，每个批次项目分别从图像边缘聚类估算一个近似纯色底；关闭时使用经典黑底 UnMult 规则。

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `black_threshold` | 0 | Alpha 连续黑点，范围 0–255；255 会得到全透明结果。 |
| `dither` | 0 | RGB 固定可复现抖动，范围 0–1；不改变 Alpha。 |
| `auto_background` | 开启 | 估计纯色背景；渐变、复杂边缘或主体贴边时建议关闭或改用遮罩引导节点。 |

单张展平图不能唯一确定原始前景 RGB 与 Alpha。节点构造的是满足纯色底假设的实用表示，不保证逐像素恢复原透明素材。近黑底会抑制向下噪声提供 Alpha 证据；这也可能遗漏比底色更暗的真实前景。计算直接发生在 ComfyUI 张量数值空间，最好与原合成使用相同工作色彩空间。

### Mask-Guided UnMult (Uniform Background)

自 1.6.1 起新增整样本薄边预判：在标准化、缩放和批次广播后，复用既有底色估计；若已知底色并非所有通道均在 `0–16/255`，且至少 80% 的有效半透明像素（`8/255 < A < 0.98`）位于低 Alpha 外部区域（`A <= 8/255`）附近，则整张样本直接输出标准化后的 RGB＋Mask，包含 Alpha=0 的隐藏 RGB，并跳过 Q 和 gray17。距离半径为 `max(4, 4×长边/1024)` 像素。该判断只使用遮罩几何，并非语义图像类型或光效分类，可能误判；未命中时沿用原反算路径。近黑底、无有效半透明像素、无外部证据或未知底色不会触发该新透传。Auto Background 不受影响。此处近黑阈值 16 与底色估计暗簇阈值 64 不同。

`image` 是展平图，`mask` 必须表示**前景不透明度**：`0=透明，1=不透明`。节点从可信透明区域和遮罩外近邻环带估计一个统一背景颜色，并按 `F=(C-(1-A)B)/A` 构造 RGB。遮罩会在需要时双线性缩放，单帧图像或遮罩均可向另一方批次广播。

当前默认采用 Q（2026-10-15）：负通道直接裁零，正溢出时对所有非负通道使用同一倍率缩小。取消严重负通道导致的整像素 RGB 回退，以避免极端情况下亮度和颜色突然退回展平原图；不执行背景方向回滚或邻域重染色。遮罩引导节点对近黑候选底色采用至少占 20% 样本权重的最暗联合 RGB 色簇，减少残留颜色污染。该处理不能保证底色估错时逐像素无损恢复。

`allow_alpha_adjustment` 为可选布尔输入，默认关闭；旧 API 请求省略它仍按关闭执行。开启时采用 gray17（2026-10-09）路线，仅对必要的正溢出像素增加局部 Alpha，上限为 `43/255`（约 16.86 个绝对百分点，并非乘以 1.17）。输出仍为普通有界 straight RGBA，`alpha` 与第四通道一致；合成时应使用输出 Alpha，而非重新挂原 Mask。该方法以编码 RGB `#383838` 为匹配锚点，不能保证所有底色无损一致，白底可能变深，底色噪声或弱渐变也可能被放大。开关两种状态均以 Q 为 RGB 基底；gray17 仍排除严重负值像素的 Alpha 补偿。无法估计底色时的安全透传保持不变。

- ComfyUI 内置 `Load Image.MASK` 对带 Alpha 的 PNG 通常输出反相 Alpha，直接连接本节点前应先反相。本节点输出的 `alpha` 是直接不透明度，可直接连接另一个 Mask-Guided UnMult；接 `Join Image with Alpha`、Porter-Duff 等按反相 Alpha 解释 MASK 的节点前通常也要先反相。四通道 `transparent_rgba` 可直接交给支持 RGBA 的保存节点。
- 对渐变、纹理或遮罩两侧不同背景，只能消除统一底色的近似分量。
- 完全没有可信透明/近透明区域时，底色不可观测；节点安全保留 `Alpha>0` 内的输入 RGB，只附加遮罩。
- 遮罩轮廓、强度或配准错误会留下底色残影，节点不会自行修改遮罩语义。
- 四通道 `IMAGE` 并非所有 ComfyUI 节点都接受。接 RGB-only 节点时，请先拆分/移除 Alpha，并使用单独的 `alpha` 端口参与合成。

## Seedream 分层双次校色与像素复用 V6.4

引擎快照为 `6.4.5-chromatic-contour-continuity`，包含三个兼容节点：

- `Seedream 分层双次校色与像素复用 V6.4`：全层校色、严格参考像素复用及受保护的局部残差修复。
- `Seedream 分层双次校色与像素复用 V6.4 Fast`：同一算法的 CPU 执行优化，使用至多三个工作线程；速度取决于素材和硬件。
- `Seedream V6.4 读取已对齐图层`：按自然文件名顺序读取同画布 RGBA PNG。相对目录以 ComfyUI input 为根，绝对路径亦可使用。

`reference` 必须是一张原始参考图；`images` 的批次代表同一个场景的图层，默认顶层到最底层，并非独立场景批次。图层须预先同尺寸、同位置；节点不做几何配准。参考图尺寸不同时采用预乘 Alpha 缩放。

`normalize_alpha_levels` 默认开启，执行 Alpha Levels 3–252。关闭可保留输入的 8 位 Alpha；引擎仍会将浮点 Alpha 舍入到 8 位，并不保留任意浮点 Alpha 精度。RGB 输入图层必须连接一一对应的 `image_masks`。默认 `mask_convention=comfy_transparency`，白色表示透明；使用直接不透明度时选择 `alpha_opacity`。

`color_only` 默认关闭。开启后只学习各层 RGB 颜色映射，不复用参考像素、不运行空间残差或边缘反解；Alpha Levels 为独立开关。标准和 Fast 均支持此模式。

八个输出按原顺序保留：校正 RGBA 图层、复用预览、严格复用 MASK、前后两帧差异热力图、MAE before/after/reduction、单张 straight RGBA `拼接结果`。MAE 只在双方完全不透明的共同像素统计，无共同不透明区域时报错。`heatmap_max` 默认 40，范围 1–255。输出张量位于 CPU。

示例位于 [node_families/seedream_color_reuse/examples](node_families/seedream_color_reuse/examples)。示例图片并未随仓库提供，运行前需替换参考图和图层目录；已有工作流节点 ID、参数及输出索引均保留。请使用原始模型图层重跑，避免循环输入已经校色的结果。保护、材质和轮廓判断是启发式，并不保证所有素材视觉完美；大图多层可能占用较多内存。

迁移时请停用独立目录 `ComfyUI-Seedream-Layer-Color-Reuse-V64`，避免重复注册。节点及引擎由贡献者确认为原创并同意 MIT 发布；源引擎快照哈希记录于 `node_families/seedream_color_reuse/core_provenance.json`。

## 共享颜色宽带去竖纹

**1.7.1 透明底支持：**可将 Load Image 的 IMAGE 和 MASK 分别接到 `image` 与新增可选 `mask`（白=透明），直接输出 straight RGBA。单帧 MASK 可广播到图像批次；除标准 Load Image 的全零 64×64 不透明占位 MASK 外，尺寸必须相同、不自动缩放。RGBA 可不接 MASK；两者同时提供时 Alpha 必须一致。

透明输入使用 Alpha 加权归一化滤波和专用颜色/尺度证据，隐藏 RGB 不参与分析，不烘焙黑白底。Alpha 不修复；Alpha<0.05 的 RGB 原值保留。完全不透明输入继续使用旧算法。可确认整张 MASK 对应8位 Alpha 时会纠正反相浮点往返误差，避免保存少1码值；任意高精度 MASK 不量化。MASK 是透明度，不是选区。透明分支对有效证据仍有要求，不能保证所有细小透明素材都处理成功。

```text
Load Image.IMAGE → 共享颜色宽带去竖纹.image
Load Image.MASK  → 共享颜色宽带去竖纹.mask
处理图像         → Save Image.images
```

搜索 `共享颜色宽带去竖纹`（ID `SharedColorBroadbandDestripe`），分类 `RH-Nodes/restore`。用于减轻沿竖直方向延伸的彩色波纹伪影：从单图低梯度证据学习共同 RGB 污染方向，分离结构和材质明暗，再进行两轮宽带残差扣除。无需参考图、模型或下载；不是连续场求解器。连接 `Load Image → 本节点 → Preview/Save Image`，第二个 STRING 输出为每帧 JSON 处理报告。

支持 RGB/RGBA 浮点 BHWC 批次，宽高至少 2px、有限值且在 0–1；在 CPU 逐帧处理，输出 float32、保持原尺寸。RGBA Alpha 透传；标准 Load Image 的独立 MASK 接入可选 `mask` 才能保存透明度。输入按 sRGB 编码值解释，不读取 ICC/EXIF，不做缩放或分块。

| 参数 | 默认 / 范围 | 调节建议 |
| --- | --- | --- |
| `auto_scale` | 新建节点开启 | 从固定 3–96px 探测范围估计每帧尺度，只替换上下界。旧 API 省略时保持手动。 |
| `include_near_white` | 开启 | 允许近白证据参与颜色和尺度学习；不是背景蒙版，仍校正全图。旧 API 省略亦开启。 |
| `period_min/max` | 22 / 80；2–1023 / 2.5–1024 | 手动时使用原图像素，必须 min < max；小尺度纹可尝试 10–22。并非固定周期硬切。 |
| `gain_first/second` | 0.8 / 0.9；0–1 | 降低更保守；两者为0完全旁路。 |
| `guide_sigma` | 12；0.1–64 | 越小越保护高对比结构，越大误删风险增加。 |
| `along_ratio` | 0.14；0.01–1 | 竖向污染场平滑比例；过大可能漏掉快速弯曲纹带。 |
| `across_sigma` | 0.65；0.05–8 | 横向污染场平滑σ；不是模糊最终 RGB。 |
| `min_color_support` | 6；3–100 | 最少一致证据块数量，增大更保守。 |
| `max_color_gradient` | 1.8；0.1–10 | 证据块梯度门槛，增大可能引入真实结构。 |
| `color_consensus` | 0.94；0.5–0.999 | 方向一致性门槛，增大更严格。 |
| `output_mode` | `directed8（复现原8位结果）` | 定向8位误差反馈编码，或 `float32（保留处理精度）`；标准 Save Image 仍保存8位。 |
| `mask` | 可选；HW 或 B×H×W | Load Image 透明度（1透明、0不透明）；接入后输出 RGBA。 |

颜色/尺度证据不足时原值透传，不静默猜尺度，也不代表清理成功。此算法不锁亮度、无最终输出门控或扣除幅度限幅；真实同色波浪纹理可能误删。不要重复叠加处理输出。大图 FFT 需要较多内存。估计仍在8位近似域进行，float32模式带回输入已有小数，并非高位深算法认证。

源节点包含2026-10-23自动尺度、2026-10-28近白证据和2026-10-29透明底更新；来源为未独立 Git 跟踪的本地插件文件快照。节点、核心及尺度估计由贡献者确认为原创并授权 MIT 发布。严格历史模式需同时关闭 `auto_scale` 与 `include_near_white`，使用历史手动尺度。迁移时停用独立目录 `ComfyUI-Shared-Color-Destripe`，避免相同 ID 重复加载。

## CorridorKey2 / 纯光效去背（1.8.0）

新增两个独立节点，均分类 `RH-Nodes/matting`，参数默认及六个输出顺序保留：`foreground_rgb / alpha / rgba / checker_preview / report / video`。Alpha 为 1前景、0透明，RGB 为 straight/未预乘。纯光效节点类名和 ID 为 `PureLightMatting`，旧版光效节点需重新添加并接线，附带示例已更新。

- **纯色底去背**（`CorridorKey2Matting`）：CorridorKey 2.0 模型，支持 IMAGE 帧批次或原生 VIDEO 二选一。第一次实际执行自动安装模块内私有依赖并下载约 5.08GB 固定模型，启动扫描不安装。需要 Windows x64、CPython3.12、NVIDIA CUDA 和可用的宿主 torch/torchvision、pip、Git、网络。不会升级宿主 NumPy/Transformers/torch。固定模型代码提交及权重哈希保留在 `node_families/corridorkey2/assets_manifest.json`。详细安装、参数及限制见 [安装说明](node_families/corridorkey2/INSTALL.zh-CN.md) 和 [VIDEO说明](node_families/corridorkey2/VIDEO_IO_MODES.md)。
- **纯光效去背**（`PureLightMatting`）：无模型、无下载的原创 Auto Q / UnMult 光效算法，仅用于黑/近黑均匀底烟花、火花、辉光等。无需 Mask，CPU/GPU 逐帧处理。auto_background 默认开启；纯黑源可关闭固定 B=0，避免底色估计跳变。black_threshold 默认0（0–255）、dither 默认0（0–1），提高黑点会丢弱光；白底补偿为估计。人物及实心物体请使用适当的模型节点。详见 [用途及参数](node_families/pure_light_matting/README.md) 和 [数学说明](node_families/pure_light_matting/LIGHT_EFFECTS.md)。

两者 output_mode 默认 images，video 模式仅生成 RGBA VIDEO 和报告，不分配全批 RGB/Mask/棋盘副本；未选输出分支使用 ExecutionBlocker。VIDEO 保留源帧率、音频及元数据，IMAGE→VIDEO 使用 fps（默认24）。原生 VIDEO 要求支持相应 ComfyUI API。并非流式解码，长视频仍需要输入和结果内存、CorridorKey 还需临时磁盘。

透明 PNG：rgba → Save Image。透明视频：video → GetVideoComponents → SaveWEBM（vp9）；MP4/H264 无 Alpha。该内置 WebM 工作流不保存音频，VIDEO 对象本身保留音频。工作流在两模块的 example_workflows/，导入后选择自己的素材。

PureLightMatting 由贡献者确认原创及公开发布权，授权 MIT。CorridorKey2 的集成和重新分发授权由贡献者确认，其代码仍为 Corridor Key Licence，原许可证与第三方声明保留；根 MIT 不覆盖它。详见 [第三方声明](THIRD_PARTY_NOTICES.md)。源码为2026-11-16本地文件快照，原文件哈希在各模块 source_snapshot.json。

同一 ComfyUI 中启用独立旧插件与统一节点会重复注册相同 ID，迁移时将对应独立插件移至 custom_nodes 外备份再重启。

本次验证：真实 ComfyUI 注册24节点；纯光效 IMAGE/原生 VIDEO、Alpha 与帧率保留通过；CorridorKey2 使用现有已验证私有依赖和权重的临时副本，完成256×256单帧 CUDA 推理（float32 RGBA）。干净机器首次 pip 安装和网络权重下载未做端到端验证；引导、下载校验、失败恢复由单元测试覆盖。

## Y367 周期横竖纹去退化（1.9.1）

仅保留 **Y367-FAST CF1 异常保护**（CF1轮廓方向保护 + ST1窄过渡 + PO1局部异常回撤），ID `Y367CF1ProtectedDestripe`，分类 `RH-Nodes/restore`。基础CF1、CE4及CE4异常保护已清理，旧节点工作流需手动换成保留节点并重新接线；保留节点的ID、参数及三个输出不变。

`Load Image.IMAGE → image`，透明图片另接 `Load Image.MASK → mask`，处理图像 → Save Image。MASK 为透明度（1透明），不是去纹选区；原尺寸、单帧可广播，RGBA 与 MASK 同接须一致。Alpha<0.95 的 RGB 原值保护，Alpha 保留。

`orientation` 默认 both，可选 vertical/horizontal/both；固定48周期、每轴五轮逻辑更新，不自动搜索频率。分析最长边至多640；所选轴分析尺寸须大于120像素，因此小图及极细长素材可能被拒绝。输入仅接受原生8位 RGB/RGBA 的0–1 BHWC，不静默量化任意 FLOAT、HDR 或16位图。CPU逐帧批处理，最多4核预算且执行后恢复线程设置；没有子进程或独立Python。

`output_mode` 默认 actual8，使用冻结定向8位编码；float32 返回最终保护后的FLOAT，标准Save Image仍保存8位，并不等同actual8。使用 ComfyUI V3 API，输出处理图像、删除量×16、报告。删除量×16以128灰为零，actual8基于真实8位输出，float32基于最终FLOAT。

随包 CNN 权重约101KiB，首次执行有Numba JIT耗时，需要可写缓存位置；安装依赖见根 requirements.txt（numba>=0.65.1、threadpoolctl>=3.6.0）。源环境使用NumPy2.4.4/SciPy1.17.1/Pillow12.2/OpenCV4.13，接入保留根现有下限；需支持 `comfy_api.latest.io` 的 ComfyUI，缺少V3时不注册此节点。

ST1/PO1是风险回撤，不是真实退化判断；可能少删近轮廓真纹、留下弱尖峰和残留，不保证无损。IMAGE不传递ICC。详细原算法说明见 [Y367说明](node_families/y367_destripe/README.md)，原创及权重MIT授权、冻结哈希见第三方声明和source_snapshot.json。安装统一插件后将独立Y367-FAST备份移至custom_nodes外，避免重复ID。

原1.9.0接入完成源输出差分验证；1.9.1清理后重新核对保留节点与合并前CF1异常保护数值一致。根依赖较低版本组合未逐一验证。Numba缓存包含导入模块名，移动插件或以临时名称进行测试后须使用独立NUMBA_CACHE_DIR或清理该插件的旧JIT缓存再启动；测试建议使用临时缓存，避免写入生产插件缓存。

## Native CorridorKey2 / VRMBG3-V6（1.10.0）

新增独立节点族，分类均为 `RH-Nodes/matting`；安装依赖见根requirements.txt（增加timm、imageio-ffmpeg、pymatting）。两模块的源码与wheel均不提供权重，checkpoint须另行放入ComfyUI `models/checkpoints/`，不使用Git LFS。

**纯色底去背（宿主依赖版）**（`CorridorKey2Native`）保留源V3 IMAGE/VIDEO接口和六输出。复用ComfyUI现有Python/site-packages，实际推理在主进程执行，基础模型和Stage1/2通过ModelPatcher管理；不创建python_deps/私有环境，不在执行时运行pip。优先使用已安装utils3d，仅缺失时使用随模块的源码。默认完整checkpoint `corridorkey2_full.safetensors` 约4.94GB，含Stage1/2、C-RADIO、MoGe和RVM，精度不变；存在合法合并文件时不访问原多文件权重。默认文件缺失时首次执行沿用官方固定manifest下载原权重并CPU转换/逐张量验证，需要额外空间。需NVIDIA CUDA及支持V3的ComfyUI，普通SD加载器不能读该checkpoint。Alpha收缩/羽化默认0/0，先灰度腐蚀再Gaussian，只改Alpha，不改预测straight RGB。详见[Native说明](node_families/corridorkey2_native/README.md)。

**VRMBG3-V6**保留五节点：模型加载、IMAGE时序去背、原生VIDEO去背、加载视频帧、保存透明MOV+预览。默认私有 `localhalo381_epoch004_s000071232.safetensors`（约844MiB），严格SHA校验；兼容旧V6_ep2，需自行取得合法文件，无自动下载。IMAGE是连续视频序列，temporal默认True，每次调用重置历史；模型像素预算至多1M，输出恢复原生尺寸。FP32权重/BF16前向默认，offload_after默认True。Alpha为1前景，收缩/羽化默认0/0；颜色反算默认关闭，开启后multilevel（PyMatting）或legacy_q，不改变Alpha和模型历史。详见[VRMBG说明](node_families/vrmbg3_v6/README.md)。

VRMBG文件VIDEO超过1GiB RGB采用逐帧解码+FP32磁盘映射，保留全部帧及时序，临时盘需求另见说明；VFR拒绝，不静默重定时。保存透明ProRes4444或qtrle MOV、棋盘MP4、可选16位Alpha和元数据，音频显式传接；预览JS位于根web/，重启后端并刷新浏览器加载。Native输出VIDEO保留源帧率/音频，images/video输出分支互斥。

模型代码均保留各自上游许可及授权声明，BRIA和CorridorKey源码不属于根MIT范围，详见第三方声明。两个源插件是本地非独立Git文件快照，原哈希已保存。各自示例工作流随包提供，需选择自己的素材。迁移时将同ID的独立插件移至custom_nodes外备份，避免重复注册。

本次验证：真实ComfyUI注册31节点；Native版无原weights/vfms目录，仅用合并checkpoint完成两帧256×256 GPU推理，默认IMAGE及Alpha后处理VIDEO与源插件逐值一致。VRMBG默认/Alpha清理/multilevel/legacy_q四组双帧GPU输出与源一致；原生VIDEO帧率和音频、透明qtrle MOV及Alpha16回读、预览载荷通过。检查源码和wheel均无新增权重。全新环境下载转换及长视频/浏览器预览未做本次端到端验证，源记录不替代这些检查。

**1.10.1 修复：**VRMBG3 加载器现在动态读取 ComfyUI `checkpoints` 的文件列表和路径解析，支持 `extra_model_paths.yaml` 中的外部模型目录、子目录及文件链接，并保留旧 VRMBG3 路径。裸文件名仅在子目录匹配唯一时自动定位；重名时选择完整子路径。模型列表、加载和 `IS_CHANGED` 使用相同路径规则，详见 [VRMBG说明](node_families/vrmbg3_v6/README.md)。

## Native CorridorKey2 主进程模型管理（1.11.1）

宿主依赖版不再启动独立 CUDA worker。基础模型、Stage1、Stage2 通过 ComfyUI `ModelPatcher` / `load_models_gpu` 管理，成功后保留模型，显存允许时热驻留，按需由管理器卸载；异常/取消时卸载并清理本次临时资源。Native 只缓存一个 checkpoint，随节点对象缓存清除而释放。节点 ID、checkpoint 来源、六输出和模型计算保持不变；`low_vram` 默认改为关闭，显存紧张时可手动开启，已有工作流保存的设置不被覆盖。普通版 `CorridorKey2Matting` 保持原样。

初版迁移已验证低显存和非低显存路径与迁移前同配置五帧输出一致，取消及注入 OOM 清理通过；97 帧 960×960 实际队列及透明 VP9 输出也通过。这些历史验证使用执行后主动卸载的初版，不是新热缓存性能数据。云端其他进程占用的归属仍需平台核实，这些结果不保证云端不再 OOM。详见 [Native说明](node_families/corridorkey2_native/README.md)。

VRMBG3 的 IMAGE / 原生 VIDEO 去背统一默认 `offload_after=False`，同样采用“保留模型、尽量热驻留、管理器按需卸载”。显式开启仍主动搬回 CPU 并保留模型；已有工作流的 True 不强制覆盖。每个视频独立重置历史，失败时清理激活并卸载。详见 [VRMBG3 说明](node_families/vrmbg3_v6/README.md)。

## 透明图拆分 / 粒子重组（1.12.0）

新增两个独立 V3 节点，分类 `RH-Nodes/matting`：**透明图拆分**（`TransparentCanvasSplit`）按网格或 Alpha 连通区域拆成 RGBA 列表；**粒子重组**（`TransparentCanvasParticleReorder`）读取粒子布局，调整相对间距并预览。支持批次、小画布/完整画布；保留源 ID、参数、默认值、输出和算法，不新增依赖或模型。

透明 mask 使用 Load Image 的白色=透明约定；去背节点的前景 MASK 需先反相。原独立插件不应与 RH-nodes 同时启用，以免同名 ID 重复注册。输入输出、阈值、自动网格限制、示例和 MIT 授权见 [模块说明](node_families/transparent_canvas_split/README.md)。

## 目录维护（1.12.1）

节点实现统一位于 `node_families/<节点族>/`，入口 `__init__.py` 只导出 ComfyUI 注册表和前端目录；原有逐族导入及异常隔离原样放在 `registration.py`。`web/`、`tests/`、`docs/`、`skills/` 保留根目录。此次仅调整位置和导入/资源引用，不改节点 ID、接口、算法、默认值或模型生命周期。

目录说明、节点族索引和旧本地资源迁移注意事项见 [维护目录说明](docs/DIRECTORY_LAYOUT.md)。使用旧版本的普通 CorridorKey2 或模块内模型目录时，更新前先备份被 Git 忽略的私有依赖、下载权重和缓存，停后端后迁移到对应新目录；宿主 `ComfyUI/models/checkpoints` 不需要移动。

**1.12.2：**同步 `.gitattributes` 到搬迁后的路径，避免 Windows Git 的换行转换改变 VRMBG3 固定 BRIA 源文件字节；保留原哈希校验，不改算法。已安装 1.12.1 的 Windows Git 工作区若曾被转换为 CRLF，需先备份并核对这三个文件只存在换行差异，再恢复仓库原始字节；具体文件见 [维护目录说明](docs/DIRECTORY_LAYOUT.md)。

## 验证

使用 ComfyUI 的 Python 并在仓库目录运行：

```powershell
& "C:\path\to\ComfyUI\.venv\Scripts\python.exe" -m unittest discover -s tests -p "test_*.py" -v
```

当前集成测试使用合成图像和最小 ComfyUI API 桩，不依赖个人素材或固定本机输出目录。测试覆盖根注册、单帧/批次、方法 B、UnMult 黑底/纯色底/遮罩反算、鲁棒校色、遮罩羽化、大物体遮罩、受限合成及 16 位保存核心路径。实际加载验证仍应在 ComfyUI 中执行。

真实 ComfyUI 导入及加载/恢复/16 位保存冒烟测试还覆盖标准 Load Image/MASK → 去竖纹 → Save Image 的透明 PNG 和完整8位 Alpha 往返；使用系统临时目录，不启动服务或写入用户输出目录：

```powershell
& "C:\path\to\ComfyUI\.venv\Scripts\python.exe" tests\run_comfyui_integration.py --comfyui "C:\path\to\ComfyUI"
```

## 维护与新增节点

接入后续节点时，请遵循 [docs/ADDING_NODES.md](docs/ADDING_NODES.md)；该流程也已安装为本机 Codex 技能 `comfyui-node-integration`。仓库会保留节点 ID，避免破坏已有工作流。

提交与合并流程见 [skills/comfyui-git-workflow/SKILL.md](skills/comfyui-git-workflow/SKILL.md)：`main` 只接受 PR，作者自查后自行合并，冒烟检查只作记录、不构成合并条件。

## 来源与许可

`Comic Outline Detect` 整合自 [dakun333/ComfyUI-ComicOutline](https://github.com/dakun333/ComfyUI-ComicOutline) 的已发布实现（核对提交 `baf6d0f`）。Original Pixel Restore 与 Robust Masked Color Match 由本次提交者确认为原创代码，并授权并入本仓库按 MIT 许可证发布；首次公开版本以加入本仓库的提交为来源快照。项目许可详见 [LICENSE](LICENSE)。

UnMult Python 实现由本次提交者确认为独立原创，仅参考公开数学行为与公式，不包含从 After Effects AEX 提取、反编译或复制的实现代码，并授权并入本仓库按 MIT 许可证发布。首次公开版本以加入本仓库的提交为来源快照。历史兼容节点 ID 中的名称仅用于已有工作流识别。

`method=B` 依赖单独安装的 GPL 软件包 PyMaxflow 1.3.2；仓库不包含其源码或二进制文件。依赖许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
