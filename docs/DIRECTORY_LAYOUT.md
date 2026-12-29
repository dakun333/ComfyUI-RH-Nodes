# 维护目录说明

1.12.1 仅整理源码位置和对应导入、测试、打包及文档引用，不调整算法、节点 ID、接口、默认值或模型生命周期，也不合并不同节点族的实现。

## 根目录

```text
ComfyUI-RH-Nodes/
├── __init__.py              # ComfyUI 入口、注册表与 WEB_DIRECTORY 导出
├── registration.py          # 原有逐族注册、重复 ID 检查与导入错误隔离
├── node_families/           # 所有节点族实现，各自保留资源和许可
├── web/                    # ComfyUI 前端扩展，位置不变
├── tests/                  # 回归及真实 ComfyUI 集成检查
├── docs/                   # 总体开发、接入与维护说明
├── skills/                 # 仓库协作流程
├── .github/                # PR 模板和 CI
├── README.md
├── THIRD_PARTY_NOTICES.md
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## 节点族索引

所有下列目录均位于 `node_families/`：

| 目录 | 内容 | 旧位置 |
| --- | --- | --- |
| `reference_color_restore/` | 参考图颜色还原 | 根 `nodes.py`、`algorithm.py` |
| `comic_outline/` | 漫画轮廓 | 根 `comic_outline.py` |
| `bbox_mask_reference/` | BBOX 参考与还原 | 根 `bbox_mask_reference.py` |
| `unmult/` | 自动与遮罩 UnMult | 根 `mekajiki_unmult.py`、两个 `unmult_*.py` |
| `original_pixel_restore/` | 原像素恢复 | 同名根目录 |
| `robust_masked_color_match/` | 鲁棒校色与保核羽化 | 同名根目录 |
| `seedream_color_reuse/` | Seedream 图层颜色复用 | 同名根目录 |
| `shared_color_destripe/` | 共享色宽带去纹 | 同名根目录 |
| `y367_destripe/` | Y367 保护去纹 | 同名根目录 |
| `corridorkey2/` | 隔离 worker 版纯色底去背 | 同名根目录 |
| `corridorkey2_native/` | 宿主依赖版纯色底去背 | 同名根目录 |
| `pure_light_matting/` | 纯光效去背 | 同名根目录 |
| `vrmbg3_v6/` | VRMBG3 五节点 | 同名根目录 |
| `transparent_canvas_split/` | 透明图拆分与粒子重组 | 同名根目录 |

原单文件节点族只增加必要的包入口；已有大型节点族内部文件不再拆分。模型模块的 `runtime/`、`vendor/`、来源快照、许可证和示例继续跟随各自节点族，不移动到共享目录。源码目录不再按菜单分类增加层级。

## 以后新增节点

1. 新建 `node_families/<节点族>/`；实现、说明、示例和来源记录放在该目录。
2. 在 `registration.py` 增加独立注册块，沿用导入失败隔离和重复 ID 检查。
3. 同步 `pyproject.toml` 的包目录、资源与许可声明，以及必要的 `.gitignore` 规则。
4. 添加 `tests/` 回归、更新根 README 索引。不要顺带抽取公共工具或改变其他节点接口。

## 更新旧安装的本地资源

Git 只移动受版本控制的源码，**不会自动搬迁被忽略的权重、私有依赖、日志和缓存**。更新前先停 ComfyUI 后端，备份原插件及这些资源；更新后逐族迁移到 `node_families/<原目录名>/`，遇到同名文件先比较，不覆盖新源码。

- 普通 CorridorKey2：原 `corridorkey2/python_deps/`、下载的 `runtime/weights/`、`runtime/vfms/`、`.hf_cache/`、校验标记及日志需单独盘点。只搬本地资源，不用旧 `runtime/` 整体覆盖新代码，否则可能重新安装/下载。
- Native：若仍有模块内旧多文件权重、下载缓存或日志，同样迁移到对应新节点族。`ComfyUI/models/checkpoints` 下的完整 checkpoint 不移动。
- VRMBG3：若使用模块内旧 `models/`，搬至 `node_families/vrmbg3_v6/models/`；宿主 checkpoints 与外部模型目录不变。
- Y367：随源码的 `guarded_runtime/model.npz` 已随目录移动；旧 Numba 缓存可保留备份，新路径首次运行可能重新编译。
- `__pycache__/`、`build/`、`dist/`、`*.egg-info/` 是本地生成文件，不提交；清理前确认来源，优先移入源码树外的备份目录，不删除不明文件。

节点工作流通过 ID 引用而非 Python 包路径，因此既有工作流不需要改 ID。自写脚本若直接导入旧包路径，需更新为 `<插件包>.node_families.<节点族>`；命令行安装/转换脚本也改用新的文件位置。此版本不增加旧路径的兼容副本，以免重新出现两套实现。

## Windows Git 精确字节保护（1.12.2）

`.gitattributes` 的上游文件格式规则必须随源码目录一起移动。VRMBG3 的 `vendor/bria_vrmbg3/model.py`、`vrmbg3_config.py`、`config.json` 使用 `-text` 保留仓库原始换行，加载器继续检查原 SHA-256，不放宽或重新计算允许值。

1.12.1 遗漏了这些路径，`core.autocrlf=true` 的 Windows Git 检出可能把文件转换为 CRLF，从而报 `Pinned BRIA source changed`。更新到 1.12.2 后，新检出已受保护；但 Git 不保证仅改变属性时自动重写已有文件。已有安装应先备份这三份源码，确认与 Git blob 的差异仅是 CRLF/LF 后，恢复仓库原始字节。若包含其他修改，不要直接覆盖，应先复核本地修改。无需改系统 Git 配置，也不要修改模型权重。
