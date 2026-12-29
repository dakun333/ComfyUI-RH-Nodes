"""Transparent sprite splitting and particle layout; MIT-authorized local snapshot."""
import json

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from comfy.utils import repeat_to_batch_size
from comfy_api.latest import io, ui
from comfy_extras.nodes_compositing import resize_mask


NEIGHBORS_8 = np.ones((3, 3), dtype=bool)
EDGE_ALPHA = 8 / 255
COMPONENT_ALPHA = 16 / 255
MAX_GRID_COUNT = 128
GRID_GAP_RATIO = 1 / 8
MAX_PREVIEW_EDGE = 2048


def _with_alpha(image, mask):
    if image.shape[-1] == 1:
        image = image.expand(*image.shape[:-1], 3)
    if mask is None:
        if image.shape[-1] == 4:
            return image
        return torch.cat((image, torch.ones_like(image[..., :1])), dim=-1)

    mask = mask.to(device=image.device, dtype=torch.float32)
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.shape[-2:] != image.shape[1:3]:
        mask = resize_mask(mask, image.shape[1:3])
    batch_size = max(len(image), len(mask))
    rgb = repeat_to_batch_size(image[..., :3], batch_size)
    alpha = repeat_to_batch_size(1.0 - mask, batch_size).clamp(0, 1)
    return torch.cat((rgb, alpha.unsqueeze(-1)), dim=-1)


def _equal_edges(length, count):
    if count > length:
        raise ValueError("网格的行数或列数超过图像对应方向的像素数。")
    return [index * length // count for index in range(count + 1)]


def _edge_candidates(profiles, gap_ratio, *, local=False):
    bands, length = profiles.shape
    peak = profiles.max(axis=1, keepdims=True)
    active = peak[:, 0] > 0
    active_count = np.count_nonzero(active)
    if not active_count:
        yield np.tile([0, length], (bands, 1)), 0
        return

    limit = peak * gap_ratio
    occupied = profiles > limit
    starts = occupied & ~np.pad(occupied[:, :-1], ((0, 0), (1, 0)))
    occupied_prefix = np.pad(occupied.cumsum(axis=1), ((0, 0), (1, 0)))

    # A single empty pixel is enough for a clean cut. Prefer empty space on both sides.
    before, after = profiles[:, :-1], profiles[:, 1:]
    crossing = np.minimum(before, after)
    cost = crossing + (before + after) / (4 * peak + 1)
    # A crowded band can share the grid supported by a majority of the other bands.
    runs = starts.sum(axis=1)
    required = active_count // 2 + 1 if local and gap_ratio else active_count
    max_count = min(int(np.sort(runs[active])[-required]), MAX_GRID_COUNT)
    band_indices = np.arange(bands)
    for count in range(max_count, 1, -1):
        step = length / count
        radius = int(step * 0.26)
        edges = np.zeros((bands, count + 1), dtype=int)
        edges[:, -1] = length
        supported = active & (runs >= count)
        ink = 0
        for index in range(1, count):
            nominal = round(index * step)
            positions = np.arange(max(1, nominal - radius), min(length - 1, nominal + radius) + 1)
            scores = cost[:, positions - 1] + np.abs(positions - nominal) / (4 * max(1, radius))
            cuts = positions[scores.argmin(axis=1)]
            cut_ink = crossing[band_indices, cuts - 1]
            supported &= cut_ink <= limit[:, 0]
            if np.count_nonzero(supported) < required:
                break
            edges[:, index] = cuts
            ink += int(cut_ink.sum())
        else:
            occupied_cells = np.diff(np.take_along_axis(occupied_prefix, edges, axis=1), axis=1)
            if (occupied_cells[active] > 0).all():
                yield edges, ink
                if supported.sum() == active_count:
                    return
                required = active_count
    yield np.tile([0, length], (bands, 1)), 0


def _grid_cells(strips, splits, *, by_column=False):
    if by_column:
        return tuple((edges[row], edges[row + 1], left, right)
                     for row in range(len(splits[0]) - 1)
                     for (left, right), edges in zip(strips, splits))
    return tuple((top, bottom, left, right) for (top, bottom), edges in zip(strips, splits)
                 for left, right in zip(edges, edges[1:]))


def _grid_candidates(foreground, rows, columns, gap_ratio):
    axes = []
    for plane, count in ((foreground, rows), (foreground.T, columns)):
        if count:
            axes.append((_equal_edges(plane.shape[0], count), 0))
        else:
            (edges,), ink = next(_edge_candidates(plane.sum(axis=1)[None], gap_ratio))
            axes.append((edges, ink))
    (ys, row_ink), (xs, column_ink) = axes
    row_ranges = list(zip(ys, ys[1:]))
    yield _grid_cells(row_ranges, [xs] * len(row_ranges)), row_ink + column_ink

    for by_column, plane, fixed_edges, fixed_ink, count in (
        (False, foreground, ys, row_ink, columns),
        (True, foreground.T, xs, column_ink, rows),
    ):
        if count or len(fixed_edges) <= 2:
            continue
        strips = list(zip(fixed_edges, fixed_edges[1:]))
        profiles = np.stack([plane[low:high].sum(axis=0) for low, high in strips])
        for splits, ink in _edge_candidates(profiles, gap_ratio, local=True):
            yield _grid_cells(strips, splits, by_column=by_column), fixed_ink + ink


def _nearest_grid_subject(labels, rectangles, neighbors, number, area, box):
    distances = []
    y0, y1, x0, x1 = box
    for tile in neighbors:
        top, bottom, left, right = rectangles[tile]
        areas = np.bincount(labels[top:bottom, left:right].ravel(), minlength=number + 1)
        areas[0] = areas[number] = 0
        if areas.max() < 4 * area:
            return None
        patch = labels[min(top, y0):max(bottom, y1), min(left, x0):max(right, x1)]
        # Similar-sized nearby details can support the same tile as the main subject.
        support = np.flatnonzero(areas >= area)
        distance = ndimage.distance_transform_edt(~np.isin(patch, support))
        distances.append((np.median(distance[patch == number]), tile))
    distances.sort()
    if distances[0][0] < 0.8 * distances[1][0]:
        return distances[0][1]
    return None


def _keep_grid_components(rectangles, foreground, alpha):
    original_owner = np.empty(foreground.shape, dtype=np.int32)
    bounds = [list(rectangle) for rectangle in rectangles]
    for index, (top, bottom, left, right) in enumerate(rectangles):
        original_owner[top:bottom, left:right] = index
    owner = original_owner.copy()
    populated = np.bincount(original_owner[foreground], minlength=len(bounds)) > 0
    # Faint fringes can connect two otherwise separate pieces across a cut.
    labels, _ = ndimage.label(alpha >= COMPONENT_ALPHA, structure=NEIGHBORS_8)
    height, width = labels.shape
    for number, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        top, bottom = max(0, ys.start - 2), min(height, ys.stop + 2)
        left, right = max(0, xs.start - 2), min(width, xs.stop + 2)
        region = np.s_[top:bottom, left:right]
        candidate_region = original_owner[region]
        if candidate_region.min() == candidate_region.max():
            continue
        region_labels = labels[region]
        component = region_labels == number
        tiles, counts = np.unique(candidate_region[component], return_counts=True)
        dominant = counts.argmax()
        tile = tiles[dominant]
        area = counts.sum()
        if len(tiles) == 1 or counts[dominant] * 4 < area * 3:
            # A small detached detail near a cut can follow the closer subject.
            neighbor = _nearest_grid_subject(labels, rectangles, np.unique(candidate_region), number, area,
                                             (top, bottom, left, right))
            if neighbor is not None:
                tile = neighbor
            elif len(tiles) > 1:
                return None
        if len(tiles) == 1 and tile == tiles[0]:
            continue

        fringe = ndimage.binary_dilation(component, structure=NEIGHBORS_8, iterations=2)
        fringe &= (region_labels == 0) & (alpha[region] > 0)
        keep = component | fringe
        region_owner = owner[region]
        region_owner[keep] = tile
        moved_y, moved_x = np.where(keep)
        y0, y1, x0, x1 = bounds[tile]
        bounds[tile] = [min(y0, top + moved_y.min()), max(y1, top + moved_y.max() + 1),
                        min(x0, left + moved_x.min()), max(x1, left + moved_x.max() + 1)]
    if not np.array_equal(populated, np.bincount(owner[foreground], minlength=len(bounds)) > 0):
        return None
    return bounds, owner


def _center_tile(tile):
    alpha = tile[..., 3]
    foreground = alpha >= EDGE_ALPHA
    if not foreground.any():
        foreground = alpha > 0
    ys = foreground.any(dim=1).nonzero().flatten()
    if not ys.numel():
        return tile.clone(memory_format=torch.contiguous_format)
    xs = foreground.any(dim=0).nonzero().flatten()

    height, width = tile.shape[:2]
    dy = (height - 1 - int(ys[0]) - int(ys[-1])) // 2
    dx = (width - 1 - int(xs[0]) - int(xs[-1])) // 2
    if dx == dy == 0:
        return tile.clone(memory_format=torch.contiguous_format)

    top, bottom = max(0, -dy), min(height, height - dy)
    left, right = max(0, -dx), min(width, width - dx)
    centered = tile.new_zeros(tile.shape)
    centered[top + dy:bottom + dy, left + dx:right + dx] = tile[top:bottom, left:right]
    return centered


def _auto_grid(alpha, rows, columns):
    foreground = alpha >= EDGE_ALPHA
    if not rows and not columns:
        tried = set()
        candidates = _grid_candidates(foreground, 0, 0, GRID_GAP_RATIO)
        for rectangles, ink in sorted(candidates, key=lambda option: (-len(option[0]), option[1])):
            if not ink:
                return rectangles, None
            if rectangles in tried:
                continue
            tried.add(rectangles)
            repaired = _keep_grid_components(rectangles, foreground, alpha)
            if repaired is not None:
                return repaired
    rectangles, _ = max(_grid_candidates(foreground, rows, columns, 0), key=lambda option: len(option[0]))
    return rectangles, None


def _grid_tiles(rgba, rows, columns, center_content=False, *, full_canvas=False):
    height, width = rgba.shape[:2]
    if rows and columns:
        ys, xs = _equal_edges(height, rows), _equal_edges(width, columns)
        rectangles, owner = _grid_cells(zip(ys, ys[1:]), [xs] * rows), None
    else:
        alpha = rgba[..., 3].detach().to(device="cpu", dtype=torch.float32).numpy()
        rectangles, owner = _auto_grid(alpha, rows, columns)
    for index, (top, bottom, left, right) in enumerate(rectangles):
        tile = rgba[top:bottom, left:right]
        if owner is not None:
            keep = torch.from_numpy(owner[top:bottom, left:right] == index).to(device=rgba.device)
            tile = torch.where(keep[..., None], tile, 0)
        if full_canvas:
            yield _place_piece(tile[None], width, height, left, top)
        else:
            yield (_center_tile(tile) if center_content else tile.clone(memory_format=torch.contiguous_format))[None]


def _particle_regions(rgba, threshold):
    alpha = rgba[..., 3].detach().to(device="cpu", dtype=torch.float32).numpy()
    # Load Image passes 1 - alpha as float32, so inverting it can round alpha down.
    level = np.float32(threshold / 255)
    one = np.float32(1)
    level = float(min(level, one - (one - level)))
    core = alpha >= level
    labels, count = ndimage.label(core, structure=NEIGHBORS_8)
    if not count:
        return labels

    # Separate the cores first so a faint alpha fringe cannot join two particles.
    edge_labels, edge_count = ndimage.label(alpha >= min(EDGE_ALPHA, level), structure=NEIGHBORS_8)
    supported = np.zeros(edge_count + 1, dtype=bool)
    supported[edge_labels[core]] = True
    distance, nearest = ndimage.distance_transform_edt(~core, return_indices=True)
    keep = supported[edge_labels] | ((alpha > 0) & (distance <= 2))
    return np.where(keep, labels[tuple(nearest)], 0)


def _particle_tiles(rgba, islands, padding):
    for number, (ys, xs) in enumerate(ndimage.find_objects(islands), 1):
        region = torch.from_numpy(islands[ys, xs] == number).to(device=rgba.device)
        height, width = region.shape
        canvas = rgba.new_zeros((1, height + 2 * padding, width + 2 * padding, 4))
        canvas[0, padding:padding + height, padding:padding + width] = torch.where(
            region[..., None], rgba[ys, xs], 0)
        yield canvas, xs.start - padding, ys.start - padding


def _particle_preview(piece, x, y):
    rgba = _with_alpha(piece, None)[0].detach().to(device="cpu", dtype=torch.float32).numpy()
    visible = rgba[..., 3] > 0
    rows = np.flatnonzero(visible.any(axis=1))
    if not len(rows):
        return None
    columns = np.flatnonzero(visible.any(axis=0))
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(columns[0]), int(columns[-1]) + 1
    # Rounding keeps the 8-bit source alpha after the Load Image mask inversion.
    pixels = np.rint(np.clip(rgba[top:bottom, left:right], 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(pixels), x + left, y + top


def _preview_layout(layers, width, height, left, top):
    scale = min(1, MAX_PREVIEW_EDGE / max(width, height))
    canvas = Image.new("RGBA", (max(1, round(width * scale)), max(1, round(height * scale))))
    for image, x, y in layers:
        x, y = x - left, y - top
        dest_x, dest_y = round(x * scale), round(y * scale)
        if scale < 1:
            size = (max(1, round((x + image.width) * scale) - dest_x),
                    max(1, round((y + image.height) * scale) - dest_y))
            image = image.resize(size, Image.Resampling.LANCZOS)
            dest_x, dest_y = min(dest_x, canvas.width - 1), min(dest_y, canvas.height - 1)
        canvas.alpha_composite(image, dest=(dest_x, dest_y))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255)


def _place_piece(piece, width, height, x, y):
    piece_height, piece_width, channels = piece.shape[1:]
    canvas = piece.new_zeros((1, height, width, channels))
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + piece_width), min(height, y + piece_height)
    if left < right and top < bottom:
        canvas[:, top:bottom, left:right] = piece[:, top - y:bottom - y, left - x:right - x]
    return canvas


class TransparentCanvasSplit(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TransparentCanvasSplit",
            display_name="透明图拆分",
            category="RH-Nodes/matting",
            description="按网格或 Alpha 连通区域拆分图像。每个结果都是带透明通道的独立画布。",
            search_aliases=["网格拆分", "粒子拆分", "独立岛", "split sprite sheet", "connected components"],
            inputs=[
                io.Image.Input("image", display_name="图像"),
                io.DynamicCombo.Input("mode", display_name="模式", options=[
                    io.DynamicCombo.Option("网格型", [
                        io.Int.Input("rows", display_name="行数", default=0, min=0, max=MAX_GRID_COUNT,
                                     tooltip="0 为根据透明区域自动估计行数。大于 0 时等分图像高度。"),
                        io.Int.Input("columns", display_name="列数", default=0, min=0, max=MAX_GRID_COUNT,
                                     tooltip="0 为根据透明区域自动估计列数。大于 0 时等分图像宽度。"),
                        io.Boolean.Input("center_content", display_name="内容居中", default=False, optional=True,
                                         tooltip="仅在输出小画布时生效。把同一格的内容整体移到中央，保留内容间距。按 Alpha 8/255 以上的像素定位，整格更淡时使用所有非零 Alpha。"),
                    ]),
                    io.DynamicCombo.Option("粒子型", [
                        io.Int.Input("alpha_threshold", display_name="Alpha 阈值", default=193, min=1, max=255,
                                     tooltip="按 8 邻域确定各岛。提高阈值可分开由半透明像素相连的区域。"),
                        io.Int.Input("padding", display_name="透明留边", default=8, min=0, max=512,
                                     tooltip="每个岛裁到自身范围后，四边增加的透明像素数。"),
                    ]),
                ]),
                io.Mask.Input("mask", display_name="透明蒙版", optional=True,
                              tooltip="接 Load Image 的 MASK。白色为透明。输入图像自带 Alpha 时可以留空。"),
                io.Boolean.Input("full_canvas", display_name="输出完整画布", default=False, optional=True,
                                 tooltip="网格型和粒子型共用。开启时每张图都与原图同尺寸，内容保留原图位置。"),
            ],
            outputs=[
                io.Image.Output(display_name="RGBA 画布", is_output_list=True),
                io.String.Output(display_name="粒子布局",
                                 tooltip="粒子型输出原图尺寸及每个粒子的原坐标。与 RGBA 画布一起连接到粒子重组。"),
            ],
        )

    @classmethod
    def execute(cls, image, mode, mask=None, full_canvas=False) -> io.NodeOutput:
        rgba = _with_alpha(image, mask)
        if mode["mode"] == "网格型":
            args = (mode["rows"], mode["columns"], mode.get("center_content", False))
            return io.NodeOutput(
                [piece for frame in rgba for piece in _grid_tiles(frame, *args, full_canvas=full_canvas)], "")

        pieces, frames = [], []
        for frame in rgba:
            height, width = frame.shape[:2]
            islands = _particle_regions(frame, mode["alpha_threshold"])
            positions = []
            for number, (piece, x, y) in enumerate(_particle_tiles(frame, islands, mode["padding"]), 1):
                piece_height, piece_width = piece.shape[1:3]
                positions.append({"id": number, "x": x, "y": y, "width": piece_width, "height": piece_height})
                pieces.append(_place_piece(piece, width, height, x, y) if full_canvas else piece)
            frames.append({"width": width, "height": height, "particles": positions, "full_canvas": full_canvas})
        if not pieces:
            raise ValueError("粒子型没有找到前景像素。请检查透明蒙版或降低 Alpha 阈值。")
        return io.NodeOutput(pieces, json.dumps({"frames": frames}))


class ParticleReorder(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TransparentCanvasParticleReorder",
            display_name="粒子重组",
            category="RH-Nodes/matting",
            description="调整并预览粒子的位置。输出的画布形式跟随透明图拆分。",
            search_aliases=["粒子排序", "粒子布局", "reorder particles", "sprite layout"],
            is_input_list=True,
            is_output_node=True,
            inputs=[
                io.Image.Input("images", display_name="RGBA 画布"),
                io.String.Input("layout", display_name="粒子布局", force_input=True),
                io.Float.Input("spacing", display_name="相对间距", default=1.0, min=0.0, max=10.0, step=0.05,
                               tooltip="1 保持原位，0.5 收拢，2 拉开。重组画布会扩展到包含所有粒子。"),
            ],
            outputs=[
                io.Image.Output(display_name="RGBA 画布", is_output_list=True),
                io.String.Output(display_name="调整后布局",
                                 tooltip="各项与输出图像顺序一致。x、y 是含留边粒子相对重组画布的左上角坐标。"),
            ],
        )

    @classmethod
    def execute(cls, images, layout, spacing) -> io.NodeOutput:
        if not all(layout):
            raise ValueError("请连接「透明图拆分」粒子型的布局输出。")
        try:
            frames = [frame for document in layout for frame in json.loads(document)["frames"]]
            count = sum(len(frame["particles"]) for frame in frames)
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("粒子布局格式有误，请连接粒子型输出的布局。") from error

        pieces = [piece for batch in images for piece in batch.split(1)]
        if count != len(pieces):
            raise ValueError(f"粒子布局记录了 {count} 张，但收到 {len(pieces)} 张图像。请检查两条连接。")

        ordered, previews = [], []
        offset = 0
        scale = spacing[0]
        for frame in frames:
            particles = frame["particles"]
            full_canvas = frame.get("full_canvas", False)
            left = top = 0
            right, bottom = frame["width"], frame["height"]
            adjusted, frame_pieces, layers = [], [], []
            if particles:
                centers = [(part["x"] + part["width"] / 2, part["y"] + part["height"] / 2) for part in particles]
                xs, ys = zip(*centers)
                anchor_x = (min(xs) + max(xs)) / 2
                anchor_y = (min(ys) + max(ys)) / 2
                order = sorted(range(len(particles)), key=lambda index: (ys[index], xs[index]))
                for index in order:
                    part = particles[index]
                    piece = pieces[offset + index]
                    if full_canvas:
                        piece = _place_piece(piece, part["width"], part["height"], -part["x"], -part["y"])
                    height, width = piece.shape[1:3]
                    x = round(anchor_x + (xs[index] - anchor_x) * scale - width / 2)
                    y = round(anchor_y + (ys[index] - anchor_y) * scale - height / 2)
                    adjusted.append({"id": part["id"], "x": x, "y": y, "width": width, "height": height})
                    frame_pieces.append(piece)
                    layer = _particle_preview(piece, x, y)
                    if layer is not None:
                        layers.append(layer)
                        image, image_x, image_y = layer
                        left, top = min(left, image_x), min(top, image_y)
                        right, bottom = max(right, image_x + image.width), max(bottom, image_y + image.height)

            width, height = right - left, bottom - top
            previews.append(_preview_layout(layers, width, height, left, top))
            for part in adjusted:
                part["x"] -= left
                part["y"] -= top
            if full_canvas:
                ordered.extend(_place_piece(_with_alpha(piece, None), width, height, part["x"], part["y"])
                               for part, piece in zip(adjusted, frame_pieces))
            else:
                ordered.extend(frame_pieces)
            frame.update(width=width, height=height, particles=adjusted, full_canvas=full_canvas,
                         origin_x=frame.get("origin_x", 0) + left, origin_y=frame.get("origin_y", 0) + top)
            offset += len(particles)
        preview = ui.PreviewImage(previews) if previews else None
        return io.NodeOutput(ordered, json.dumps({"frames": frames}), ui=preview)


NODE_CLASS_MAPPINGS = {"TransparentCanvasSplit": TransparentCanvasSplit,
                       "TransparentCanvasParticleReorder": ParticleReorder}
NODE_DISPLAY_NAME_MAPPINGS = {"TransparentCanvasSplit": "透明图拆分",
                              "TransparentCanvasParticleReorder": "粒子重组"}

