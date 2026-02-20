"""tt-label: NiceGUI-based video annotation tool."""
from __future__ import annotations

import asyncio
import copy
import math
from pathlib import Path
from typing import Any

from nicegui import ui
from nicegui.events import MouseEventArguments

from .canvas import build_svg
from .config import LabelConfig
from .io import (
    base64_jpeg,
    coco_dicts_to_frame_anns,
    frame_anns_to_coco_dicts,
    load_coco,
    load_settings,
    save_coco,
    save_settings,
)
from .models import (
    AppState,
    CategoryDef,
    COCOMaskAnnotation,
    COCOPointAnnotation,
    COCORectAnnotation,
    CropROI,
    FrameAnnotations,
    PolygonInProgress,
    RectInProgress,
    SubsamplingConfig,
    VideoSettings,
)
from .video import VideoManager

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SNAP_DIST = 12.0  # pixels — close polygon when clicking near first vertex


def _dist(x0: float, y0: float, x1: float, y1: float) -> float:
    return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)


def _bbox_from_pts(verts: list[tuple[float, float]]) -> list[float]:
    xs = [p[0] for p in verts]
    ys = [p[1] for p in verts]
    x, y = min(xs), min(ys)
    w, h = max(xs) - x, max(ys) - y
    return [x, y, w, h]


def _poly_area(verts: list[tuple[float, float]]) -> float:
    n = len(verts)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += verts[i][0] * verts[j][1]
        area -= verts[j][0] * verts[i][1]
    return abs(area) / 2.0


# ---------------------------------------------------------------------------
# Sidebar helpers
# ---------------------------------------------------------------------------

_VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}


def _scan_videos(root: Path) -> list[Path]:
    """Find all video files in the root directory (non-recursive)."""
    return sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in _VIDEO_EXTS
    )


def _derive_output_dir(video_path: Path, video_root: Path, label_root: Path) -> Path:
    """Derive annotation output dir by mirroring video_root structure under label_root."""
    rel = video_path.relative_to(video_root)
    return label_root / rel.parent / rel.stem


async def _pick_directory_native(title: str = "Select directory") -> str | None:
    """Open a native OS directory picker via subprocess (avoids tkinter threading issues)."""
    import json
    import sys

    script = (
        "import tkinter as tk; from tkinter import filedialog; import json, sys; "
        f"root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        f"d = filedialog.askdirectory(title={title!r}); "
        "root.destroy(); print(json.dumps(d if d else None))"
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    stdout, _ = await proc.communicate()
    if not stdout.strip():
        return None
    result = json.loads(stdout.decode().strip())
    return result  # None or str path


# ---------------------------------------------------------------------------
# Per-page application logic
# ---------------------------------------------------------------------------

def _make_app(config: LabelConfig) -> None:  # called once per NiceGUI connection
    state = AppState()
    video_mgr: VideoManager | None = None
    img_w: int = 640
    img_h: int = 480

    # NiceGUI element references (set during layout)
    ii: ui.interactive_image | None = None
    frame_slider: ui.slider | None = None
    raw_frame_slider: ui.slider | None = None
    frame_num_input: ui.number | None = None
    frame_label_el: ui.label | None = None
    raw_frame_label_el: ui.label | None = None

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _active_video() -> VideoSettings | None:
        if state.active_video_index is None:
            return None
        return state.open_videos[state.active_video_index]

    def _get_label_stack() -> list[int]:
        """Get the label stack for the active video (sorted list of frame indices)."""
        v = _active_video()
        if v is None:
            return []
        return sorted(state.label_stack.get(v.video_path, []))

    def _current_frame_idx() -> int | None:
        """Get current frame index based on browse mode."""
        if state.browse_mode:
            # Browse all subsampled frames
            if not state.subsampled_indices:
                return None
            pos = max(0, min(state.current_frame_pos, len(state.subsampled_indices) - 1))
            return state.subsampled_indices[pos]
        else:
            # Navigate only labeled frames
            stack = _get_label_stack()
            if not stack:
                return None
            pos = max(0, min(state.current_frame_pos, len(stack) - 1))
            return stack[pos]

    def _get_or_create_frame_anns() -> FrameAnnotations | None:
        v = _active_video()
        fi = _current_frame_idx()
        if v is None or fi is None:
            return None
        return state.annotations.setdefault(v.video_path, {}).setdefault(
            fi, FrameAnnotations(frame_index=fi)
        )

    def _push_undo() -> None:
        v = _active_video()
        if v is None:
            return
        snapshot = copy.deepcopy(state.annotations.get(v.video_path, {}))
        state.undo_stack.append(snapshot)
        if len(state.undo_stack) > 50:
            state.undo_stack.pop(0)

    def _refresh_canvas() -> None:
        if ii is None:
            return
        ii.set_content(build_svg(state, img_w, img_h))

    # -----------------------------------------------------------------------
    # Frame loading
    # -----------------------------------------------------------------------

    async def _goto_frame(pos: int) -> None:
        nonlocal img_w, img_h
        v = _active_video()
        if v is None or video_mgr is None or ii is None:
            return
        state.current_frame_pos = pos
        fi = _current_frame_idx()
        if fi is None:
            return

        # Clear annotation selection when changing frames
        state.selected_annotation_id = None
        
        crop = v.crop_roi
        loop = asyncio.get_event_loop()
        jpeg = await loop.run_in_executor(
            None, lambda: video_mgr.get_frame_jpeg(fi, crop)
        )
        img_w, img_h = video_mgr.get_frame_shape(crop)
        ii.set_source(base64_jpeg(jpeg))
        ann_list.refresh()
        _refresh_canvas()
        
        # Update slider and labels based on browse mode
        if state.browse_mode:
            # Browsing all frames
            n = len(state.subsampled_indices)
            if frame_slider is not None:
                frame_slider.max = max(0, n - 1)
                frame_slider.value = pos
            if frame_num_input is not None:
                frame_num_input.max = max(1, n)
                frame_num_input.value = pos + 1
            if frame_label_el is not None:
                frame_label_el.set_text(f"/ {n} (All Frames)")
        else:
            # Navigating labeled frames only
            stack = _get_label_stack()
            n = len(stack)
            if frame_slider is not None:
                frame_slider.max = max(0, n - 1)
                frame_slider.value = pos
            if frame_num_input is not None:
                frame_num_input.max = max(1, n)
                frame_num_input.value = pos + 1
            if frame_label_el is not None:
                frame_label_el.set_text(f"/ {n} (Labeled)")
        
        # Update raw video slider (slaved to labeled frames)
        if raw_frame_slider is not None and video_mgr is not None:
            total_frames = video_mgr.total_frames
            raw_frame_slider.max = max(0, total_frames - 1)
            raw_frame_slider.value = fi
        if raw_frame_label_el is not None and video_mgr is not None:
            raw_frame_label_el.set_text(f"Frame {fi} / {video_mgr.total_frames}")

    # -----------------------------------------------------------------------
    # Annotation finalizers
    # -----------------------------------------------------------------------

    def _finalize_polygon() -> None:
        wip = state.polygon_wip
        if wip is None or len(wip.vertices) < 3:
            state.polygon_wip = None
            _refresh_canvas()
            return
        _push_undo()
        fa = _get_or_create_frame_anns()
        if fa is None:
            return
        flat: list[float] = [c for pt in wip.vertices for c in pt]
        bbox = _bbox_from_pts(wip.vertices)
        area = _poly_area(wip.vertices)
        ann = COCOMaskAnnotation(
            id=state.next_ann_id,
            image_id=_current_frame_idx() or 0,
            category_id=wip.category_id,
            segmentation=[flat],
            bbox=bbox,
            area=area,
        )
        state.next_ann_id += 1
        fa.masks.append(ann)
        state.polygon_wip = None
        ann_list.refresh()
        _refresh_canvas()

    def _finalize_rect() -> None:
        wip = state.rect_wip
        if wip is None:
            return
        _push_undo()
        fa = _get_or_create_frame_anns()
        if fa is None:
            return
        x = min(wip.x0, wip.x1)
        y = min(wip.y0, wip.y1)
        w = abs(wip.x1 - wip.x0)
        h = abs(wip.y1 - wip.y0)
        if w < 2 or h < 2:
            state.rect_wip = None
            _refresh_canvas()
            return
        ann = COCORectAnnotation(
            id=state.next_ann_id,
            image_id=_current_frame_idx() or 0,
            category_id=wip.category_id,
            bbox=[x, y, w, h],
            area=w * h,
        )
        state.next_ann_id += 1
        fa.rects.append(ann)
        state.rect_wip = None
        ann_list.refresh()
        _refresh_canvas()

    def _finalize_point(px: float, py: float) -> None:
        _push_undo()
        fa = _get_or_create_frame_anns()
        if fa is None:
            return
        ann = COCOPointAnnotation(
            id=state.next_ann_id,
            image_id=_current_frame_idx() or 0,
            category_id=state.active_category_id,
            keypoints=[px, py, 2],
        )
        state.next_ann_id += 1
        fa.points.append(ann)
        ann_list.refresh()
        _refresh_canvas()

    # -----------------------------------------------------------------------
    # Mouse event handler
    # -----------------------------------------------------------------------

    def _on_mouse(e: MouseEventArguments) -> None:
        mx, my = e.image_x, e.image_y
        state.mouse_pos = (mx, my)

        if e.type == "mousemove":
            if state.rect_wip is not None:
                state.rect_wip.x1 = mx
                state.rect_wip.y1 = my
            _refresh_canvas()
            return

        if e.type == "mousedown":
            if state.tool == "point":
                _finalize_point(mx, my)
                return

            if state.tool == "rect":
                if state.rect_wip is None:
                    state.rect_wip = RectInProgress(
                        x0=mx, y0=my, x1=mx, y1=my,
                        category_id=state.active_category_id,
                    )
                _refresh_canvas()
                return

            if state.tool == "polygon":
                wip = state.polygon_wip
                if wip is None:
                    state.polygon_wip = PolygonInProgress(
                        vertices=[(mx, my)],
                        category_id=state.active_category_id,
                    )
                else:
                    # Check snap to first vertex
                    if len(wip.vertices) >= 3:
                        fx, fy = wip.vertices[0]
                        if _dist(mx, my, fx, fy) < _SNAP_DIST:
                            _finalize_polygon()
                            return
                    wip.vertices.append((mx, my))
                _refresh_canvas()
                return

        if e.type == "mouseup":
            if state.tool == "rect" and state.rect_wip is not None:
                state.rect_wip.x1 = mx
                state.rect_wip.y1 = my
                _finalize_rect()
            return

        if e.type == "dblclick":
            if state.tool == "polygon":
                _finalize_polygon()
            return

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------

    def _save() -> None:
        v = _active_video()
        if v is None:
            ui.notify("No video open", color="negative")
            return
        frame_anns = state.annotations.get(v.video_path, {})
        dataset = frame_anns_to_coco_dicts(
            frame_anns,
            v.video_path,
            v.categories,
            img_w,
            img_h,
        )
        out_dir = Path(v.output_dir)
        save_coco(dataset, out_dir / "annotations.json")
        save_settings(v, out_dir / "settings.json")
        ui.notify("Saved", color="positive")

    # -----------------------------------------------------------------------
    # Layout
    # -----------------------------------------------------------------------

    with ui.row().classes("w-full h-screen gap-0 items-stretch"):
        # ---- Left sidebar ----
        with ui.column().classes("w-60 bg-gray-100 p-2 gap-1 shrink-0"):
            with ui.row().classes("items-center gap-1 w-full"):
                ui.label("Videos").classes("font-bold text-xs uppercase tracking-wide")
                ui.space()

                def _show_shortcuts() -> None:
                    with ui.dialog() as dialog, ui.card().classes("p-4"):
                        ui.label("Keyboard Shortcuts").classes("font-bold text-lg mb-2")
                        ui.separator()
                        shortcuts = [
                            ("←/→", "Previous/Next frame"),
                            ("S", "Save annotations"),
                            ("A", "Add current frame to label stack"),
                            ("U", "Undo last annotation"),
                            ("Del", "Clear current frame annotations"),
                            ("1", "Select Polygon tool"),
                            ("2", "Select Rectangle tool"),
                            ("3", "Select Point tool"),
                            ("Enter", "Close polygon (polygon mode)"),
                            ("Esc", "Cancel current annotation"),
                            ("", ""),
                            ("Mode Toggle", "Switch between Browse All / Labeled Only"),
                        ]
                        for key, desc in shortcuts:
                            with ui.row().classes("items-center gap-2 my-1"):
                                ui.label(key).classes("font-mono bg-gray-200 px-2 py-1 rounded text-sm")
                                ui.label(desc).classes("text-sm")
                        ui.separator().classes("mt-2")
                        ui.button("Close", on_click=dialog.close).props("flat")
                    dialog.open()

                ui.button("?", on_click=_show_shortcuts).props("dense flat").tooltip("Keyboard shortcuts")

                async def _set_roots() -> None:
                    vroot = await _pick_directory_native("Select video root directory")
                    if not vroot:
                        return
                    config.video_root = Path(vroot)
                    lroot = await _pick_directory_native("Select label output root directory")
                    config.label_root = Path(lroot) if lroot else config.video_root / "labels"
                    config.save_to_toml(Path("tt-label.toml"))
                    video_tree.refresh()

                ui.button("⚙", on_click=_set_roots).props("dense flat").tooltip("Set video & label roots")

            @ui.refreshable
            def video_tree() -> None:
                if config.video_root is None:
                    ui.label("No video root set.").classes("text-xs text-gray-500 italic")
                    ui.button("Set video root…", on_click=_set_roots).props("dense flat")
                    return

                videos = _scan_videos(config.video_root)
                if not videos:
                    ui.label("No videos found.").classes("text-xs text-gray-500 italic")
                    return

                lroot = config.label_root if config.label_root is not None else config.video_root / "labels"

                # Scrollable container for video list
                with ui.scroll_area().classes("w-full").style("max-height: calc(100vh - 80px)"):
                    for vpath in videos:
                        active = (
                            state.active_video_index is not None
                            and state.open_videos[state.active_video_index].video_path == str(vpath)
                        )
                        rel_name = str(vpath.relative_to(config.video_root))

                        async def _open_video(p: Path = vpath) -> None:
                            nonlocal video_mgr, img_w, img_h
                            odir = _derive_output_dir(p, config.video_root, lroot)
                            odir.mkdir(parents=True, exist_ok=True)

                            # Load or create VideoSettings
                            settings_path = odir / "settings.json"
                            try:
                                vs = load_settings(settings_path) if settings_path.exists() else VideoSettings(
                                    video_path=str(p),
                                    output_dir=str(odir),
                                    subsampling=SubsamplingConfig(every_n=config.every_n_frames),
                                    categories=[
                                        CategoryDef(id=i + 1, name=name)
                                        for i, name in enumerate(config.default_categories)
                                    ],
                                )
                            except Exception:
                                vs = VideoSettings(
                                    video_path=str(p),
                                    output_dir=str(odir),
                                    subsampling=SubsamplingConfig(every_n=config.every_n_frames),
                                    categories=[CategoryDef(id=1, name="tongue")],
                                )

                            # Load existing annotations if available
                            ann_path = odir / "annotations.json"
                            if ann_path.exists():
                                try:
                                    existing = load_coco(ann_path)
                                    state.annotations[str(p)] = coco_dicts_to_frame_anns(existing)
                                except Exception:
                                    pass

                            # Open VideoManager
                            try:
                                mgr = VideoManager(str(p))
                            except ValueError as exc:
                                ui.notify(str(exc), color="negative")
                                return

                            # Register or switch to this video in state
                            existing_idx = next(
                                (i for i, v in enumerate(state.open_videos) if v.video_path == str(p)),
                                None,
                            )
                            if existing_idx is not None:
                                state.active_video_index = existing_idx
                            else:
                                state.open_videos.append(vs)
                                state.active_video_index = len(state.open_videos) - 1

                            video_mgr = mgr
                            indices = mgr.get_subsampled_indices(vs.subsampling)
                            state.subsampled_indices = indices
                            
                            # Start in browse mode by default
                            state.browse_mode = True
                            state.current_frame_pos = 0
                            img_w, img_h = mgr.get_frame_shape(vs.crop_roi)

                            video_tree.refresh()
                            ann_list.refresh()
                            label_stack_list.refresh()
                            
                            # Always navigate to first frame
                            await _goto_frame(0)

                        ui.button(
                            ("▶ " if active else "  ") + rel_name,
                            on_click=_open_video,
                        ).props("flat dense align=left").classes(
                            "w-full text-left text-xs" + (" font-semibold" if active else "")
                        )

            video_tree()

        # ---- Center canvas + timeline ----
        with ui.column().classes("flex-1 gap-0 items-stretch min-h-0 overflow-hidden"):
            # Toolbar
            with ui.row().classes("bg-gray-200 p-1 gap-1 items-center"):
                def _set_tool(t: str) -> None:
                    state.tool = t  # type: ignore[assignment]
                    state.polygon_wip = None
                    state.rect_wip = None
                    _refresh_canvas()

                ui.button("Polygon", on_click=lambda: _set_tool("polygon")).props("dense")
                ui.button("Rect", on_click=lambda: _set_tool("rect")).props("dense")
                ui.button("Point", on_click=lambda: _set_tool("point")).props("dense")
                ui.separator().props("vertical")
                ui.button("Close poly", on_click=_finalize_polygon).props("dense")
                ui.separator().props("vertical")

                def _undo() -> None:
                    v = _active_video()
                    if v is None or not state.undo_stack:
                        return
                    state.annotations[v.video_path] = state.undo_stack.pop()
                    state.polygon_wip = None
                    state.rect_wip = None
                    ann_list.refresh()
                    _refresh_canvas()

                ui.button("Undo", on_click=_undo).props("dense")

                def _clear_frame() -> None:
                    v = _active_video()
                    fi = _current_frame_idx()
                    if v is None or fi is None:
                        return
                    _push_undo()
                    state.annotations.setdefault(v.video_path, {})[fi] = FrameAnnotations(frame_index=fi)
                    state.polygon_wip = None
                    state.rect_wip = None
                    ann_list.refresh()
                    _refresh_canvas()

                ui.button("Clear frame", on_click=_clear_frame).props("dense")
                ui.separator().props("vertical")
                ui.button("Save (S)", on_click=_save).props("dense color=primary")

            # Canvas
            ii = ui.interactive_image(
                source="",
                content="",
                events=["mousedown", "mousemove", "mouseup", "dblclick"],
                cross=True,
                on_mouse=_on_mouse,
            ).classes("flex-1 w-full h-full object-contain min-h-0")

            # Timeline - Dual sliders
            with ui.column().classes("bg-gray-100 p-2 gap-2"):
                # Mode toggle and navigation
                with ui.row().classes("w-full gap-1 items-center"):
                    def _toggle_browse_mode() -> None:
                        state.browse_mode = not state.browse_mode
                        state.current_frame_pos = 0
                        mode_toggle.refresh()
                        if state.browse_mode or _get_label_stack():
                            asyncio.create_task(_goto_frame(0))
                        else:
                            # No labeled frames, update UI
                            if frame_slider is not None:
                                frame_slider.max = 0
                                frame_slider.value = 0
                            if frame_num_input is not None:
                                frame_num_input.value = 1
                            if frame_label_el is not None:
                                frame_label_el.set_text("/ 0 (Labeled)")
                    
                    @ui.refreshable
                    def mode_toggle() -> None:
                        mode_text = "Browse All" if state.browse_mode else "Labeled Only"
                        mode_color = "green" if state.browse_mode else "blue"
                        ui.button(
                            mode_text,
                            on_click=_toggle_browse_mode
                        ).props(f"dense color={mode_color}").tooltip(
                            "Click to switch between browsing all frames and navigating labeled frames"
                        )
                    
                    mode_toggle()
                    ui.space()
                    ui.label("Frame Navigation").classes("text-xs font-semibold")
                
                with ui.row().classes("w-full gap-1 items-center"):
                    async def _prev() -> None:
                        max_pos = len(state.subsampled_indices) - 1 if state.browse_mode else len(_get_label_stack()) - 1
                        if state.current_frame_pos > 0:
                            await _goto_frame(state.current_frame_pos - 1)

                    async def _next() -> None:
                        max_pos = len(state.subsampled_indices) - 1 if state.browse_mode else len(_get_label_stack()) - 1
                        if state.current_frame_pos < max_pos:
                            await _goto_frame(state.current_frame_pos + 1)

                    ui.button("◀", on_click=_prev).props("dense flat")

                    frame_slider = ui.slider(min=0, max=0, value=0).classes("flex-1")

                    def _on_slider_change(e: Any) -> None:
                        pos = int(e.value)
                        if pos != state.current_frame_pos:
                            asyncio.create_task(_goto_frame(pos))

                    frame_slider.on("update:model-value", _on_slider_change)

                    ui.button("▶", on_click=_next).props("dense flat")

                    frame_num_input = ui.number(value=1, min=1, max=1, step=1).props("dense").classes("w-20")

                    async def _on_frame_num(e: Any) -> None:
                        max_pos = len(state.subsampled_indices) if state.browse_mode else len(_get_label_stack())
                        if max_pos == 0:
                            return
                        pos = int(e.value) - 1
                        pos = max(0, min(pos, max_pos - 1))
                        if pos != state.current_frame_pos:
                            await _goto_frame(pos)

                    frame_num_input.on("change", _on_frame_num)

                    frame_label_el = ui.label("/ 0").classes("text-xs")

                ui.separator()

                # Raw video slider (display only, slaved to labeled frames)
                ui.label("Full Video Position (Read-only)").classes("text-xs font-semibold text-gray-600")
                with ui.row().classes("w-full gap-1 items-center"):
                    raw_frame_slider = ui.slider(min=0, max=0, value=0).classes("flex-1").props("readonly")
                    raw_frame_label_el = ui.label("Frame 0 / 0").classes("text-xs text-gray-600")

            # Enhanced keyboard navigation
            async def _on_key(e: Any) -> None:
                # Navigation
                if e.key == "ArrowRight" and not e.modifiers.ctrl:
                    await _next()
                elif e.key == "ArrowLeft" and not e.modifiers.ctrl:
                    await _prev()
                
                # Actions
                elif e.key.lower() == "s" and not e.modifiers.shift and not e.modifiers.ctrl:
                    _save()
                elif e.key.lower() == "a" and not e.modifiers.shift and not e.modifiers.ctrl:
                    # Add current frame to label stack
                    v = _active_video()
                    fi = _current_frame_idx()
                    if v is not None and fi is not None:
                        stack = state.label_stack.setdefault(v.video_path, [])
                        if fi not in stack:
                            stack.append(fi)
                            stack.sort()
                            label_stack_list.refresh()
                            ui.notify(f"Frame {fi} added to label stack", color="positive")
                        else:
                            ui.notify(f"Frame {fi} already in label stack", color="warning")
                            ui.notify(f"Frame {fi} added to label stack", color="positive")
                elif e.key.lower() == "u" and not e.modifiers.shift and not e.modifiers.ctrl:
                    _undo()
                elif e.key == "Delete":
                    _clear_frame()
                
                # Tool selection
                elif e.key == "1":
                    _set_tool("polygon")
                elif e.key == "2":
                    _set_tool("rect")
                elif e.key == "3":
                    _set_tool("point")
                
                # Annotation control
                elif e.key == "Enter" and state.tool == "polygon":
                    _finalize_polygon()
                elif e.key == "Escape":
                    state.polygon_wip = None
                    state.rect_wip = None
                    _refresh_canvas()

            ui.keyboard(on_key=_on_key)

        # ---- Right sidebar ----
        with ui.column().classes("w-64 bg-gray-100 p-2 gap-1 overflow-y-auto shrink-0 text-xs"):
            ui.label("Category").classes("font-bold text-xs uppercase tracking-wide")

            def _get_categories() -> list[CategoryDef]:
                v = _active_video()
                if v is None:
                    return [CategoryDef(id=1, name="tongue")]
                return v.categories or [CategoryDef(id=1, name="tongue")]

            cat_select = ui.select(
                options={c.id: c.name for c in _get_categories()},
                value=state.active_category_id,
            ).classes("w-full")

            def _on_cat(e: Any) -> None:
                state.active_category_id = int(e.value)

            cat_select.on("update:model-value", _on_cat)

            ui.separator()

            # Tabs for Annotations and Label Stack
            with ui.tabs().classes("w-full") as tabs:
                ann_tab = ui.tab("Annotations")
                stack_tab = ui.tab("Label Stack")

            with ui.tab_panels(tabs, value=ann_tab).classes("w-full"):
                # Annotations Panel
                with ui.tab_panel(ann_tab):
                    @ui.refreshable
                    def ann_list() -> None:
                        v = _active_video()
                        fi = _current_frame_idx()
                        if v is None or fi is None:
                            return
                        fa = state.annotations.get(v.video_path, {}).get(fi)
                        if fa is None:
                            return

                        def _ann_row(
                            label: str,
                            ann_id: int,
                            color_cls: str,
                            on_sel: Any,
                            on_del: Any,
                        ) -> None:
                            selected = ann_id == state.selected_annotation_id
                            with ui.row().classes("items-center gap-0 w-full"):
                                ui.button(label, on_click=on_sel).props("flat dense").classes(
                                    "text-xs " + (color_cls if selected else "text-gray-600")
                                )
                                ui.space()
                                ui.button("✕", on_click=on_del).props("flat dense").classes("text-xs text-red-400")

                        for i, ann in enumerate(fa.masks, 1):
                            def _sel(aid: int = ann.id) -> None:
                                state.selected_annotation_id = None if state.selected_annotation_id == aid else aid
                                ann_list.refresh()
                                _refresh_canvas()

                            def _del(aid: int = ann.id) -> None:
                                _push_undo()
                                if fa:
                                    fa.masks = [m for m in fa.masks if m.id != aid]
                                if state.selected_annotation_id == aid:
                                    state.selected_annotation_id = None
                                ann_list.refresh()
                                _refresh_canvas()

                            _ann_row(f"M{i}", ann.id, "text-blue-700", _sel, _del)

                        for i, ann in enumerate(fa.rects, 1):
                            def _sel(aid: int = ann.id) -> None:
                                state.selected_annotation_id = None if state.selected_annotation_id == aid else aid
                                ann_list.refresh()
                                _refresh_canvas()

                            def _del(aid: int = ann.id) -> None:
                                _push_undo()
                                if fa:
                                    fa.rects = [r for r in fa.rects if r.id != aid]
                                if state.selected_annotation_id == aid:
                                    state.selected_annotation_id = None
                                ann_list.refresh()
                                _refresh_canvas()

                            _ann_row(f"R{i}", ann.id, "text-green-700", _sel, _del)

                        for i, ann in enumerate(fa.points, 1):
                            def _sel(aid: int = ann.id) -> None:
                                state.selected_annotation_id = None if state.selected_annotation_id == aid else aid
                                ann_list.refresh()
                                _refresh_canvas()

                            def _del(aid: int = ann.id) -> None:
                                _push_undo()
                                if fa:
                                    fa.points = [p for p in fa.points if p.id != aid]
                                if state.selected_annotation_id == aid:
                                    state.selected_annotation_id = None
                                ann_list.refresh()
                                _refresh_canvas()

                            _ann_row(f"P{i}", ann.id, "text-orange-700", _sel, _del)

                    ann_list()

                # Label Stack Panel
                with ui.tab_panel(stack_tab):
                    async def _add_current_frame_to_stack() -> None:
                        v = _active_video()
                        fi = _current_frame_idx()
                        if v is None or fi is None:
                            ui.notify("No frame to add", color="warning")
                            return
                        
                        stack = state.label_stack.setdefault(v.video_path, [])
                        if fi not in stack:
                            stack.append(fi)
                            stack.sort()
                            label_stack_list.refresh()
                            ui.notify(f"Frame {fi} added to label stack", color="positive")
                        else:
                            ui.notify(f"Frame {fi} already in label stack", color="warning")

                    ui.button("Add frame to label stack", on_click=_add_current_frame_to_stack).props("dense").classes("w-full")

                    async def _show_add_batch_dialog() -> None:
                        v = _active_video()
                        if v is None or not state.subsampled_indices:
                            ui.notify("No video loaded", color="negative")
                            return

                        with ui.dialog() as dialog, ui.card():
                            ui.label("Add Batch of Frames").classes("font-bold")
                            
                            mode_select = ui.select(
                                options={"random": "Random", "slice": "Evenly Spaced"},
                                value="random",
                                label="Mode"
                            ).classes("w-full")
                            
                            n_input = ui.number(
                                label="Number of frames",
                                value=10,
                                min=1,
                                max=len(state.subsampled_indices)
                            ).classes("w-full")

                            async def _add_batch() -> None:
                                import random
                                v = _active_video()
                                if v is None:
                                    return
                                
                                n = int(n_input.value)
                                mode = mode_select.value
                                available_indices = state.subsampled_indices
                                
                                if mode == "random":
                                    # Random selection
                                    selected = random.sample(available_indices, min(n, len(available_indices)))
                                else:
                                    # Evenly spaced (slice)
                                    step = max(1, len(available_indices) // n)
                                    selected = available_indices[::step][:n]
                                
                                stack = state.label_stack.setdefault(v.video_path, [])
                                added = 0
                                for fi in selected:
                                    if fi not in stack:
                                        stack.append(fi)
                                        added += 1
                                stack.sort()
                                label_stack_list.refresh()
                                ui.notify(f"Added {added} frames to label stack", color="positive")
                                dialog.close()

                            with ui.row().classes("w-full justify-end gap-1"):
                                ui.button("Cancel", on_click=dialog.close).props("flat")
                                ui.button("Add", on_click=_add_batch).props("color=primary")

                        dialog.open()

                    ui.button("Add batch of frames", on_click=_show_add_batch_dialog).props("dense").classes("w-full")

                    ui.separator()
                    ui.label("Frames to Label").classes("font-bold text-xs mt-1")

                    @ui.refreshable
                    def label_stack_list() -> None:
                        v = _active_video()
                        if v is None:
                            return
                        stack = state.label_stack.get(v.video_path, [])
                        if not stack:
                            ui.label("No frames in stack").classes("text-xs text-gray-500 italic")
                            return

                        for fi in stack:
                            with ui.row().classes("items-center gap-0 w-full"):
                                async def _goto_frame_from_stack(frame_idx: int = fi) -> None:
                                    if frame_idx in state.subsampled_indices:
                                        pos = state.subsampled_indices.index(frame_idx)
                                        await _goto_frame(pos)

                                ui.button(f"Frame {fi}", on_click=_goto_frame_from_stack).props("flat dense").classes("text-xs")
                                ui.space()

                                def _remove_from_stack(frame_idx: int = fi) -> None:
                                    v = _active_video()
                                    if v is None:
                                        return
                                    stack = state.label_stack.get(v.video_path, [])
                                    if frame_idx in stack:
                                        stack.remove(frame_idx)
                                        label_stack_list.refresh()

                                ui.button("✕", on_click=_remove_from_stack).props("flat dense").classes("text-xs text-red-400")

                    label_stack_list()

            ui.separator()
            
            def _export_dataset() -> None:
                v = _active_video()
                if v is None:
                    ui.notify("No video open", color="negative")
                    return
                
                # Get label stack for this video
                stack = state.label_stack.get(v.video_path, [])
                if not stack:
                    ui.notify("No frames in label stack to export", color="warning")
                    return
                
                # Filter annotations to only include frames in the label stack
                all_frame_anns = state.annotations.get(v.video_path, {})
                filtered_frame_anns = {fi: all_frame_anns[fi] for fi in stack if fi in all_frame_anns}
                
                if not filtered_frame_anns:
                    ui.notify("No annotations for frames in label stack", color="warning")
                    return
                
                dataset = frame_anns_to_coco_dicts(
                    filtered_frame_anns,
                    v.video_path,
                    v.categories,
                    img_w,
                    img_h,
                )
                out_dir = Path(v.output_dir)
                save_coco(dataset, out_dir / "annotations.json")
                save_settings(v, out_dir / "settings.json")
                ui.notify(f"Exported {len(filtered_frame_anns)} frames", color="positive")
            
            ui.button("Export dataset", on_click=_export_dataset).props("color=primary").classes("w-full")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    config = LabelConfig()

    @ui.page("/")
    def index() -> None:
        _make_app(config)

    ui.run(
        title="tt-label",
        port=config.port,
        host=config.host,
        reload=False,
    )
