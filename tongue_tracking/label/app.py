"""tt-label: NiceGUI-based video annotation tool."""
from __future__ import annotations

import asyncio
import copy
import logging
import math
import traceback
from pathlib import Path
from typing import Any

import numpy as np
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
    frame_num_input: ui.number | None = None
    frame_label_el: ui.label | None = None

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

        # SAM2 mode handling
        if state.sam2_mode:
            if e.type == "mousemove":
                if state.rect_wip is not None:
                    state.rect_wip.x1 = mx
                    state.rect_wip.y1 = my
                _refresh_canvas()
                return
            
            if e.type == "mousedown":
                # Check if clicking on existing point to delete it
                click_radius = 8.0
                
                point_deleted = False
                
                # Check positive points
                for i, (px, py) in enumerate(state.sam2_pos_points):
                    if _dist(mx, my, px, py) < click_radius:
                        state.sam2_pos_points.pop(i)
                        point_deleted = True
                        break
                
                if not point_deleted:
                    # Check negative points
                    for i, (nx, ny) in enumerate(state.sam2_neg_points):
                        if _dist(mx, my, nx, ny) < click_radius:
                            state.sam2_neg_points.pop(i)
                            point_deleted = True
                            break
                
                if point_deleted:
                    _refresh_canvas()
                    # Re-run prediction after deleting point
                    if state.sam2_predictor is not None and (state.sam2_box or state.sam2_pos_points):
                        async def _delayed_predict():
                            await _run_sam2_prediction()
                        ui.timer(0.05, _delayed_predict, once=True)
                    return
                
                # Add new point or start box
                # Control+click for negative points, regular click for positive
                point_added = False
                
                # Check Ctrl key state - try both event modifiers and keyboard tracking
                ctrl_pressed = False
                if hasattr(e, 'modifiers') and hasattr(e.modifiers, 'ctrl'):
                    ctrl_pressed = e.modifiers.ctrl
                    print(f"DEBUG: Event modifiers.ctrl = {e.modifiers.ctrl}")
                else:
                    ctrl_pressed = state.ctrl_pressed
                    print(f"DEBUG: Using keyboard state.ctrl_pressed = {state.ctrl_pressed}")
                
                # Debug: Print all available modifier info
                if hasattr(e, 'modifiers'):
                    print(f"DEBUG: Modifiers object: ctrl={getattr(e.modifiers, 'ctrl', None)}, shift={getattr(e.modifiers, 'shift', None)}")
                
                if ctrl_pressed:
                    # Control+click: Negative point (RED)
                    state.sam2_neg_points.append((mx, my))
                    point_added = True
                    print(f"✓ Added NEGATIVE point (red) at ({mx:.1f}, {my:.1f})")
                    ui.notify("Added negative point (red)", color="warning", timeout=1000)
                elif state.rect_wip is None and state.sam2_box is None:
                    # No box exists yet: start box drag
                    state.rect_wip = RectInProgress(
                        x0=mx, y0=my, x1=mx, y1=my,
                        category_id=1,
                    )
                else:
                    # Box exists or being drawn: Regular click adds positive point (GREEN)
                    state.sam2_pos_points.append((mx, my))
                    point_added = True
                    print(f"✓ Added POSITIVE point (green) at ({mx:.1f}, {my:.1f})")
                    ui.notify("Added positive point (green)", color="positive", timeout=1000)
                
                _refresh_canvas()
                
                # Auto-run prediction when point is added
                if point_added and state.sam2_predictor is not None:
                    if state.sam2_box or state.sam2_pos_points:
                        # Schedule prediction using a short delay
                        async def _delayed_predict():
                            await _run_sam2_prediction()
                        ui.timer(0.05, _delayed_predict, once=True)
                
                return
            
            if e.type == "mouseup":
                if state.rect_wip is not None:
                    state.rect_wip.x1 = mx
                    state.rect_wip.y1 = my
                    # Finalize box
                    x0, y0, x1, y1 = state.rect_wip.x0, state.rect_wip.y0, state.rect_wip.x1, state.rect_wip.y1
                    if abs(x1 - x0) > 5 and abs(y1 - y0) > 5:  # Minimum size
                        state.sam2_box = [x0, y0, x1, y1]
                        
                        # Auto-run prediction after box is drawn
                        if state.sam2_predictor is not None:
                            async def _delayed_predict():
                                await _run_sam2_prediction()
                            ui.timer(0.05, _delayed_predict, once=True)
                    state.rect_wip = None
                    _refresh_canvas()
                return
            
            return  # Don't process regular tool events in SAM2 mode
        
        # SAM3 mode handling (text-based with optional box and points)
        if state.sam3_mode:
            if e.type == "mousemove":
                if state.rect_wip is not None:
                    state.rect_wip.x1 = mx
                    state.rect_wip.y1 = my
                _refresh_canvas()
                return
            
            if e.type == "mousedown":
                # Check if we're dragging to create a box or clicking to add points
                # Check Ctrl key state for negative points
                ctrl_pressed = False
                if hasattr(e, 'modifiers') and hasattr(e.modifiers, 'ctrl'):
                    ctrl_pressed = e.modifiers.ctrl
                else:
                    ctrl_pressed = state.ctrl_pressed
                
                # If Ctrl is pressed, add negative point
                if ctrl_pressed:
                    state.sam3_neg_points.append((mx, my))
                    print(f"✓ SAM3: Added NEGATIVE point (red) at ({mx:.1f}, {my:.1f})")
                    try:
                        ui.notify("Added negative point (red)", color="warning", timeout=1000)
                    except RuntimeError:
                        pass
                    _refresh_canvas()
                    # Auto-run prediction
                    ui.timer(0.05, _run_sam3_prediction, once=True)
                    return
                
                # Start box drag if no box exists yet and not dragging for long
                if state.rect_wip is None and state.sam3_box is None:
                    state.rect_wip = RectInProgress(
                        x0=mx, y0=my, x1=mx, y1=my,
                        category_id=1,
                    )
                    _refresh_canvas()
                else:
                    # Box already exists - add positive point
                    state.sam3_pos_points.append((mx, my))
                    print(f"✓ SAM3: Added POSITIVE point (green) at ({mx:.1f}, {my:.1f})")
                    try:
                        ui.notify("Added positive point (green)", color="positive", timeout=1000)
                    except RuntimeError:
                        pass
                    _refresh_canvas()
                    # Auto-run prediction
                    ui.timer(0.05, _run_sam3_prediction, once=True)
                return
            
            if e.type == "mouseup":
                if state.rect_wip is not None:
                    state.rect_wip.x1 = mx
                    state.rect_wip.y1 = my
                    # Finalize box (only if dragged enough)
                    x0, y0, x1, y1 = state.rect_wip.x0, state.rect_wip.y0, state.rect_wip.x1, state.rect_wip.y1
                    if abs(x1 - x0) > 5 and abs(y1 - y0) > 5:  # Minimum size for box
                        state.sam3_box = [x0, y0, x1, y1]
                        print(f"✓ SAM3: Created box [{x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f}]")
                        # Auto-run prediction after box is drawn
                        ui.timer(0.05, _run_sam3_prediction, once=True)
                    else:
                        # Too small to be a box - treat as positive point click
                        state.sam3_pos_points.append((mx, my))
                        print(f"✓ SAM3: Added POSITIVE point (green) at ({mx:.1f}, {my:.1f})")
                        try:
                            ui.notify("Added positive point (green)", color="positive", timeout=1000)
                        except RuntimeError:
                            pass
                        # Auto-run prediction
                        ui.timer(0.05, _run_sam3_prediction, once=True)
                    state.rect_wip = None
                    _refresh_canvas()
                return
            
            return  # Don't process regular tool events in SAM3 mode

        # Regular annotation mode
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
                
                # SAM2 button (only show if enabled in config)
                if config.enable_sam2:
                    # Define SAM2 action functions first
                    async def _run_sam2_prediction() -> None:
                        if state.sam2_predictor is None:
                            ui.notify("SAM2 not initialized", color="negative")
                            return
                        
                        fi = _current_frame_idx()
                        if fi is None:
                            ui.notify("No frame selected", color="negative")
                            return
                        
                        # Ensure video is initialized for current video
                        v = _active_video()
                        if v is None:
                            ui.notify("No video open", color="negative")
                            return
                        
                        # Check if we need to initialize video (first time or video changed)
                        if (not hasattr(state.sam2_predictor, 'video_path') or 
                            state.sam2_predictor.video_path is None or 
                            state.sam2_predictor.video_path != Path(v.video_path)):
                            try:
                                print(f"\nInitializing SAM2 for video: {v.video_path}")
                                
                                def _init_video():
                                    state.sam2_predictor.init_video(Path(v.video_path))
                                
                                await asyncio.get_event_loop().run_in_executor(None, _init_video)
                                print(f"✓ SAM2 video initialized\n")
                            except Exception as e:
                                print(f"✗ Video initialization failed: {e}\n")
                                try:
                                    ui.notify(f"Video init failed: {e}", color="negative")
                                except:
                                    pass
                                return
                        
                        # Prepare prompts
                        import numpy as np
                        box = np.array(state.sam2_box) if state.sam2_box else None
                        pos_pts = np.array(state.sam2_pos_points) if state.sam2_pos_points else None
                        neg_pts = np.array(state.sam2_neg_points) if state.sam2_neg_points else None
                        
                        if box is None and pos_pts is None:
                            # Silently skip if no prompts yet
                            return
                        
                        try:
                            print(f"\nRunning SAM2 on frame {fi}...")
                            
                            # Run prediction in executor to avoid blocking UI
                            def _predict():
                                return state.sam2_predictor.predict_frame(fi, box, pos_pts, neg_pts)
                            
                            mask = await asyncio.get_event_loop().run_in_executor(None, _predict)
                            
                            state.sam2_current_mask = mask
                            _refresh_canvas()
                            print(f"✓ SAM2 prediction complete for frame {fi}\n")
                        except Exception as e:
                            print(f"✗ SAM2 prediction failed: {e}\n")
                            traceback.print_exc()
                            try:
                                ui.notify(f"SAM2 prediction failed: {e}", color="negative")
                            except:
                                pass  # Client may have disconnected
                    
                    # Helper to trigger prediction from non-async context
                    def _trigger_sam2_prediction() -> None:
                        """Schedule SAM2 prediction to run in background."""
                        if state.sam2_predictor is not None and (state.sam2_box or state.sam2_pos_points):
                            asyncio.create_task(_run_sam2_prediction())
                    
                    def _clear_sam2_prompts() -> None:
                        state.sam2_box = None
                        state.sam2_pos_points = []
                        state.sam2_neg_points = []
                        state.sam2_current_mask = None
                        _refresh_canvas()
                    
                    # Define refreshable SAM2 action buttons
                    @ui.refreshable
                    def sam2_actions() -> None:
                        if state.sam2_mode:
                            ui.button("Run SAM2", on_click=_run_sam2_prediction).props("dense color=accent")
                            ui.button("Clear", on_click=_clear_sam2_prompts).props("dense")
                    
                    # Define toggle function (must be after sam2_actions since it calls sam2_actions.refresh())
                    async def _toggle_sam2_mode() -> None:
                        # Check if video is open
                        v = _active_video()
                        if v is None:
                            ui.notify("Open a video first to use SAM2", color="warning")
                            return
                        
                        state.sam2_mode = not state.sam2_mode
                        if state.sam2_mode:
                            # Clear regular tool WIP
                            state.polygon_wip = None
                            state.rect_wip = None
                            # Initialize SAM2 predictor if needed (model only, not video)
                            if state.sam2_predictor is None:
                                loading_dialog = None
                                try:
                                    # Show loading dialog
                                    with ui.dialog() as loading_dialog, ui.card():
                                        ui.label("🤖 Loading SAM2 Model...").classes("text-lg font-bold")
                                        ui.label("Model: facebook/sam2-hiera-small").classes("text-sm text-gray-600")
                                        ui.separator()
                                        ui.spinner(size="lg")
                                        ui.label("Downloading & initializing model (~184 MB)").classes("text-sm mt-2")
                                        ui.label("This may take 5-30 seconds...").classes("text-xs text-gray-500")
                                    
                                    loading_dialog.open()
                                    
                                    print("\n" + "="*60)
                                    print("SAM2 INITIALIZATION STARTING")
                                    print("="*60)
                                    from ..sam2_model import SAM2Predictor
                                    
                                    # Run model loading in executor to avoid blocking UI
                                    # Note: Video initialization happens lazily on first prediction
                                    def _init_sam2():
                                        predictor = SAM2Predictor(model_size="small")
                                        return predictor
                                    
                                    # Run in background thread
                                    state.sam2_predictor = await asyncio.get_event_loop().run_in_executor(
                                        None, _init_sam2
                                    )
                                    
                                    # Initialize video immediately since one is already open
                                    try:
                                        print(f"\nInitializing SAM2 for current video: {v.video_path}")
                                        def _init_video():
                                            state.sam2_predictor.init_video(Path(v.video_path))
                                        await asyncio.get_event_loop().run_in_executor(None, _init_video)
                                        print(f"✓ SAM2 video initialized\n")
                                    except Exception as e:
                                        print(f"✗ Video initialization failed: {e}\n")
                                        # Continue anyway - will retry on first prediction
                                    
                                    # Close loading dialog and show success
                                    loading_dialog.close()
                                    ui.notify("✓ SAM2 model ready! Draw box to start.", color="positive", timeout=3000)
                                        
                                except Exception as e:
                                    traceback.print_exc()
                                    print()
                                    
                                    if loading_dialog:
                                        loading_dialog.close()
                                    
                                    ui.notify(f"SAM2 init failed: {e}", color="negative", timeout=5000)
                                        
                                    state.sam2_mode = False
                                    state.sam2_predictor = None
                                    sam2_button.refresh()
                                    sam2_actions.refresh()
                                    _refresh_canvas()
                                    return
                        else:
                            # Clear SAM2 state
                            state.sam2_box = None
                            state.sam2_pos_points = []
                            state.sam2_neg_points = []
                            state.sam2_current_mask = None
                        sam2_button.refresh()
                        sam2_actions.refresh()
                        _refresh_canvas()
                    
                    @ui.refreshable
                    def sam2_button() -> None:
                        color = "primary" if state.sam2_mode else "secondary"
                        ui.button(
                            "SAM2" if not state.sam2_mode else " SAM2 ✓",
                            on_click=_toggle_sam2_mode
                        ).props(f"dense color={color}").tooltip(
                            "Toggle SAM2 mode: Draw box, click for positive points, Ctrl+click for negative. Inference runs automatically!"
                        )
                    
                    # Render both buttons
                    sam2_button()
                    sam2_actions()
                
                ui.separator().props("vertical")
                
                # ========== SAM3 (Promptable Concept Segmentation) ==========
                if config.enable_sam3:
                    async def _run_sam3_prediction() -> None:
                        """Run SAM3 prediction with text + optional box."""
                        v = _active_video()
                        fi = _current_frame_idx()
                        if v is None or fi is None:
                            return
                        
                        if not state.sam3_text_prompt.strip() and state.sam3_box is None:
                            try:
                                ui.notify("Enter text prompt or draw a box", color="warning")
                            except RuntimeError:
                                pass
                            return
                        
                        # Lazy video initialization check
                        if state.sam3_predictor.video_path is None:
                            try:
                                print(f"\nInitializing SAM3 video on first prediction: {v.video_path}")
                                ui.notify("Initializing SAM3 video...", color="info", timeout=2000)
                                
                                def _init_video():
                                    state.sam3_predictor.init_video(Path(v.video_path))
                                
                                await asyncio.get_event_loop().run_in_executor(None, _init_video)
                                print(f"✓ SAM3 video initialized\n")
                            except Exception as e:
                                print(f"✗ SAM3 video initialization failed: {e}\n")
                                traceback.print_exc()
                                try:
                                    ui.notify(f"Video init failed: {e}", color="negative")
                                except RuntimeError:
                                    pass
                                return
                        
                        try:
                            ui.notify("Running SAM3 inference...", color="info", timeout=1000)
                        except RuntimeError:
                            pass
                        
                        # Run prediction in background
                        def _predict():
                            try:
                                print(f"\n🔍 SAM3 Prediction Start:")
                                print(f"  Frame index: {fi}")
                                print(f"  Text prompt: '{state.sam3_text_prompt.strip()}'")
                                print(f"  Box: {state.sam3_box}")
                                print(f"  Positive points: {len(state.sam3_pos_points)}")
                                print(f"  Negative points: {len(state.sam3_neg_points)}")
                                
                                box_arr = np.array(state.sam3_box) if state.sam3_box else None
                                text = state.sam3_text_prompt.strip() if state.sam3_text_prompt.strip() else None
                                pos_points_arr = np.array(state.sam3_pos_points) if state.sam3_pos_points else None
                                neg_points_arr = np.array(state.sam3_neg_points) if state.sam3_neg_points else None
                                
                                print(f"  Box array shape: {box_arr.shape if box_arr is not None else 'None'}")
                                print(f"  Text: {text}")
                                print(f"  Pos points shape: {pos_points_arr.shape if pos_points_arr is not None else 'None'}")
                                print(f"  Neg points shape: {neg_points_arr.shape if neg_points_arr is not None else 'None'}")
                                
                                mask = state.sam3_predictor.predict_frame(
                                    frame_idx=fi,
                                    text_prompt=text,
                                    box=box_arr,
                                    pos_points=pos_points_arr,
                                    neg_points=neg_points_arr,
                                )
                                
                                print(f"✓ SAM3 prediction complete, mask shape: {mask.shape}")
                                return mask
                            except Exception as e:
                                print(f"✗ SAM3 prediction failed with error:")
                                traceback.print_exc()
                                return None
                        
                        async def _async_predict():
                            mask = await asyncio.get_event_loop().run_in_executor(None, _predict)
                            if mask is not None:
                                state.sam3_current_mask = mask
                                _refresh_canvas()
                                try:
                                    ui.notify("✓ SAM3 mask ready", color="positive", timeout=1500)
                                except RuntimeError:
                                    pass  # Client disconnected
                            else:
                                try:
                                    ui.notify("SAM3 prediction failed", color="negative")
                                except RuntimeError:
                                    pass  # Client disconnected
                        
                        # Run async
                        asyncio.create_task(_async_predict())
                    
                    def _clear_sam3_prompts() -> None:
                        state.sam3_text_prompt = "There is a tongue in the image I want you to identify"
                        state.sam3_box = None
                        state.sam3_pos_points = []
                        state.sam3_neg_points = []
                        state.sam3_current_mask = None
                        sam3_text_input.refresh()
                        _refresh_canvas()
                    
                    def _accept_sam3_mask() -> None:
                        """Convert SAM3 mask to polygon annotation."""
                        v = _active_video()
                        fi = _current_frame_idx()
                        if v is None or fi is None or state.sam3_current_mask is None:
                            ui.notify("No mask to accept", color="warning")
                            return
                        
                        # Convert mask to polygon using OpenCV
                        import numpy as np
                        import cv2
                        
                        mask = state.sam3_current_mask.astype(np.uint8) * 255
                        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        if not contours:
                            ui.notify("No contours found in mask", color="warning")
                            return
                        
                        # Take largest contour
                        largest_contour = max(contours, key=cv2.contourArea)
                        
                        # Simplify polygon
                        epsilon = 2.0
                        approx = cv2.approxPolyDP(largest_contour, epsilon, True)
                        
                        # Convert to COCO format
                        vertices = [(float(p[0][0]), float(p[0][1])) for p in approx]
                        if len(vertices) < 3:
                            ui.notify("Polygon too small", color="warning")
                            return
                        
                        # Create annotation
                        _push_undo()
                        segmentation = [coord for v in vertices for coord in v]
                        xs = [v[0] for v in vertices]
                        ys = [v[1] for v in vertices]
                        x_min, x_max = min(xs), max(xs)
                        y_min, y_max = min(ys), max(ys)
                        width = x_max - x_min
                        height = y_max - y_min
                        area = width * height
                        
                        ann = COCOMaskAnnotation(
                            id=state.next_ann_id,
                            image_id=fi,
                            category_id=state.active_category_id,
                            segmentation=[segmentation],
                            bbox=[x_min, y_min, width, height],
                            area=area,
                        )
                        state.next_ann_id += 1
                        
                        state.annotations.setdefault(v.video_path, {}).setdefault(
                            fi, FrameAnnotations(frame_index=fi)
                        ).masks.append(ann)
                        
                        # Clear SAM3 state
                        state.sam3_current_mask = None
                        state.sam3_box = None
                        
                        ann_list.refresh()
                        _refresh_canvas()
                        ui.notify("✓ SAM3 mask accepted", color="positive")
                    
                    # Define refreshable SAM3 action buttons
                    @ui.refreshable
                    def sam3_actions() -> None:
                        if state.sam3_mode:
                            with ui.row().classes("gap-1"):
                                ui.button("Run SAM3", on_click=_run_sam3_prediction).props("dense color=accent")
                                if state.sam3_current_mask is not None:
                                    ui.button("Accept", on_click=_accept_sam3_mask).props("dense color=positive")
                                ui.button("Clear", on_click=_clear_sam3_prompts).props("dense")
                    
                    # Define refreshable text input
                    @ui.refreshable
                    def sam3_text_input() -> None:
                        if state.sam3_mode:
                            def _update_text(e):
                                state.sam3_text_prompt = e.value
                                # Auto-run inference after text change
                                ui.timer(0.05, _run_sam3_prediction, once=True)
                            
                            ui.input(
                                value=state.sam3_text_prompt,
                                on_change=_update_text,
                                placeholder="Enter text prompt (e.g., 'tongue')"
                            ).props("dense outlined").classes("w-64").tooltip(
                                "Text description of what to segment"
                            )
                    
                    # Define toggle function
                    async def _toggle_sam3_mode() -> None:
                        # Check if video is open
                        v = _active_video()
                        if v is None:
                            ui.notify("Open a video first to use SAM3", color="warning")
                            return
                        
                        # Disable SAM2 if active
                        if state.sam2_mode:
                            state.sam2_mode = False
                            sam2_button.refresh()
                            sam2_actions.refresh()
                        
                        state.sam3_mode = not state.sam3_mode
                        if state.sam3_mode:
                            # Clear regular tool WIP
                            state.polygon_wip = None
                            state.rect_wip = None
                            # Initialize SAM3 predictor if needed
                            if state.sam3_predictor is None:
                                loading_dialog = None
                                try:
                                    # Show loading dialog
                                    with ui.dialog() as loading_dialog, ui.card():
                                        ui.label("🤖 Loading SAM3 Model...").classes("text-lg font-bold")
                                        ui.label("Model: facebook/sam3").classes("text-sm text-gray-600")
                                        ui.separator()
                                        ui.spinner(size="lg")
                                        ui.label("Downloading & initializing model (~1.5 GB)").classes("text-sm mt-2")
                                        ui.label("This may take 1-3 minutes on first run...").classes("text-xs text-gray-500")
                                    
                                    loading_dialog.open()
                                    
                                    print("\n" + "="*60)
                                    print("SAM3 INITIALIZATION STARTING")
                                    print("="*60)
                                    from ..sam3_model import SAM3Predictor
                                    
                                    def _init_sam3():
                                        predictor = SAM3Predictor()
                                        return predictor
                                    
                                    state.sam3_predictor = await asyncio.get_event_loop().run_in_executor(
                                        None, _init_sam3
                                    )
                                    
                                    # Initialize video
                                    try:
                                        print(f"\nInitializing SAM3 for current video: {v.video_path}")
                                        def _init_video():
                                            state.sam3_predictor.init_video(Path(v.video_path))
                                        await asyncio.get_event_loop().run_in_executor(None, _init_video)
                                        print(f"✓ SAM3 video initialized\n")
                                    except Exception as e:
                                        print(f"✗ Video initialization failed: {e}\n")
                                    
                                    # Close dialog safely (may fail if client disconnected)
                                    try:
                                        loading_dialog.close()
                                        ui.notify("✓ SAM3 model ready! Enter text or draw box.", color="positive", timeout=3000)
                                    except RuntimeError:
                                        pass  # Client already disconnected, dialog closed automatically
                                        
                                except Exception as e:
                                    traceback.print_exc()
                                    print()
                                    
                                    # Close dialog and show error safely
                                    try:
                                        if loading_dialog:
                                            loading_dialog.close()
                                        
                                        # Check if it's a gated model error
                                        error_msg = str(e)
                                        if "gated" in error_msg.lower() or "401" in error_msg:
                                            ui.notify(
                                                "SAM3 access required - see console for instructions",
                                                color="negative",
                                                timeout=8000
                                            )
                                        else:
                                            ui.notify(f"SAM3 init failed: {e}", color="negative", timeout=5000)
                                    except RuntimeError:
                                        pass  # Client already disconnected
                                        
                                    state.sam3_mode = False
                                    state.sam3_predictor = None
                                    sam3_button.refresh()
                                    sam3_actions.refresh()
                                    sam3_text_input.refresh()
                                    _refresh_canvas()
                                    return
                        else:
                            # Clear SAM3 state
                            state.sam3_box = None
                            state.sam3_current_mask = None
                        
                        sam3_button.refresh()
                        sam3_actions.refresh()
                        sam3_text_input.refresh()
                        _refresh_canvas()
                    
                    @ui.refreshable
                    def sam3_button() -> None:
                        color = "primary" if state.sam3_mode else "secondary"
                        ui.button(
                            "SAM3" if not state.sam3_mode else " SAM3 ✓",
                            on_click=_toggle_sam3_mode
                        ).props(f"dense color={color}").tooltip(
                            "Toggle SAM3 mode: Enter text prompt, optionally draw box to constrain region. Inference runs automatically!"
                        )
                    
                    # Render SAM3 UI
                    sam3_button()
                    sam3_text_input()
                    sam3_actions()
                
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
                        # Access value directly from the input, not from event
                        pos = int(frame_num_input.value) - 1
                        pos = max(0, min(pos, max_pos - 1))
                        if pos != state.current_frame_pos:
                            await _goto_frame(pos)

                    frame_num_input.on("change", _on_frame_num)

                    frame_label_el = ui.label("/ 0").classes("text-xs")

            # Enhanced keyboard navigation
            async def _on_key(e: Any) -> None:
                # Track Ctrl key state for mouse events
                if hasattr(e, 'action'):
                    if e.action == 'keydown':
                        # Handle various Control key names
                        key_str = str(e.key).lower()
                        if key_str in ('control', 'controlleft', 'controlright', 'ctrl'):
                            state.ctrl_pressed = True
                            print(f"🔴 CTRL KEY DOWN detected: key='{e.key}' -> state.ctrl_pressed=True")
                        else:
                            print(f"Key down: '{e.key}' (not Control)")
                    elif e.action == 'keyup':
                        # Handle various Control key names
                        key_str = str(e.key).lower()
                        if key_str in ('control', 'controlleft', 'controlright', 'ctrl'):
                            state.ctrl_pressed = False
                            print(f"🟢 CTRL KEY UP detected: key='{e.key}' -> state.ctrl_pressed=False")
                
                # Only process shortcuts on keydown (or if action not present)
                if hasattr(e, 'action') and e.action != 'keydown':
                    return
                
                # Navigation
                if e.key == "ArrowRight" and not e.modifiers.ctrl:
                    await _next()
                elif e.key == "ArrowLeft" and not e.modifiers.ctrl:
                    await _prev()
                
                # Actions
                elif str(e.key).lower() == "s" and not e.modifiers.shift and not e.modifiers.ctrl:
                    _save()
                elif str(e.key).lower() == "a" and not e.modifiers.shift and not e.modifiers.ctrl:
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
                elif str(e.key).lower() == "u" and not e.modifiers.shift and not e.modifiers.ctrl:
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
                if config.enable_sam2:
                    sam2_tab = ui.tab("SAM2")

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
                
                # SAM2 Panel (only if enabled)
                if config.enable_sam2:
                    with ui.tab_panel(sam2_tab):
                        ui.label("SAM2 Video Segmentation").classes("font-bold")
                        
                        if not state.sam2_mode:
                            ui.label("Click 'SAM2' button in toolbar to enable").classes("text-xs text-gray-600")
                        else:
                            ui.label("Instructions:").classes("text-xs font-semibold mt-2")
                            ui.label("• First drag: Draw bounding box").classes("text-xs text-gray-600")
                            ui.label("• Left-click: Add positive point (green)").classes("text-xs text-gray-600")
                            ui.label("• Right-click: Add negative point (red)").classes("text-xs text-gray-600")
                            ui.label("• Click on point: Remove it").classes("text-xs text-gray-600")
                            ui.label("• Click 'Run SAM2': Generate mask").classes("text-xs text-gray-600")
                        
                        ui.separator()
                        
                        # Propagation controls
                        ui.label("Propagate Forward").classes("font-bold text-xs mt-2")
                        
                        max_frames_input = ui.number(
                            label="Max frames",
                            value=100,
                            min=1,
                            max=1000,
                        ).classes("w-full").props("dense")
                        
                        quality_threshold_input = ui.number(
                            label="Quality threshold",
                            value=0.75,
                            min=0.0,
                            max=1.0,
                            step=0.05,
                        ).classes("w-full").props("dense")
                        
                        async def _propagate_sam2() -> None:
                            if state.sam2_predictor is None or state.sam2_current_mask is None:
                                ui.notify("Run SAM2 prediction first", color="warning")
                                return
                            
                            fi = _current_frame_idx()
                            if fi is None:
                                ui.notify("No frame selected", color="negative")
                                return
                            
                            # Ensure video is initialized
                            v = _active_video()
                            if (v is None or 
                                not hasattr(state.sam2_predictor, 'video_path') or
                                state.sam2_predictor.video_path is None or
                                state.sam2_predictor.video_path != Path(v.video_path)):
                                ui.notify("Video not initialized properly. Try running prediction first.", color="warning")
                                return
                            
                            max_frames = int(max_frames_input.value)
                            quality_threshold = float(quality_threshold_input.value)
                            
                            try:
                                ui.notify(f"Propagating SAM2 for up to {max_frames} frames...", color="info", timeout=10000)
                                print("\n" + "="*60)
                                print(f"SAM2 PROPAGATION STARTING")
                                print(f"Start frame: {fi}")
                                print(f"Max frames: {max_frames}")
                                print(f"Quality threshold: {quality_threshold}")
                                print("="*60 + "\n")
                                
                                # Run propagation in executor to avoid blocking UI
                                def _propagate():
                                    return state.sam2_predictor.propagate_forward(
                                        start_frame=fi,
                                        max_frames=max_frames,
                                        quality_threshold=quality_threshold,
                                    )
                                
                                results = await asyncio.get_event_loop().run_in_executor(None, _propagate)
                                state.sam2_propagated = results
                                propagated_list.refresh()
                                print(f"\n✓ Propagation complete: {len(results)} frames\n")
                                ui.notify(f"Propagated {len(results)} frames!", color="positive")
                            except Exception as e:
                                print(f"\n✗ Propagation failed: {e}\n")
                                ui.notify(f"Propagation failed: {e}", color="negative")
                        
                        ui.button(
                            "Propagate Forward",
                            on_click=_propagate_sam2
                        ).props("color=primary").classes("w-full")
                        
                        ui.separator()
                        
                        # Propagated frames list
                        ui.label("Propagated Frames").classes("font-bold text-xs mt-2")
                        
                        @ui.refreshable
                        def propagated_list() -> None:
                            if not state.sam2_propagated:
                                ui.label("No propagated frames yet").classes("text-xs text-gray-600")
                                return
                            
                            ui.label(f"Total: {len(state.sam2_propagated)} frames").classes("text-xs")
                            
                            # Show first 10 frames
                            for i, (frame_idx, mask, quality) in enumerate(state.sam2_propagated[:10]):
                                with ui.row().classes("items-center gap-1 w-full"):
                                    ui.label(f"Frame {frame_idx}").classes("text-xs")
                                    ui.label(f"Q:{quality:.2f}").classes("text-xs text-gray-600")
                                    ui.space()
                            
                            if len(state.sam2_propagated) > 10:
                                ui.label(f"... and {len(state.sam2_propagated) - 10} more").classes("text-xs text-gray-600")
                        
                        propagated_list()
                        
                        ui.separator()
                        
                        # Export controls
                        ui.label("Export to VOC Dataset").classes("font-bold text-xs mt-2")
                        
                        async def _export_sam2_to_voc() -> None:
                            if not state.sam2_propagated:
                                ui.notify("No propagated frames to export", color="warning")
                                return
                            
                            v = _active_video()
                            if v is None:
                                ui.notify("No video loaded", color="negative")
                                return
                            
                            try:
                                from pathlib import Path
                                from ..sam2_export import export_masks_to_voc
                                
                                # Include current frame if we have a mask
                                all_masks = []
                                if state.sam2_current_mask is not None:
                                    fi = _current_frame_idx()
                                    if fi is not None:
                                        all_masks.append((fi, state.sam2_current_mask))
                                
                                # Add propagated frames
                                for frame_idx, mask, _ in state.sam2_propagated:
                                    all_masks.append((frame_idx, mask))
                                
                                # Export
                                ui.notify(f"Exporting {len(all_masks)} masks to VOC dataset...", color="info", timeout=10000)
                                print("\n" + "="*60)
                                print(f"EXPORTING {len(all_masks)} MASKS TO VOC DATASET")
                                print("="*60 + "\n")
                                
                                # Run export in executor to avoid blocking UI
                                def _export():
                                    return export_masks_to_voc(
                                        video_path=Path(v.video_path),
                                        masks=all_masks,
                                    )
                                
                                created_ids = await asyncio.get_event_loop().run_in_executor(None, _export)
                                
                                print(f"\n✓ Export complete: {len(created_ids)} new frames\n")
                                ui.notify(f"Exported {len(created_ids)} masks to labeled-data/", color="positive", timeout=5000)
                                
                                # Clear SAM2 state after export
                                state.sam2_propagated = []
                                state.sam2_current_mask = None
                                propagated_list.refresh()
                                _refresh_canvas()
                            except Exception as e:
                                print(f"\n✗ Export failed: {e}\n")
                                ui.notify(f"Export failed: {e}", color="negative", timeout=5000)
                        
                        ui.button(
                            "Export All to labeled-data/",
                            on_click=_export_sam2_to_voc
                        ).props("color=accent").classes("w-full")
                        
                        def _clear_sam2_propagated() -> None:
                            state.sam2_propagated = []
                            propagated_list.refresh()
                        
                        ui.button(
                            "Clear Propagated",
                            on_click=_clear_sam2_propagated
                        ).props("dense").classes("w-full mt-2")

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
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Enable verbose logging for NiceGUI and uvicorn
    logging.getLogger('nicegui').setLevel(logging.INFO)
    logging.getLogger('uvicorn').setLevel(logging.INFO)
    logging.getLogger('uvicorn.access').setLevel(logging.INFO)
    
    logger = logging.getLogger(__name__)
    logger.info("Starting tt-label application...")
    
    config = LabelConfig()
    logger.info(f"Configuration: host={config.host}, port={config.port}")

    @ui.page("/")
    def index() -> None:
        logger.info("Page accessed - building UI")
        _make_app(config)

    logger.info(f"Launching NiceGUI server on http://{config.host}:{config.port}")
    ui.run(
        title="tt-label",
        port=config.port,
        host=config.host,
        reload=False,
        show=False,  # Don't auto-open browser
    )
