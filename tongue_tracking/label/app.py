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
# Per-page application logic
# ---------------------------------------------------------------------------

def _make_app() -> None:  # called once per NiceGUI connection
    state = AppState()
    video_mgr: VideoManager | None = None
    img_w: int = 640
    img_h: int = 480

    # NiceGUI element references (set during layout)
    ii: ui.interactive_image | None = None
    frame_slider: ui.slider | None = None
    frame_label_el: ui.label | None = None

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _active_video() -> VideoSettings | None:
        if state.active_video_index is None:
            return None
        return state.open_videos[state.active_video_index]

    def _current_frame_idx() -> int | None:
        if not state.subsampled_indices:
            return None
        pos = max(0, min(state.current_frame_pos, len(state.subsampled_indices) - 1))
        return state.subsampled_indices[pos]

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

    async def _load_frame(pos: int) -> None:
        nonlocal img_w, img_h
        v = _active_video()
        if v is None or video_mgr is None or ii is None:
            return
        state.current_frame_pos = pos
        fi = _current_frame_idx()
        if fi is None:
            return

        crop = v.crop_roi
        loop = asyncio.get_event_loop()
        jpeg = await loop.run_in_executor(
            None, lambda: video_mgr.get_frame_jpeg(fi, crop)
        )
        img_w, img_h = video_mgr.get_frame_shape(crop)
        ii.set_source(base64_jpeg(jpeg))
        _refresh_canvas()
        if frame_label_el is not None:
            frame_label_el.set_text(f"frame {fi} ({pos + 1}/{len(state.subsampled_indices)})")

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
    # Open video dialog
    # -----------------------------------------------------------------------

    async def _open_video_dialog() -> None:
        nonlocal video_mgr, img_w, img_h

        with ui.dialog() as dlg, ui.card().classes("w-96"):
            ui.label("Open Video").classes("text-lg font-bold")
            path_input = ui.input("Video path (.mp4)").classes("w-full")
            out_input = ui.input("Output directory").classes("w-full")
            every_n_input = ui.number("Sample every N frames", value=1, min=1).classes("w-full")

            with ui.row():
                ui.button("Cancel", on_click=dlg.close).props("flat")

                async def _do_open() -> None:
                    nonlocal video_mgr, img_w, img_h
                    vpath = path_input.value.strip()
                    odir = out_input.value.strip()
                    if not vpath or not odir:
                        ui.notify("Fill in both fields", color="negative")
                        return
                    try:
                        mgr = VideoManager(vpath)
                    except ValueError as exc:
                        ui.notify(str(exc), color="negative")
                        return
                    vs = VideoSettings(
                        video_path=vpath,
                        output_dir=odir,
                        subsampling=SubsamplingConfig(
                            mode="every_n",
                            every_n=int(every_n_input.value or 1),
                        ),
                        categories=[CategoryDef(id=1, name="tongue")],
                    )
                    # Try loading existing settings
                    settings_path = Path(odir) / "settings.json"
                    if settings_path.exists():
                        try:
                            vs = load_settings(settings_path)
                        except Exception:
                            pass

                    # Try loading existing annotations
                    ann_path = Path(odir) / "annotations.json"
                    if ann_path.exists():
                        try:
                            existing = load_coco(ann_path)
                            state.annotations[vpath] = coco_dicts_to_frame_anns(existing)
                        except Exception:
                            pass

                    state.open_videos.append(vs)
                    state.active_video_index = len(state.open_videos) - 1
                    video_mgr = mgr
                    indices = mgr.get_subsampled_indices(vs.subsampling)
                    state.subsampled_indices = indices
                    state.current_frame_pos = 0
                    img_w, img_h = mgr.get_frame_shape(vs.crop_roi)

                    if frame_slider is not None:
                        frame_slider.max = max(0, len(indices) - 1)
                        frame_slider.value = 0

                    video_list.refresh()
                    dlg.close()
                    await _load_frame(0)

                ui.button("Open", on_click=_do_open).props("color=primary")

        dlg.open()
        await dlg

    # -----------------------------------------------------------------------
    # Layout
    # -----------------------------------------------------------------------

    ui.keyboard(on_key=lambda e: (
        _save() if e.key == "s" and not e.modifiers.shift and not e.modifiers.ctrl else None
    ))

    with ui.row().classes("w-full h-screen gap-0 items-stretch"):
        # ---- Left sidebar ----
        with ui.column().classes("w-56 bg-gray-100 p-2 gap-2 overflow-y-auto shrink-0"):
            ui.label("Videos").classes("font-bold")
            ui.button("Open video…", on_click=_open_video_dialog).props("dense")

            @ui.refreshable
            def video_list() -> None:
                for idx, vs in enumerate(state.open_videos):
                    active = idx == state.active_video_index
                    name = Path(vs.video_path).name

                    async def _switch(i: int = idx) -> None:
                        nonlocal video_mgr, img_w, img_h
                        state.active_video_index = i
                        vs2 = state.open_videos[i]
                        video_mgr = VideoManager(vs2.video_path)
                        indices = video_mgr.get_subsampled_indices(vs2.subsampling)
                        state.subsampled_indices = indices
                        state.current_frame_pos = 0
                        img_w, img_h = video_mgr.get_frame_shape(vs2.crop_roi)
                        if frame_slider is not None:
                            frame_slider.max = max(0, len(indices) - 1)
                            frame_slider.value = 0
                        video_list.refresh()
                        await _load_frame(0)

                    ui.button(
                        ("▶ " if active else "  ") + name,
                        on_click=_switch,
                    ).props("flat dense align=left").classes("w-full text-left")

            video_list()
            ui.separator()
            ui.label("Settings").classes("font-bold")
            ui.label("ROI: (open video to set)").classes("text-xs text-gray-500")
            ui.label("Categories").classes("font-bold mt-2")
            ui.label("1: tongue (default)").classes("text-xs text-gray-500")

        # ---- Center canvas + timeline ----
        with ui.column().classes("flex-1 gap-0 items-stretch"):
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
            ).classes("flex-1 w-full object-contain")

            # Timeline
            with ui.row().classes("bg-gray-100 p-1 gap-2 items-center"):
                async def _prev() -> None:
                    if state.current_frame_pos > 0:
                        state.current_frame_pos -= 1
                        if frame_slider is not None:
                            frame_slider.value = state.current_frame_pos
                        await _load_frame(state.current_frame_pos)

                async def _next() -> None:
                    if state.current_frame_pos < len(state.subsampled_indices) - 1:
                        state.current_frame_pos += 1
                        if frame_slider is not None:
                            frame_slider.value = state.current_frame_pos
                        await _load_frame(state.current_frame_pos)

                ui.button("◀", on_click=_prev).props("dense flat")

                frame_slider = ui.slider(min=0, max=0, value=0).classes("flex-1")

                async def _on_slider(e: Any) -> None:
                    pos = int(e.value)
                    if pos != state.current_frame_pos:
                        state.current_frame_pos = pos
                        await _load_frame(pos)

                frame_slider.on("change", _on_slider)

                ui.button("▶", on_click=_next).props("dense flat")
                frame_label_el = ui.label("frame -").classes("text-sm w-32 text-right")

        # ---- Right sidebar ----
        with ui.column().classes("w-52 bg-gray-100 p-2 gap-2 overflow-y-auto shrink-0"):
            ui.label("Category").classes("font-bold")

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
            ui.label("Annotations").classes("font-bold")

            @ui.refreshable
            def ann_list() -> None:
                v = _active_video()
                fi = _current_frame_idx()
                if v is None or fi is None:
                    return
                fa = state.annotations.get(v.video_path, {}).get(fi)
                if fa is None:
                    return

                for ann in fa.masks:
                    with ui.row().classes("items-center gap-1"):
                        selected = ann.id == state.selected_annotation_id

                        def _sel_mask(aid: int = ann.id) -> None:
                            state.selected_annotation_id = (
                                None if state.selected_annotation_id == aid else aid
                            )
                            ann_list.refresh()
                            _refresh_canvas()

                        def _del_mask(aid: int = ann.id) -> None:
                            _push_undo()
                            if fa:
                                fa.masks = [m for m in fa.masks if m.id != aid]
                            if state.selected_annotation_id == aid:
                                state.selected_annotation_id = None
                            ann_list.refresh()
                            _refresh_canvas()

                        ui.button(
                            f"mask #{ann.id}",
                            on_click=_sel_mask,
                        ).props("flat dense").classes("text-blue-700" if selected else "")
                        ui.button("✕", on_click=_del_mask).props("flat dense color=negative")

                for ann in fa.rects:
                    with ui.row().classes("items-center gap-1"):
                        selected = ann.id == state.selected_annotation_id

                        def _sel_rect(aid: int = ann.id) -> None:
                            state.selected_annotation_id = (
                                None if state.selected_annotation_id == aid else aid
                            )
                            ann_list.refresh()
                            _refresh_canvas()

                        def _del_rect(aid: int = ann.id) -> None:
                            _push_undo()
                            if fa:
                                fa.rects = [r for r in fa.rects if r.id != aid]
                            if state.selected_annotation_id == aid:
                                state.selected_annotation_id = None
                            ann_list.refresh()
                            _refresh_canvas()

                        ui.button(
                            f"rect #{ann.id}",
                            on_click=_sel_rect,
                        ).props("flat dense").classes("text-green-700" if selected else "")
                        ui.button("✕", on_click=_del_rect).props("flat dense color=negative")

                for ann in fa.points:
                    with ui.row().classes("items-center gap-1"):
                        selected = ann.id == state.selected_annotation_id

                        def _sel_pt(aid: int = ann.id) -> None:
                            state.selected_annotation_id = (
                                None if state.selected_annotation_id == aid else aid
                            )
                            ann_list.refresh()
                            _refresh_canvas()

                        def _del_pt(aid: int = ann.id) -> None:
                            _push_undo()
                            if fa:
                                fa.points = [p for p in fa.points if p.id != aid]
                            if state.selected_annotation_id == aid:
                                state.selected_annotation_id = None
                            ann_list.refresh()
                            _refresh_canvas()

                        ui.button(
                            f"point #{ann.id}",
                            on_click=_sel_pt,
                        ).props("flat dense").classes("text-orange-700" if selected else "")
                        ui.button("✕", on_click=_del_pt).props("flat dense color=negative")

            ann_list()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

@ui.page("/")
def index() -> None:
    _make_app()


def main() -> None:
    ui.run(title="tt-label", port=8088, reload=False)
