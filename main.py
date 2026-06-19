# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy>=1.26",
#     "opencv-python>=4.9",
# ]
#
# # Pin this script to public PyPI. The user-level uv config defaults to a
# # private registry that 401s for these packages; default=true overrides it.
# [[tool.uv.index]]
# url = "https://pypi.org/simple"
# default = true
# ///
"""
Photo de-scanner: split a flatbed scan of several photographs into individual,
deskewed image files.

Workflow (one scan at a time):
  1. DRAW   - drag loose axis-aligned boxes, one per photo. The box is only a
              region hint: it does NOT need to match a tilted photo's angle, it
              just has to enclose the photo plus a little background margin.
  2. BACKGD - click a few representative background pixels. A live mask preview
              shows what is considered background; tune the tolerance with +/-.
              Press 'x' to (optionally) draw cut rectangles: thin separators
              between photos that touch, forced to background so a merged blob
              splits into separate photos.
  3. REVIEW - the tool fits the true (possibly rotated) rectangle of each photo
              inside its box. Click a result to toggle accept/reject. Press
              Enter to export accepted crops, Esc to skip the scan.

Run it (the --no-config flag makes uv ignore the user-level private registry
and use the public PyPI index this script declares inline):
    uv run --no-config main.py scan1.jpg scan2.tif
    uv run --no-config main.py /path/to/folder_of_scans --out ./crops
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# States
# ----------------------------------------------------------------------------
DRAW, BACKGD, CUT, REVIEW = "DRAW", "BACKGD", "CUT", "REVIEW"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}

# Colors are BGR (OpenCV convention).
C_BOX = (0, 200, 255)        # drawn boxes (amber)
C_BOX_LIVE = (0, 255, 255)   # box being dragged
C_ACCEPT = (0, 230, 0)       # accepted detection (green)
C_REJECT = (0, 0, 235)       # rejected detection (red)
C_SAMPLE = (255, 120, 0)     # background sample markers
C_CUT = (255, 0, 255)        # cut rectangles (forced background / separators)
C_TEXT = (255, 255, 255)
C_TEXT_BG = (0, 0, 0)


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    Valid for rotations well under 45 degrees, which is the scanner case.
    """
    pts = pts.astype(np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # top-left  (smallest x+y)
    rect[2] = pts[np.argmax(s)]   # bottom-right (largest x+y)
    d = np.diff(pts, axis=1).ravel()
    rect[1] = pts[np.argmin(d)]   # top-right (smallest y-x)
    rect[3] = pts[np.argmax(d)]   # bottom-left (largest y-x)
    return rect


def screen_size() -> tuple[int, int] | None:
    """Best-effort desktop resolution via stdlib tkinter; None if unavailable."""
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return None


class App:
    def __init__(self, image: np.ndarray, name: str, args: argparse.Namespace):
        self.img = image
        self.name = name
        self.args = args
        self.H, self.W = image.shape[:2]

        # Fit the scan into a sensible window. All per-frame drawing happens at
        # this (small) display resolution, never at full scan resolution.
        # Cap each dimension by --max-display AND by 90% of the screen so the
        # window never spills off-screen.
        limit_w = limit_h = float(args.max_display)
        screen = getattr(args, "screen", None)
        if screen:
            limit_w = min(limit_w, 0.9 * screen[0])
            limit_h = min(limit_h, 0.9 * screen[1])
        self.scale = min(1.0, limit_w / self.W, limit_h / self.H)
        self.disp_w = int(round(self.W * self.scale))
        self.disp_h = int(round(self.H * self.scale))
        self.disp_base = cv2.resize(
            image, (self.disp_w, self.disp_h), interpolation=cv2.INTER_AREA
        )

        self.state = DRAW
        self.boxes: list[tuple[int, int, int, int]] = []   # (x0,y0,x1,y1) image coords
        # cut rectangles: regions forced to background, drawn between touching
        # photos to split a merged foreground blob into separate photos.
        self.cuts: list[tuple[int, int, int, int]] = []
        self._cuts_mask: np.ndarray | None = None  # full-res, built at detection
        # background samples: (ix, iy, bgr_color)
        self.bg_samples: list[tuple[int, int, np.ndarray]] = []
        self.tol = float(args.tol)

        # detections: list of dicts {quad: 4x2 float (image coords), accepted: bool}
        self.detections: list[dict] = []

        # transient drag state (display coords)
        self.dragging = False
        self.drag_start = (0, 0)
        self.drag_cur = (0, 0)

        self._bg_mask: np.ndarray | None = None   # cached full-res background mask
        self._mask_dirty = True
        self._preview_mask: np.ndarray | None = None  # cached display-res mask
        self._preview_dirty = True

        # cached display-res scene (everything except transient drag rect + HUD)
        self._scene: np.ndarray | None = None
        self._scene_dirty = True

        self.win = "photo-descanner"

    def invalidate(self) -> None:
        """Mark the cached scene as needing a rebuild."""
        self._scene_dirty = True

    def _adjust_tol(self, delta: float) -> None:
        """Change the background color tolerance and refresh the masks."""
        self.tol = max(0.0, self.tol + delta)
        self._mask_dirty = self._preview_dirty = True

    # -- coordinate helpers ---------------------------------------------------
    def to_img(self, x: int, y: int) -> tuple[int, int]:
        ix = int(round(x / self.scale))
        iy = int(round(y / self.scale))
        return max(0, min(self.W - 1, ix)), max(0, min(self.H - 1, iy))

    def to_disp(self, x: int, y: int) -> tuple[int, int]:
        return int(round(x * self.scale)), int(round(y * self.scale))

    # -- background mask ------------------------------------------------------
    def _compute_mask(self, image: np.ndarray) -> np.ndarray:
        """Background mask for `image`: 255 where the color is within `tol` of
        any sampled background color. Uses squared distance (no sqrt)."""
        im = image.astype(np.float32)
        t2 = self.tol * self.tol
        dist2 = None
        for (_ix, _iy, color) in self.bg_samples:
            d = im - color.astype(np.float32)
            d2 = np.einsum("ijk,ijk->ij", d, d)  # per-pixel squared distance
            dist2 = d2 if dist2 is None else np.minimum(dist2, d2)
        return (dist2 <= t2).astype(np.uint8) * 255

    def background_mask(self) -> np.ndarray | None:
        """Full-resolution background mask, cached. Used for detection."""
        if not self.bg_samples:
            return None
        if self._bg_mask is not None and not self._mask_dirty:
            return self._bg_mask
        self._bg_mask = self._compute_mask(self.img)
        self._mask_dirty = False
        return self._bg_mask

    def preview_mask(self) -> np.ndarray | None:
        """Display-resolution background mask, cached. Cheap; used for overlay
        so clicking many sample points stays responsive on huge scans."""
        if not self.bg_samples:
            return None
        if self._preview_mask is not None and not self._preview_dirty:
            return self._preview_mask
        self._preview_mask = self._compute_mask(self.disp_base)
        self._preview_dirty = False
        return self._preview_mask

    # -- detection ------------------------------------------------------------
    def refine_box(self, box: tuple[int, int, int, int]) -> np.ndarray | None:
        """Return the 4-corner quad (image coords) of the photo inside `box`."""
        bg = self.background_mask()
        if bg is None:
            return None
        x0, y0, x1, y1 = box
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        bw, bh = x1 - x0, y1 - y0
        if bw < 8 or bh < 8:
            return None

        # Expand the region a little: the user may have drawn slightly inside
        # the photo, and we want room to snap outward to the true edge.
        m = max(8, int(round(0.06 * min(bw, bh))))
        rx0, ry0 = max(0, x0 - m), max(0, y0 - m)
        rx1, ry1 = min(self.W, x1 + m), min(self.H, y1 + m)

        roi_bg = bg[ry0:ry1, rx0:rx1]
        fg = cv2.bitwise_not(roi_bg)  # foreground = not background

        # Clean speckle and close small interior holes (dark/bright photo areas
        # that happen to match the background color).
        k = max(3, int(round(0.006 * max(self.W, self.H))))
        k += (k + 1) % 2  # force odd
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

        # Carve user-drawn cut rectangles out of the foreground AFTER morphology,
        # so a deliberately thin separator between touching photos is not closed
        # back up by the morphological close above.
        if self._cuts_mask is not None:
            fg[self._cuts_mask[ry0:ry1, rx0:rx1] > 0] = 0

        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None

        # Pick the blob the user pointed at: prefer one containing the box
        # center, otherwise the largest. This keeps a touching neighbor out.
        cx, cy = (x0 + x1) / 2 - rx0, (y0 + y1) / 2 - ry0
        min_area = 0.15 * bw * bh
        best, best_score = None, -1.0
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            contains = cv2.pointPolygonTest(c, (float(cx), float(cy)), False) >= 0
            score = area * (10.0 if contains else 1.0)
            if score > best_score:
                best, best_score = c, score
        if best is None:
            return None

        rect = cv2.minAreaRect(best)
        quad = cv2.boxPoints(rect)
        quad[:, 0] += rx0
        quad[:, 1] += ry0
        return order_points(quad)

    def cuts_mask(self) -> np.ndarray | None:
        """Full-resolution mask of the cut rectangles (255 = forced background)."""
        if not self.cuts:
            return None
        mask = np.zeros((self.H, self.W), np.uint8)
        for (x0, y0, x1, y1) in self.cuts:
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
            mask[y0:y1, x0:x1] = 255
        return mask

    def run_detection(self) -> None:
        self._cuts_mask = self.cuts_mask()
        self.detections = []
        for b in self.boxes:
            quad = self.refine_box(b)
            if quad is not None:
                self.detections.append({"quad": quad, "accepted": True})
        self.state = REVIEW
        self.invalidate()

    # -- export ---------------------------------------------------------------
    def export(self, out_dir: Path) -> int:
        out_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        idx = 0  # advances to the next free filename; never overwrites prior runs
        for det in self.detections:
            if not det["accepted"]:
                continue
            rect = order_points(det["quad"])
            (tl, tr, br, bl) = rect
            wA = np.linalg.norm(br - bl)
            wB = np.linalg.norm(tr - tl)
            hA = np.linalg.norm(tr - br)
            hB = np.linalg.norm(tl - bl)
            out_w = int(round(max(wA, wB)))
            out_h = int(round(max(hA, hB)))
            if out_w < 4 or out_h < 4:
                continue
            dst = np.array(
                [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
                dtype=np.float32,
            )
            M = cv2.getPerspectiveTransform(rect, dst)
            crop = cv2.warpPerspective(self.img, M, (out_w, out_h))
            # Pick the next filename that does not already exist, so re-running
            # adds to the output directory instead of clobbering earlier crops.
            while True:
                idx += 1
                path = out_dir / f"{self.name}_{idx:02d}.png"
                if not path.exists():
                    break
            cv2.imwrite(str(path), crop)
            n += 1
            print(f"  wrote {path}  ({out_w}x{out_h})")
        return n

    # -- mouse ----------------------------------------------------------------
    def on_mouse(self, event, x, y, flags, _param):
        # DRAW and CUT share the same drag-a-rectangle gesture; the only
        # difference is which list the finished rectangle lands in. CUT requires
        # a minimal width OR height (so a deliberately thin separator is valid).
        if self.state in (DRAW, CUT):
            if event == cv2.EVENT_LBUTTONDOWN:
                self.dragging = True
                self.drag_start = (x, y)
                self.drag_cur = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
                self.drag_cur = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and self.dragging:
                self.dragging = False
                x0, y0 = self.to_img(*self.drag_start)
                x1, y1 = self.to_img(x, y)
                if self.state == DRAW:
                    if abs(x1 - x0) > 6 and abs(y1 - y0) > 6:
                        self.boxes.append((x0, y0, x1, y1))
                        self.invalidate()
                else:  # CUT: a thin sliver is fine, just needs some extent
                    if abs(x1 - x0) > 2 and abs(y1 - y0) > 2:
                        self.cuts.append((x0, y0, x1, y1))
                        self.invalidate()

        elif self.state == BACKGD:
            if event == cv2.EVENT_LBUTTONDOWN:
                ix, iy = self.to_img(x, y)
                # Average a small patch for a stable color sample.
                r = 3
                patch = self.img[
                    max(0, iy - r):iy + r + 1, max(0, ix - r):ix + r + 1
                ]
                self.bg_samples.append((ix, iy, patch.reshape(-1, 3).mean(axis=0)))
                self._mask_dirty = self._preview_dirty = True
                self.invalidate()

        elif self.state == REVIEW:
            if event == cv2.EVENT_LBUTTONDOWN:
                ix, iy = self.to_img(x, y)
                for det in self.detections:
                    if cv2.pointPolygonTest(
                        det["quad"].astype(np.float32), (float(ix), float(iy)), False
                    ) >= 0:
                        det["accepted"] = not det["accepted"]
                        self.invalidate()
                        break

    # -- rendering ------------------------------------------------------------
    def _build_scene(self) -> np.ndarray:
        """Compose the (display-resolution) static scene for the current state.

        Everything here is cheap because it works at display resolution. The
        only heavy step is the full-res background mask, and that is cached and
        recomputed at most once per change (not per frame).
        """
        scene = self.disp_base.copy()

        # Background mask preview + sample markers (when sampling or cutting).
        if self.state in (BACKGD, CUT):
            mask_disp = self.preview_mask()
            if mask_disp is not None:
                sel = mask_disp > 0
                blue = np.empty_like(scene)
                blue[:] = (255, 80, 0)
                scene[sel] = (0.45 * blue[sel] + 0.55 * scene[sel]).astype(np.uint8)
            for (ix, iy, _color) in self.bg_samples:
                dx, dy = self.to_disp(ix, iy)
                cv2.drawMarker(scene, (dx, dy), C_SAMPLE, cv2.MARKER_CROSS, 14, 2)
                cv2.circle(scene, (dx, dy), 5, C_SAMPLE, 1, cv2.LINE_AA)

        # Cut rectangles (forced-background separators): translucent fill + edge.
        if self.state in (DRAW, BACKGD, CUT) and self.cuts:
            overlay = scene.copy()
            for (x0, y0, x1, y1) in self.cuts:
                cv2.rectangle(overlay, self.to_disp(x0, y0), self.to_disp(x1, y1), C_CUT, -1)
            scene = cv2.addWeighted(overlay, 0.4, scene, 0.6, 0)
            for (x0, y0, x1, y1) in self.cuts:
                cv2.rectangle(scene, self.to_disp(x0, y0), self.to_disp(x1, y1), C_CUT, 1)

        if self.state in (DRAW, BACKGD, CUT):
            for (x0, y0, x1, y1) in self.boxes:
                cv2.rectangle(scene, self.to_disp(x0, y0), self.to_disp(x1, y1), C_BOX, 2)

        if self.state == REVIEW:
            for i, det in enumerate(self.detections):
                color = C_ACCEPT if det["accepted"] else C_REJECT
                q = np.array([self.to_disp(x, y) for (x, y) in det["quad"]], np.int32)
                cv2.polylines(scene, [q], True, color, 2)
                c = q.mean(axis=0).astype(int)
                cv2.putText(scene, str(i + 1), tuple(c), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, color, 2, cv2.LINE_AA)
        return scene

    def render(self) -> np.ndarray:
        if self._scene_dirty or self._scene is None:
            self._scene = self._build_scene()
            self._scene_dirty = False

        disp = self._scene.copy()  # small display-res copy; cheap per frame

        # Transient overlay: the rubber-band rectangle while dragging.
        if self.dragging and self.state in (DRAW, CUT):
            color = C_BOX_LIVE if self.state == DRAW else C_CUT
            cv2.rectangle(disp, self.drag_start, self.drag_cur, color, 2)

        self._draw_hud(disp)
        return disp

    def _draw_hud(self, disp: np.ndarray) -> None:
        if self.state == DRAW:
            lines = [
                f"[DRAW]  photos boxed: {len(self.boxes)}",
                "Drag a loose box around each photo (angle does not matter).",
                "u: undo last   c: clear all   Enter: next (pick background)   Esc: skip scan",
            ]
        elif self.state == BACKGD:
            lines = [
                f"[BACKGROUND]  samples: {len(self.bg_samples)}   tolerance: {self.tol:.0f}",
                "Click a few background spots. Blue = detected background.",
                "+/-: tolerance  u: undo sample  x: cut/separate  b: draw  Enter: detect  Esc: skip",
            ]
        elif self.state == CUT:
            lines = [
                f"[CUT]  separators: {len(self.cuts)}",
                "Drag a thin rectangle between touching photos to force it to background.",
                "u: undo last   c: clear   b: back to background   Enter: detect   Esc: skip",
            ]
        else:
            ok = sum(d["accepted"] for d in self.detections)
            lines = [
                f"[REVIEW]  {ok}/{len(self.detections)} accepted",
                "Click a rectangle to toggle keep (green) / drop (red).",
                "b: tune background   d: edit boxes   Enter: export accepted   Esc: skip",
            ]
        y = 8
        for ln in lines:
            (tw, th), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(disp, (6, y), (6 + tw + 8, y + th + 10), C_TEXT_BG, -1)
            cv2.putText(disp, ln, (10, y + th + 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, C_TEXT, 1, cv2.LINE_AA)
            y += th + 14

    # -- main loop ------------------------------------------------------------
    def run(self, out_dir: Path) -> None:
        # WINDOW_GUI_NORMAL drops the Qt toolbar/status bar (zoom, pan, save,
        # resize widgets) that the expanded GUI adds; we don't need any of it.
        cv2.namedWindow(self.win, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.moveWindow(self.win, 20, 20)
        cv2.setMouseCallback(self.win, self.on_mouse)
        print(f"\n=== {self.name} ({self.W}x{self.H}) ({self.disp_w}x{self.disp_h} window) ===")

        while True:
            cv2.imshow(self.win, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                # Window closed via the title-bar X?
                if cv2.getWindowProperty(self.win, cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue

            # Any real keypress may change state/boxes/samples/tolerance; a
            # single invalidate here keeps the scene cache correct cheaply.
            self.invalidate()

            if key == 27:  # Esc -> skip this scan
                print("  skipped.")
                break

            if self.state == DRAW:
                if key == ord("u") and self.boxes:
                    self.boxes.pop()
                elif key == ord("c"):
                    self.boxes.clear()
                elif key in (13, 10):  # Enter
                    if self.boxes:
                        self.state = BACKGD
                    else:
                        print("  draw at least one box first.")

            elif self.state == BACKGD:
                if key in (ord("+"), ord("=")):
                    self._adjust_tol(+5)
                elif key in (ord("-"), ord("_")):
                    self._adjust_tol(-5)
                elif key == ord("]"):
                    self._adjust_tol(+25)
                elif key == ord("["):
                    self._adjust_tol(-25)
                elif key == ord("u") and self.bg_samples:
                    self.bg_samples.pop()
                    self._mask_dirty = self._preview_dirty = True
                elif key == ord("x"):
                    self.state = CUT
                elif key == ord("b"):
                    self.state = DRAW
                elif key in (13, 10):
                    if self.bg_samples:
                        self.run_detection()
                    else:
                        print("  click at least one background pixel first.")

            elif self.state == CUT:
                if key == ord("u") and self.cuts:
                    self.cuts.pop()
                elif key == ord("c"):
                    self.cuts.clear()
                elif key == ord("b"):
                    self.state = BACKGD
                elif key in (13, 10):
                    if self.bg_samples:
                        self.run_detection()
                    else:
                        print("  click at least one background pixel first.")

            elif self.state == REVIEW:
                if key == ord("b"):
                    self.state = BACKGD
                elif key == ord("x"):
                    self.state = CUT
                elif key == ord("d"):
                    self.state = DRAW
                elif key in (13, 10):
                    count = self.export(out_dir)
                    print(f"  exported {count} photo(s).")
                    break

        cv2.destroyWindow(self.win)


def gather_inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files.extend(
                sorted(f for f in path.iterdir() if f.suffix.lower() in IMAGE_EXTS)
            )
        elif path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            files.append(path)
        else:
            print(f"skipping (not an image/dir): {p}", file=sys.stderr)
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description="Split scanned photos into deskewed files.")
    ap.add_argument("inputs", nargs="+", help="image files and/or directories of scans")
    ap.add_argument("--out", default=None,
                    help="output directory (default: <first input dir>/crops)")
    ap.add_argument("--tol", type=float, default=10,
                    help="initial background color tolerance (default 40)")
    ap.add_argument("--max-display", type=int, default=1400,
                    help="max window dimension in pixels (default 1400)")
    args = ap.parse_args()
    args.screen = screen_size()  # cap window to the desktop

    files = gather_inputs(args.inputs)
    if not files:
        print("no input images found.", file=sys.stderr)
        return 1

    out_dir = Path(args.out) if args.out else files[0].parent / "crops"
    print(f"output directory: {out_dir.resolve()}")

    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            print(f"could not read {f}", file=sys.stderr)
            continue
        App(img, f.stem, args).run(out_dir)

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
