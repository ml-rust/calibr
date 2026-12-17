#!/usr/bin/env python3
"""Self-contained live E2E test runner for Calibr Studio over AXP 0.2.0.

Drives a real `calibr-app --automation` process inside an isolated headless `Xvfb`
display with an isolated temporary `AXP_RUNTIME_DIR`, exercising `calibr-cu`, raw
HTTP L0 endpoint discovery, live SSE `state.subscribe` streaming, modeling journeys,
all Start Hub templates, all curated samples, all 9 workspaces x 6 profiles, real
X11 pointer/camera interaction, and pure-Python PNG pixel verification.

Zero third-party Python dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import argparse
import atexit
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.request
import zlib


ALL_CASES: tuple[str, ...] = (
    "discovery",
    "sse",
    "smoke",
    "templates",
    "samples",
    "workspaces_and_profiles",
    "feature_builders",
    "chrome_sidebar_assistant_exports",
    "specialized_panels",
    "x11_interaction",
)

# 6 Start Hub blank templates (see `calibr-app/src/components/start_hub.rs` and
# `calibr-app/src/state/start_hub.rs`). Note: the Start Hub "Mesh / Scan" card
# (`hub.new.mesh`) dispatches `DocNew { workspace: "Inspect" }` and creates
# `untitled_mesh.calibr`.
START_HUB_TEMPLATES: tuple[tuple[str, str, str], ...] = (
    ("part", "part", "untitled_part.calibr"),
    ("assembly", "assembly", "untitled_assembly.calibr"),
    ("drawing", "drawing", "untitled_drawing.calibr"),
    ("sheetmetal", "sheetmetal", "untitled_sheet.calibr"),
    ("surface", "surface", "untitled_surface.calibr"),
    ("mesh", "inspect", "untitled_mesh.calibr"),
)

CURATED_SAMPLES: tuple[str, ...] = (
    "mounting-bracket",
    "sheet-metal-u-bracket",
    "fea-l-bracket",
    "parametric-coin-sorter",
    "side-mirror-housing",
)

# All 9 workspaces: (CLI arg, expected ActiveViewSnapshot.workspace, ui-tree id)
WORKSPACES: tuple[tuple[str, str, str], ...] = (
    ("part", "Modeling", "workspace.part"),
    ("surface", "Surface", "workspace.surface"),
    ("sketch", "Sketch", "workspace.sketch"),
    ("assembly", "Assembly", "workspace.assembly"),
    ("drawing", "Drawing", "workspace.drawing"),
    ("sheetmetal", "SheetMetal", "workspace.sheetmetal"),
    ("sim", "Simulation", "workspace.sim"),
    ("inspect", "Inspect", "workspace.inspect"),
    ("render", "Render", "workspace.render"),
)

# All 6 profiles on Part: (CLI arg, expected marker tool.* id, sample fixture id)
PROFILES_ON_PART: tuple[tuple[str, str, str], ...] = (
    ("mcad", "tool.extrude", "mounting-bracket"),
    ("direct", "tool.bevel", "mounting-bracket"),
    ("maker", "tool.add", "mounting-bracket"),
    ("drafting2d", "tool.line", "mounting-bracket"),
    ("simcam", "tool.run-fea", "fea-l-bracket"),
    ("viz", "tool.zebra", "mounting-bracket"),
)

# Complete set of Row 2 toolbar labels from `calibr-app/src/components/tool_strip.rs`.
ALL_TOOL_LABELS: tuple[str, ...] = (
    # Part (MCAD)
    "Extrude",
    "Cut",
    "Revolve",
    "Hole",
    "Fillet",
    "Chamfer",
    "Shell",
    "Pattern",
    "Mirror",
    "Direct Edit",
    "STEP",
    "Export",
    # Direct
    "Bevel",
    "Offset",
    "Boolean",
    "Knife",
    "Replace Face",
    "Delete + Heal",
    "Draft",
    # Maker
    "Add",
    "Round",
    "Hollow",
    "Array",
    "Send to Slicer",
    "Export 3MF/STL",
    # Mesh
    "Move",
    "Copy",
    "Scale",
    "Plane Cut",
    "Smooth",
    "Repair",
    "Decimate",
    "Convert to B-Rep",
    # Drafting 2D
    "Line",
    "Circle",
    "Arc",
    "Rect",
    "Trim",
    "Dim",
    "Layers",
    "Block",
    "XREF",
    "Export DXF/SVG",
    # Sim / CAM
    "Mesh",
    "Fixture",
    "Load",
    "Run FEA",
    "Von Mises",
    "Section",
    "Probe",
    "Design Study",
    # Viz
    "Zebra",
    "Measure",
    "Appearances",
    "Export GLB",
    # Surface
    "Loft Surface",
    "Sweep Surface",
    "Boundary Fill",
    "Extend",
    "Knit to Solid",
    "Thicken",
    "Curvature",
    "Combs",
    # Sketch
    "Spline",
    "Constraint",
    "Dimension",
    "Region Union",
    "Region Cut",
    "Region Intersect",
    # Assembly
    "Insert Part",
    "Mate",
    "Interference",
    "Explode",
    # Drawing
    "Base View",
    "Section View",
    "Title Block",
    # SheetMetal
    "Base Flange",
    "Edge Flange",
    "Cutout",
    "Unfold",
    "Flat Pattern",
    "Export DXF",
    # Sim / Inspect / Render
    "Ergonomics",
    "STEP Heal",
    "CST Diff",
    "Manifold Check",
    "DFM",
    "Mold Draft",
    "Print Check",
    "Render Studio",
    "Studio PBR",
    "Export PNG",
)

FILE_MODAL_TOOL_SLUGS: frozenset[str] = frozenset(
    {
        "tool.step",
        "tool.step-heal",
        "tool.export",
        "tool.export-3mf-stl",
        "tool.export-dxf-svg",
        "tool.export-dxf",
        "tool.export-glb",
        "tool.export-png",
        "tool.send-to-slicer",
    }
)


def ui_semantic_slug(label: str) -> str:
    """Mirror `calibr_app::automation::ui_semantic_slug` exactly."""
    out: list[str] = []
    prev_dash = False
    for ch in label:
        if ch.isascii() and ch.isalnum():
            out.append(ch.lower())
            prev_dash = False
        elif out and not prev_dash:
            out.append("-")
            prev_dash = True
    if out and out[-1] == "-":
        out.pop()
    return "".join(out)


TOOL_SLUG_TO_LABEL: dict[str, str] = {
    f"tool.{ui_semantic_slug(label)}": label for label in ALL_TOOL_LABELS
}


class AssertionFailure(Exception):
    """Raised when a test assertion or CLI invocation fails."""


class HarnessError(Exception):
    """Raised when the test harness itself fails to start or loses calibr-app."""


@dataclass
class AssertionRecord:
    """Outcome of a single named assertion inside a test case."""

    name: str
    passed: bool
    detail: str


@dataclass
class CaseResult:
    """Structured result for one E2E test case."""

    name: str
    passed: bool
    duration_s: float
    assertions: list[AssertionRecord] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class PngStats:
    """Summary pixel metrics extracted from a sampled PNG image."""

    width: int
    height: int
    color_type: int
    sampled_pixels: int
    distinct_colors: int
    channel_spread: int
    is_non_blank: bool


# ---------------------------------------------------------------------------
# Pure-Python stdlib PNG decoding and visual diffing
# ---------------------------------------------------------------------------

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _unfilter_scanlines(raw: bytes, width: int, height: int, bpp: int) -> list[bytes]:
    """Decode PNG scanlines supporting all 5 PNG filter types (0..=4)."""
    row_bytes = width * bpp
    expected_len = height * (row_bytes + 1)
    if len(raw) < expected_len:
        raise AssertionFailure(
            f"truncated PNG IDAT payload: got {len(raw)} bytes, expected >= {expected_len}"
        )

    rows: list[bytes] = []
    prev = bytes(row_bytes)
    mv = memoryview(raw)
    pos = 0

    for _ in range(height):
        ftype = raw[pos]
        pos += 1
        src = mv[pos : pos + row_bytes]
        pos += row_bytes

        if ftype == 0:
            cur_bytes = src.tobytes()
        elif ftype == 1:
            cur = bytearray(src)
            for i in range(bpp, row_bytes):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
            cur_bytes = bytes(cur)
        elif ftype == 2:
            cur = bytearray(row_bytes)
            for i in range(row_bytes):
                cur[i] = (src[i] + prev[i]) & 0xFF
            cur_bytes = bytes(cur)
        elif ftype == 3:
            cur = bytearray(row_bytes)
            for i in range(bpp):
                cur[i] = (src[i] + (prev[i] >> 1)) & 0xFF
            for i in range(bpp, row_bytes):
                cur[i] = (src[i] + ((cur[i - bpp] + prev[i]) >> 1)) & 0xFF
            cur_bytes = bytes(cur)
        elif ftype == 4:
            cur = bytearray(row_bytes)
            for i in range(bpp):
                cur[i] = (src[i] + prev[i]) & 0xFF
            for i in range(bpp, row_bytes):
                a = cur[i - bpp]
                b = prev[i]
                c = prev[i - bpp]
                p = a + b - c
                pa = p - a
                if pa < 0:
                    pa = -pa
                pb = p - b
                if pb < 0:
                    pb = -pb
                pc = p - c
                if pc < 0:
                    pc = -pc
                if pa <= pb and pa <= pc:
                    pr = a
                elif pb <= pc:
                    pr = b
                else:
                    pr = c
                cur[i] = (src[i] + pr) & 0xFF
            cur_bytes = bytes(cur)
        else:
            raise AssertionFailure(f"unsupported PNG scanline filter type: {ftype}")

        rows.append(cur_bytes)
        prev = cur_bytes

    return rows


def decode_png_sampled_rgb(
    path: Path, stride: int = 4
) -> tuple[int, int, int, bytes]:
    """Parse an 8-bit RGB/RGBA PNG and return `(width, height, color_type, sampled_rgb)`."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != _PNG_SIGNATURE:
        raise AssertionFailure(f"invalid PNG signature in {path}")

    width = height = bit_depth = color_type = interlace = -1
    idat_parts: list[bytes] = []
    offset = 8
    total = len(data)

    while offset + 8 <= total:
        length, ctype = struct.unpack_from(">I4s", data, offset)
        offset += 8
        if offset + length + 4 > total:
            raise AssertionFailure(f"truncated PNG chunk {ctype!r} in {path}")
        chunk_data = data[offset : offset + length]
        offset += length + 4

        if ctype == b"IHDR":
            if length != 13:
                raise AssertionFailure(f"invalid IHDR length {length} in {path}")
            (
                width,
                height,
                bit_depth,
                color_type,
                _compression,
                _filter_method,
                interlace,
            ) = struct.unpack(">IIBBBBB", chunk_data)
        elif ctype == b"IDAT":
            idat_parts.append(chunk_data)
        elif ctype == b"IEND":
            break

    if width <= 0 or height <= 0:
        raise AssertionFailure(f"missing or invalid IHDR in {path}")
    if bit_depth != 8:
        raise AssertionFailure(f"unsupported PNG bit depth {bit_depth} in {path} (expected 8)")
    if color_type == 2:
        bpp = 3
    elif color_type == 6:
        bpp = 4
    else:
        raise AssertionFailure(
            f"unsupported PNG color type {color_type} in {path} (expected 2 RGB or 6 RGBA)"
        )
    if interlace != 0:
        raise AssertionFailure(f"unsupported interlaced PNG (interlace={interlace}) in {path}")
    if not idat_parts:
        raise AssertionFailure(f"no IDAT chunks found in {path}")

    raw = zlib.decompress(b"".join(idat_parts))
    rows = _unfilter_scanlines(raw, width, height, bpp)

    sampled = bytearray()
    col_step = stride * bpp
    row_limit = width * bpp
    for y in range(0, height, stride):
        row = rows[y]
        for x_off in range(0, row_limit, col_step):
            sampled.append(row[x_off])
            sampled.append(row[x_off + 1])
            sampled.append(row[x_off + 2])

    return width, height, color_type, bytes(sampled)


def png_stats(path: Path, stride: int = 4) -> PngStats:
    """Compute color diversity and channel spread over a stride-sampled PNG."""
    width, height, color_type, rgb = decode_png_sampled_rgb(path, stride=stride)
    sampled_pixels = len(rgb) // 3
    if sampled_pixels == 0:
        raise AssertionFailure(f"PNG {path} yielded zero sampled pixels")

    quantized: set[int] = set()
    min_r = min_g = min_b = 255
    max_r = max_g = max_b = 0

    for i in range(0, len(rgb), 3):
        r = rgb[i]
        g = rgb[i + 1]
        b = rgb[i + 2]
        if r < min_r:
            min_r = r
        if r > max_r:
            max_r = r
        if g < min_g:
            min_g = g
        if g > max_g:
            max_g = g
        if b < min_b:
            min_b = b
        if b > max_b:
            max_b = b
        quantized.add(((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3))

    distinct_colors = len(quantized)
    channel_spread = max(max_r - min_r, max_g - min_g, max_b - min_b)
    is_non_blank = distinct_colors >= 8 and channel_spread > 15
    return PngStats(
        width=width,
        height=height,
        color_type=color_type,
        sampled_pixels=sampled_pixels,
        distinct_colors=distinct_colors,
        channel_spread=channel_spread,
        is_non_blank=is_non_blank,
    )


def png_diff_fraction(
    path_a: Path,
    path_b: Path,
    stride: int = 4,
    l1_threshold: int = 12,
) -> float:
    """Return fraction of stride-sampled pixels differing by > `l1_threshold` L1 RGB distance."""
    wa, ha, _, rgb_a = decode_png_sampled_rgb(path_a, stride=stride)
    wb, hb, _, rgb_b = decode_png_sampled_rgb(path_b, stride=stride)
    if (wa, ha) != (wb, hb) or len(rgb_a) != len(rgb_b):
        return 1.0

    total_pixels = len(rgb_a) // 3
    if total_pixels == 0:
        return 0.0

    differing = 0
    for i in range(0, len(rgb_a), 3):
        dr = rgb_a[i] - rgb_b[i]
        if dr < 0:
            dr = -dr
        dg = rgb_a[i + 1] - rgb_b[i + 1]
        if dg < 0:
            dg = -dg
        db = rgb_a[i + 2] - rgb_b[i + 2]
        if db < 0:
            db = -db
        if dr + dg + db > l1_threshold:
            differing += 1

    return differing / total_pixels


# ---------------------------------------------------------------------------
# Isolated headless Xvfb + calibr-app + AXP harness
# ---------------------------------------------------------------------------


def find_free_display(start: int = 90, end: int = 199) -> int:
    """Scan X11 display numbers `[start..=end]` for one free of socket & lock files."""
    for n in range(start, end + 1):
        sock = Path(f"/tmp/.X11-unix/X{n}")
        lock = Path(f"/tmp/.X{n}-lock")
        if not sock.exists() and not lock.exists():
            return n
    raise HarnessError(f"no free X11 display found in range :{start}..:{end}")


def resolve_binary(explicit: Path | None, repo_root: Path, name: str) -> Path:
    """Resolve an explicit binary path or auto-detect debug then release target binary."""
    if explicit is not None:
        resolved = explicit.resolve()
        if not resolved.is_file():
            raise HarnessError(f"specified binary not found: {resolved}")
        return resolved

    candidates = (
        repo_root / "target" / "debug" / name,
        repo_root / "target" / "release" / name,
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise HarnessError(
        f"could not locate executable '{name}' (searched: {searched}); "
        f"build it first or pass --{'app-bin' if name == 'calibr-app' else 'cu-bin'}"
    )


def _terminate_proc(proc: subprocess.Popen[Any] | None, timeout_s: float = 3.0) -> None:
    """Gracefully terminate a child process, escalating to SIGKILL if needed."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass
    except OSError:
        pass


class CalibrLiveHarness:
    """Manages an isolated Xvfb display, `AXP_RUNTIME_DIR`, and `calibr-app --automation`."""

    def __init__(
        self,
        *,
        app_bin: Path,
        cu_bin: Path,
        out_dir: Path,
        display: int | None,
        width: int,
        height: int,
        settle_s: float,
        keep_artifacts: bool,
        no_screenshots: bool,
        startup_timeout_s: float,
    ) -> None:
        self.app_bin = app_bin
        self.cu_bin = cu_bin
        self.out_dir = out_dir
        self.display = display if display is not None else find_free_display()
        self.width = width
        self.height = height
        self.settle_s = settle_s
        self.keep_artifacts = keep_artifacts
        self.no_screenshots = no_screenshots
        self.startup_timeout_s = startup_timeout_s

        self.axp_runtime_dir: Path | None = None
        self.app_log_path: Path = out_dir / "calibr-app.log"
        self._app_log_fp: Any = None
        self.xvfb_proc: subprocess.Popen[bytes] | None = None
        self.app_proc: subprocess.Popen[bytes] | None = None
        self._cleaned_up = False
        self._captured_pngs: list[Path] = []
        self._ffmpeg_path = shutil.which("ffmpeg")
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None

    @property
    def display_str(self) -> str:
        return f":{self.display}"

    @property
    def manifest_latest_path(self) -> Path:
        assert self.axp_runtime_dir is not None
        return self.axp_runtime_dir / "calibr" / "latest.json"

    def child_env(self) -> dict[str, str]:
        """Return isolated environment for `calibr-app`, `calibr-cu`, and capture tools."""
        assert self.axp_runtime_dir is not None
        env = os.environ.copy()
        env["DISPLAY"] = self.display_str
        env["WINIT_UNIX_BACKEND"] = "x11"
        env["AXP_RUNTIME_DIR"] = str(self.axp_runtime_dir)
        return env

    def log_tail(self, lines: int = 40) -> str:
        """Read the last `lines` lines of `calibr-app.log` for failure diagnostics."""
        if self._app_log_fp is not None:
            try:
                self._app_log_fp.flush()
            except Exception:
                pass
        if not self.app_log_path.is_file():
            return "<calibr-app.log not created>"
        try:
            content = self.app_log_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return f"<failed to read calibr-app.log: {exc}>"
        tail = content.splitlines()[-lines:]
        return "\n".join(tail) if tail else "<calibr-app.log is empty>"

    def _install_signal_handlers(self) -> None:
        atexit.register(self.cleanup)

        def _handle_signal(signum: int, _frame: Any) -> None:
            self.cleanup()
            raise SystemExit(128 + signum)

        self._prev_sigint = signal.getsignal(signal.SIGINT)
        self._prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

    def _restore_signal_handlers(self) -> None:
        if self._prev_sigint is not None:
            signal.signal(signal.SIGINT, self._prev_sigint)
            self._prev_sigint = None
        if self._prev_sigterm is not None:
            signal.signal(signal.SIGTERM, self._prev_sigterm)
            self._prev_sigterm = None

    def start(self) -> dict[str, Any]:
        """Boot isolated Xvfb and `calibr-app --automation`, polling until AXP is ready."""
        if shutil.which("Xvfb") is None:
            raise HarnessError("Xvfb not found in PATH; install xvfb to run headless live E2E")

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.axp_runtime_dir = Path(tempfile.mkdtemp(prefix="calibr-e2e-axp-"))
        self._cleaned_up = False
        self._install_signal_handlers()

        # 1. Start isolated Xvfb display
        xvfb_cmd = [
            "Xvfb",
            self.display_str,
            "-screen",
            "0",
            f"{self.width}x{self.height}x24",
            "-nolisten",
            "tcp",
        ]
        self.xvfb_proc = subprocess.Popen(
            xvfb_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        # Wait briefly and confirm Xvfb stayed alive and opened its UNIX socket
        sock_path = Path(f"/tmp/.X11-unix/X{self.display}")
        xvfb_deadline = time.monotonic() + 5.0
        while time.monotonic() < xvfb_deadline:
            rc = self.xvfb_proc.poll()
            if rc is not None:
                stderr = ""
                if self.xvfb_proc.stderr is not None:
                    stderr = self.xvfb_proc.stderr.read().decode("utf-8", errors="replace").strip()
                raise HarnessError(
                    f"Xvfb exited immediately with code {rc} on {self.display_str}: {stderr}"
                )
            if sock_path.exists():
                break
            time.sleep(0.05)

        if self.xvfb_proc.poll() is not None:
            raise HarnessError(f"Xvfb terminated unexpectedly on {self.display_str}")

        # 2. Spawn calibr-app --automation
        self._app_log_fp = self.app_log_path.open("w", encoding="utf-8")
        self.app_proc = subprocess.Popen(
            [str(self.app_bin), "--automation"],
            env=self.child_env(),
            stdout=self._app_log_fp,
            stderr=subprocess.STDOUT,
        )

        # 3. Poll calibr-cu discover until valid AXP discovery JSON responds
        deadline = time.monotonic() + self.startup_timeout_s
        last_err = "endpoint not yet published"
        discovered_doc: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            rc = self.app_proc.poll()
            if rc is not None:
                raise HarnessError(
                    f"calibr-app exited prematurely with code {rc} during startup.\n"
                    f"--- calibr-app.log tail ---\n{self.log_tail()}"
                )
            if self.xvfb_proc.poll() is not None:
                raise HarnessError(
                    f"Xvfb exited prematurely with code {self.xvfb_proc.returncode} during startup"
                )
            try:
                proc = subprocess.run(
                    [str(self.cu_bin), "discover"],
                    env=self.child_env(),
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                last_err = "calibr-cu discover timed out after 5.0s"
                time.sleep(0.15)
                continue
            if proc.returncode == 0:
                try:
                    doc = json.loads(proc.stdout)
                except json.JSONDecodeError as exc:
                    last_err = f"invalid JSON from discover: {exc}"
                else:
                    if isinstance(doc, dict) and doc.get("protocol") == "axp":
                        discovered_doc = doc
                        break
                    last_err = f"unexpected discover payload: {doc!r}"
            else:
                last_err = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
            time.sleep(0.15)

        if discovered_doc is None:
            raise HarnessError(
                f"timed out after {self.startup_timeout_s:.1f}s waiting for calibr-cu discover "
                f"(last error: {last_err}).\n--- calibr-app.log tail ---\n{self.log_tail()}"
            )

        # 4. Poll calibr-cu state until StudioRoot has mounted and synced initial state
        last_state_err = "state not yet synced"
        while time.monotonic() < deadline:
            rc = self.app_proc.poll()
            if rc is not None:
                raise HarnessError(
                    f"calibr-app exited prematurely with code {rc} before StudioRoot mounted.\n"
                    f"--- calibr-app.log tail ---\n{self.log_tail()}"
                )
            if self.xvfb_proc.poll() is not None:
                raise HarnessError(
                    f"Xvfb exited prematurely with code {self.xvfb_proc.returncode} before StudioRoot mounted"
                )
            try:
                proc = subprocess.run(
                    [str(self.cu_bin), "state"],
                    env=self.child_env(),
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                last_state_err = "calibr-cu state timed out after 5.0s"
                time.sleep(0.15)
                continue
            if proc.returncode == 0:
                try:
                    st = json.loads(proc.stdout)
                except json.JSONDecodeError as exc:
                    last_state_err = f"invalid JSON from state: {exc}"
                else:
                    if (
                        isinstance(st, dict)
                        and isinstance(st.get("doc_title"), str)
                        and bool(st["doc_title"].strip())
                        and isinstance(st.get("revision"), int)
                        and st["revision"] >= 1
                    ):
                        return discovered_doc
                    last_state_err = (
                        f"waiting for StudioRoot sync "
                        f"(doc_title={st.get('doc_title')!r}, revision={st.get('revision')!r})"
                    )
            else:
                last_state_err = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
            time.sleep(0.15)

        raise HarnessError(
            f"timed out after {self.startup_timeout_s:.1f}s waiting for StudioRoot initial state sync "
            f"(last error: {last_state_err}).\n--- calibr-app.log tail ---\n{self.log_tail()}"
        )

    def ensure_alive(self) -> None:
        """Fail fast if `calibr-app` or `Xvfb` died unexpectedly."""
        if self.app_proc is not None and self.app_proc.poll() is not None:
            raise HarnessError(
                f"calibr-app crashed with exit code {self.app_proc.returncode}.\n"
                f"--- calibr-app.log tail ---\n{self.log_tail()}"
            )
        if self.xvfb_proc is not None and self.xvfb_proc.poll() is not None:
            raise HarnessError(
                f"Xvfb exited unexpectedly with code {self.xvfb_proc.returncode}"
            )

    def run_cu(self, args: list[str], timeout_s: float = 30.0) -> Any:
        """Execute `calibr-cu <args>` and return parsed JSON stdout, failing on any error."""
        self.ensure_alive()
        cmd = [str(self.cu_bin), *args]
        try:
            proc = subprocess.run(
                cmd,
                env=self.child_env(),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise AssertionFailure(
                f"command timed out after {timeout_s}s: {' '.join(cmd)}"
            ) from exc

        if proc.returncode != 0:
            raise AssertionFailure(
                f"calibr-cu {' '.join(args)} failed (exit {proc.returncode})\n"
                f"stdout: {proc.stdout.strip() or '<empty>'}\n"
                f"stderr: {proc.stderr.strip() or '<empty>'}"
            )
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionFailure(
                f"calibr-cu {' '.join(args)} produced non-JSON stdout: {exc}\n"
                f"stdout: {proc.stdout.strip() or '<empty>'}\n"
                f"stderr: {proc.stderr.strip() or '<empty>'}"
            ) from exc

    def action(self, args: list[str], timeout_s: float = 30.0) -> dict[str, Any]:
        """Dispatch a `calibr-cu action <args>` call and return the `StudioActionResult`."""
        res = self.run_cu(["action", *args], timeout_s=timeout_s)
        if not isinstance(res, dict):
            raise AssertionFailure(f"expected JSON object from action {args}, got {type(res).__name__}")
        return res

    def action_json(self, payload: dict[str, Any], timeout_s: float = 30.0) -> dict[str, Any]:
        """Dispatch a raw JSON `StudioAction` via `calibr-cu action --json`."""
        return self.action(["--json", json.dumps(payload)], timeout_s=timeout_s)

    def capture_screenshot(self, filename: str) -> tuple[Path | None, PngStats | None]:
        """Wait `settle_s`, capture a PNG via `ffmpeg` (or `calibr-cu screenshot`), and analyze it."""
        if self.no_screenshots:
            return None, None
        self.ensure_alive()
        if self.settle_s > 0:
            time.sleep(self.settle_s)

        out_path = self.out_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            out_path.unlink()

        if self._ffmpeg_path is not None:
            cmd = [
                self._ffmpeg_path,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "x11grab",
                "-video_size",
                f"{self.width}x{self.height}",
                "-i",
                self.display_str,
                "-frames:v",
                "1",
                str(out_path),
            ]
            proc = subprocess.run(
                cmd,
                env=self.child_env(),
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
                raise AssertionFailure(
                    f"ffmpeg screenshot failed for {out_path} (exit {proc.returncode})\n"
                    f"stderr: {proc.stderr.strip() or '<empty>'}"
                )
        else:
            self.run_cu(["screenshot", "--path", str(out_path)], timeout_s=15.0)
            if not out_path.is_file() or out_path.stat().st_size == 0:
                raise AssertionFailure(
                    f"calibr-cu screenshot did not produce a non-empty PNG at {out_path}"
                )

        self._captured_pngs.append(out_path)
        stats = png_stats(out_path)
        return out_path, stats

    def cleanup(self) -> None:
        """Idempotently stop `calibr-app` and `Xvfb`, and remove isolated temp state."""
        if self._cleaned_up:
            return
        self._cleaned_up = True

        _terminate_proc(self.app_proc, timeout_s=3.0)
        self.app_proc = None

        _terminate_proc(self.xvfb_proc, timeout_s=2.0)
        if self.xvfb_proc is not None and self.xvfb_proc.stderr is not None:
            try:
                self.xvfb_proc.stderr.close()
            except Exception:
                pass
        self.xvfb_proc = None

        if self._app_log_fp is not None:
            try:
                self._app_log_fp.flush()
                self._app_log_fp.close()
            except Exception:
                pass
            self._app_log_fp = None

        if self.axp_runtime_dir is not None and self.axp_runtime_dir.exists():
            shutil.rmtree(self.axp_runtime_dir, ignore_errors=True)

        if not self.keep_artifacts:
            for png in self._captured_pngs:
                try:
                    png.unlink(missing_ok=True)
                except OSError:
                    pass

        self._restore_signal_handlers()


# ---------------------------------------------------------------------------
# Case execution helper
# ---------------------------------------------------------------------------


class CaseContext:
    """Tracks live progress, assertions, metrics, and artifact paths for a test case."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.assertions: list[AssertionRecord] = []
        self.metrics: dict[str, Any] = {}
        self.artifacts: list[str] = []

    def step(self, message: str) -> None:
        print(f"  [{self.name}] {message}", flush=True)

    def check(self, name: str, condition: bool, detail: str) -> None:
        self.assertions.append(AssertionRecord(name=name, passed=bool(condition), detail=detail))
        if not condition:
            raise AssertionFailure(f"{name}: {detail}")

    def check_eq(self, name: str, actual: Any, expected: Any) -> None:
        self.check(name, actual == expected, f"actual={actual!r}, expected={expected!r}")

    def record_artifact(self, path: Path | None, stats: PngStats | None) -> None:
        if path is None:
            return
        self.artifacts.append(str(path))
        if stats is not None:
            self.check(
                f"png_non_blank:{path.name}",
                stats.is_non_blank,
                f"{stats.width}x{stats.height} distinct_colors={stats.distinct_colors} "
                f"channel_spread={stats.channel_spread}",
            )


def _vec3_dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


def case_discovery(harness: CalibrLiveHarness, ctx: CaseContext) -> None:
    """RFC 0000 HTTP content negotiation, ETag/304, 0600 manifest, and zero-leak audit."""
    manifest_path = harness.manifest_latest_path
    ctx.step(f"Reading local manifest {manifest_path}")
    ctx.check("manifest_exists", manifest_path.is_file(), f"path={manifest_path}")

    if os.name == "posix":
        mode = stat.S_IMODE(manifest_path.stat().st_mode)
        ctx.check(
            "manifest_mode_0600",
            mode == 0o600,
            f"actual_mode={oct(mode)}, expected=0o600",
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    url = manifest.get("url")
    bootstrap_token = manifest.get("bootstrap_token")
    ctx.check_eq("manifest_protocol", manifest.get("protocol"), "axp")
    ctx.check_eq("manifest_protocol_version", manifest.get("protocol_version"), "1.0.0")
    supported = manifest.get("supported_versions", [])
    ctx.check(
        "manifest_supported_versions_v1_0",
        isinstance(supported, list) and "1.0.0" in supported,
        f"supported_versions={supported!r}",
    )
    ctx.check("manifest_url_present", isinstance(url, str) and url.startswith("http://"), f"url={url!r}")
    ctx.check(
        "manifest_bootstrap_token_present",
        isinstance(bootstrap_token, str) and len(bootstrap_token) >= 8,
        f"token_len={len(bootstrap_token) if isinstance(bootstrap_token, str) else 0}",
    )
    assert isinstance(url, str) and isinstance(bootstrap_token, str)

    forbidden_leaks = (
        bootstrap_token,
        "calibr.ui.action",
        "calibr.param.set",
        "calibr.doc.eval",
    )

    media_types = ("application/json", "text/markdown", "text/html")
    for accept in media_types:
        ctx.step(f"GET {url} Accept: {accept}")
        req = urllib.request.Request(url, headers={"Accept": accept}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                status = resp.status
                headers = resp.headers
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raise AssertionFailure(f"GET {url} Accept={accept} returned HTTP {exc.code}") from exc

        ctx.check_eq(f"http_200:{accept}", status, 200)
        content_type = headers.get("Content-Type", "")
        ctx.check(
            f"content_type:{accept}",
            accept in content_type.lower(),
            f"Content-Type={content_type!r}",
        )
        vary = headers.get("Vary", "")
        vary_tokens = [tok.strip().lower() for tok in vary.split(",")]
        ctx.check(
            f"vary_accept:{accept}",
            "accept" in vary_tokens,
            f"Vary={vary!r}",
        )
        etag = headers.get("ETag", "")
        ctx.check(f"etag_present:{accept}", bool(etag.strip()), f"ETag={etag!r}")

        for secret in forbidden_leaks:
            label = "bootstrap_token" if secret == bootstrap_token else secret
            ctx.check(
                f"no_leak:{accept}:{label}",
                secret not in body,
                f"L0 response body leaked {label!r}",
            )

        if accept == "application/json":
            doc = json.loads(body)
            endpoints = doc.get("endpoints", {})
            ctx.check_eq("l0_json_protocol", doc.get("protocol"), "axp")
            ctx.check_eq("l0_json_protocol_version", doc.get("protocol_version"), "1.0.0")
            doc_supported = doc.get("supported_versions", [])
            ctx.check(
                "l0_json_supported_versions_v1_0",
                isinstance(doc_supported, list) and "1.0.0" in doc_supported,
                f"supported_versions={doc_supported!r}",
            )
            ctx.check_eq("l0_json_title", doc.get("title"), "Calibr Studio")
            ctx.check_eq("l0_json_endpoints_rpc", endpoints.get("rpc"), "/")
            ctx.check_eq(
                "l0_json_endpoints_state_subscribe",
                endpoints.get("state_subscribe"),
                "/state/subscribe",
            )

        # Conditional GET with If-None-Match must yield 304 Not Modified
        req_304 = urllib.request.Request(
            url,
            headers={"Accept": accept, "If-None-Match": etag},
            method="GET",
        )
        got_status: int | None = None
        try:
            with urllib.request.urlopen(req_304, timeout=10.0) as resp_304:
                got_status = resp_304.status
        except urllib.error.HTTPError as exc:
            got_status = exc.code
        ctx.check_eq(f"if_none_match_304:{accept}", got_status, 304)

    ctx.metrics["negotiated_types"] = list(media_types)
    ctx.metrics["endpoint_url"] = url


def case_sse(harness: CalibrLiveHarness, ctx: CaseContext) -> None:
    """Live `GET /state/subscribe` SSE streaming via `calibr-cu watch`."""
    ctx.step("Spawning `calibr-cu watch --prefix state://studio/`")
    watcher = subprocess.Popen(
        [str(harness.cu_bin), "watch", "--prefix", "state://studio/"],
        env=harness.child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        bufsize=0,
    )
    events: list[dict[str, Any]] = []
    try:
        # Give watcher a brief moment to open the SSE subscription
        time.sleep(0.35)
        if watcher.poll() is not None:
            stderr = watcher.stderr.read().decode("utf-8", errors="replace") if watcher.stderr else ""
            raise AssertionFailure(
                f"calibr-cu watch exited immediately with code {watcher.returncode}: {stderr.strip()}"
            )

        ctx.step("Dispatching workspace inspect -> part mutations")
        r1 = harness.action(["--workspace", "inspect"])
        ctx.check("sse_action_inspect_ok", r1.get("ok") is True, f"result={r1!r}")
        r2 = harness.action(["--workspace", "part"])
        ctx.check("sse_action_part_ok", r2.get("ok") is True, f"result={r2!r}")

        assert watcher.stdout is not None
        fd = watcher.stdout.fileno()
        deadline = time.monotonic() + 5.0
        matched_studio_state = False
        buf = bytearray()

        while time.monotonic() < deadline and not matched_studio_state:
            remaining = max(0.05, deadline - time.monotonic())
            ready, _, _ = select.select([fd], [], [], min(0.25, remaining))
            if ready:
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                buf.extend(chunk)
                while b"\n" in buf:
                    raw_line, _, rest = buf.partition(b"\n")
                    buf = bytearray(rest)
                    stripped = raw_line.decode("utf-8", errors="replace").strip()
                    if not stripped:
                        continue
                    try:
                        evt = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        raise AssertionFailure(
                            f"invalid NDJSON from calibr-cu watch: {exc} ({stripped!r})"
                        ) from exc
                    events.append(evt)
                    if (
                        isinstance(evt, dict)
                        and evt.get("uri") == "state://studio/state"
                        and isinstance(evt.get("seq"), int)
                        and isinstance(evt.get("revision"), int)
                    ):
                        matched_studio_state = True
                        break
            elif watcher.poll() is not None:
                break

        ctx.check(
            "sse_received_studio_state_event",
            matched_studio_state,
            f"received {len(events)} event(s); sample={events[:3]!r}",
        )
        ctx.metrics["events_received"] = len(events)
    finally:
        _terminate_proc(watcher, timeout_s=2.0)
        if watcher.stdout is not None:
            watcher.stdout.close()
        if watcher.stderr is not None:
            watcher.stderr.close()


def case_smoke(harness: CalibrLiveHarness, ctx: CaseContext) -> None:
    """Fast end-to-end single modeling journey: discover -> sketch -> extrude -> fillet -> undo/redo."""
    # 1. Discover
    ctx.step("1/7 Verifying `calibr-cu discover`")
    disc = harness.run_cu(["discover"])
    endpoints = disc.get("endpoints", {})
    ctx.check_eq("discover_protocol", disc.get("protocol"), "axp")
    ctx.check_eq("discover_protocol_version", disc.get("protocol_version"), "1.0.0")
    disc_supported = disc.get("supported_versions", [])
    ctx.check(
        "discover_supported_versions_v1_0",
        isinstance(disc_supported, list) and "1.0.0" in disc_supported,
        f"supported_versions={disc_supported!r}",
    )
    ctx.check_eq("discover_title", disc.get("title"), "Calibr Studio")
    ctx.check_eq("discover_endpoints_rpc", endpoints.get("rpc"), "/")
    ctx.check_eq("discover_endpoints_state_subscribe", endpoints.get("state_subscribe"), "/state/subscribe")

    # 2. Presence
    ctx.step("2/7 Verifying `calibr-cu presence`")
    pres = harness.run_cu(["presence"])
    ctx.check_eq("presence_actor_idle", pres.get("actor"), "idle")
    ctx.check_eq("presence_not_busy", pres.get("busy"), False)

    # 3. Blank startup state + screenshot
    ctx.step("3/7 Verifying blank startup state + capturing smoke_01_startup.png")
    st = harness.run_cu(["state"])
    av = st.get("active_view", {})
    ctx.check_eq("startup_doc_title", st.get("doc_title"), "untitled.calibr")
    ctx.check_eq("startup_body_count", st.get("body_count"), 0)
    ctx.check_eq("startup_projection", av.get("projection"), "Perspective")
    ctx.check_eq("startup_view_label", av.get("view_label"), "Isometric")

    png_01, stats_01 = harness.capture_screenshot("smoke_01_startup.png")
    ctx.record_artifact(png_01, stats_01)

    # 4. New sketch -> rect [0,0]..[60,40] -> circle [30,20] r=8 -> Line tool (no canned segment)
    ctx.step("4/7 Creating sketch rect + circle + entering Line tool")
    r_new = harness.action(["--new", "sketch"])
    ctx.check("new_sketch_ok", r_new.get("ok") is True, f"result={r_new!r}")

    r_rect = harness.action_json(
        {"action": "sketch_draw_rect", "min": [0.0, 0.0], "max": [60.0, 40.0]}
    )
    ctx.check("sketch_rect_ok", r_rect.get("ok") is True, f"result={r_rect!r}")

    r_circle = harness.action_json(
        {"action": "sketch_draw_circle", "center": [30.0, 20.0], "radius": 8.0}
    )
    ctx.check("sketch_circle_ok", r_circle.get("ok") is True, f"result={r_circle!r}")
    dof_before_line = (
        (r_circle.get("state") or {}).get("active_view", {}).get("active_sketch_dof")
    )

    r_line = harness.action(["--tool", "Line"])
    ctx.check("tool_line_ok", r_line.get("ok") is True, f"result={r_line!r}")
    dof_after_line = (
        (r_line.get("state") or {}).get("active_view", {}).get("active_sketch_dof")
    )
    toast_line = r_line.get("toast") or ""
    ctx.check_eq("sketch_dof_is_15", dof_after_line, 15)
    ctx.check_eq("tool_line_no_canned_segment_dof_unchanged", dof_after_line, dof_before_line)
    ctx.check(
        "tool_line_toast_mentions_line_tool",
        "Line tool" in toast_line,
        f"toast={toast_line!r}",
    )

    png_02, stats_02 = harness.capture_screenshot("smoke_02_sketch.png")
    ctx.record_artifact(png_02, stats_02)
    if png_01 is not None and png_02 is not None:
        diff_1_2 = png_diff_fraction(png_01, png_02)
        ctx.metrics["diff_startup_to_sketch"] = round(diff_1_2, 4)
        ctx.check(
            "pixel_diff_startup_vs_sketch",
            diff_1_2 > 0.005,
            f"diff_fraction={diff_1_2:.4f}, expected > 0.005",
        )

    # 5. Switch to Part -> Extrude -> Apply
    ctx.step("5/7 Extruding sketch in Part workspace")
    r_part = harness.action(["--workspace", "part"])
    ctx.check("workspace_part_ok", r_part.get("ok") is True, f"result={r_part!r}")

    r_ext_open = harness.action(["--feature", "extrude"])
    ctx.check("extrude_open_ok", r_ext_open.get("ok") is True, f"result={r_ext_open!r}")
    open_panel = (r_ext_open.get("state") or {}).get("active_view", {}).get("open_panel")
    ctx.check_eq("extrude_open_panel", open_panel, "FeatureBuilder:Extrude Boss")

    r_ext_apply = harness.action(["--feature-apply"])
    ctx.check("extrude_apply_ok", r_ext_apply.get("ok") is True, f"result={r_ext_apply!r}")
    ext_state = r_ext_apply.get("state") or {}
    ext_av = ext_state.get("active_view", {})
    ctx.check_eq("extrude_body_count", ext_state.get("body_count"), 1)
    ctx.check_eq("extrude_view_label", ext_av.get("view_label"), "Isometric")
    ctx.check_eq("extrude_projection", ext_av.get("projection"), "Perspective")

    png_03, stats_03 = harness.capture_screenshot("smoke_03_extruded.png")
    ctx.record_artifact(png_03, stats_03)
    if png_02 is not None and png_03 is not None:
        diff_2_3 = png_diff_fraction(png_02, png_03)
        ctx.metrics["diff_sketch_to_extruded"] = round(diff_2_3, 4)
        ctx.check(
            "pixel_diff_sketch_vs_extruded",
            diff_2_3 > 0.005,
            f"diff_fraction={diff_2_3:.4f}, expected > 0.005",
        )

    # 6. Fillet -> Apply
    ctx.step("6/7 Applying Fillet feature")
    r_fil_open = harness.action(["--feature", "fillet"])
    ctx.check("fillet_open_ok", r_fil_open.get("ok") is True, f"result={r_fil_open!r}")

    r_fil_apply = harness.action(["--feature-apply"])
    ctx.check("fillet_apply_ok", r_fil_apply.get("ok") is True, f"result={r_fil_apply!r}")
    fil_data = r_fil_apply.get("data") or {}
    ctx.check_eq("fillet_feature_count", fil_data.get("feature_count"), 2)
    fil_text = f"{r_fil_apply.get('summary') or ''} {r_fil_apply.get('toast') or ''}".lower()
    ctx.check(
        "fillet_zero_smooth_tangent_error",
        ("smooth" not in fil_text) and ("tangent" not in fil_text) and ("error" not in fil_text),
        f"summary={r_fil_apply.get('summary')!r}, toast={r_fil_apply.get('toast')!r}",
    )

    png_04, stats_04 = harness.capture_screenshot("smoke_04_filleted.png")
    ctx.record_artifact(png_04, stats_04)

    # 7. Undo -> Redo
    ctx.step("7/7 Verifying Undo -> Redo revision progression")
    rev_before = (r_fil_apply.get("state") or {}).get("revision", 0)
    r_undo = harness.action(["--undo"])
    ctx.check("undo_ok", r_undo.get("ok") is True, f"result={r_undo!r}")
    ctx.check_eq("undo_performed", (r_undo.get("data") or {}).get("undone"), True)
    rev_after_undo = (r_undo.get("state") or {}).get("revision", 0)
    ctx.check(
        "undo_revision_advanced",
        rev_after_undo > rev_before,
        f"rev_before={rev_before}, rev_after_undo={rev_after_undo}",
    )

    r_redo = harness.action(["--redo"])
    ctx.check("redo_ok", r_redo.get("ok") is True, f"result={r_redo!r}")
    ctx.check_eq("redo_performed", (r_redo.get("data") or {}).get("redone"), True)
    redo_state = r_redo.get("state") or {}
    rev_after_redo = redo_state.get("revision", 0)
    ctx.check(
        "redo_revision_advanced",
        rev_after_redo > rev_after_undo,
        f"rev_after_undo={rev_after_undo}, rev_after_redo={rev_after_redo}",
    )
    ctx.check_eq("redo_body_count", redo_state.get("body_count"), 1)
    ctx.metrics["final_revision"] = rev_after_redo


def case_templates(harness: CalibrLiveHarness, ctx: CaseContext) -> None:
    """Verify all 6 Start Hub blank templates initialize cleanly with 0 bodies."""
    for template_slug, doc_new_ws, expected_title in START_HUB_TEMPLATES:
        ctx.step(f"Creating blank template '{template_slug}' (--new {doc_new_ws})")
        res = harness.action(["--new", doc_new_ws])
        st = res.get("state") or {}
        ctx.check(f"template_{template_slug}_ok", res.get("ok") is True, f"result={res!r}")
        ctx.check_eq(f"template_{template_slug}_body_count", st.get("body_count"), 0)
        ctx.check_eq(f"template_{template_slug}_doc_title", st.get("doc_title"), expected_title)
    ctx.metrics["templates_verified"] = len(START_HUB_TEMPLATES)


def case_samples(harness: CalibrLiveHarness, ctx: CaseContext) -> None:
    """Load all 5 curated Start Hub samples, verify bodies & camera, and capture PNGs."""
    for sample_id in CURATED_SAMPLES:
        ctx.step(f"Loading sample '{sample_id}'")
        res = harness.action(["--sample", sample_id])
        st = res.get("state") or {}
        av = st.get("active_view", {})
        body_count = st.get("body_count", 0)

        ctx.check(f"sample_{sample_id}_ok", res.get("ok") is True, f"result={res!r}")
        ctx.check(
            f"sample_{sample_id}_body_count_ge_1",
            isinstance(body_count, int) and body_count >= 1,
            f"body_count={body_count!r}",
        )
        ctx.check_eq(f"sample_{sample_id}_projection", av.get("projection"), "Perspective")
        ctx.check_eq(f"sample_{sample_id}_view_label", av.get("view_label"), "Isometric")

        png_path, stats = harness.capture_screenshot(f"sample_{sample_id}.png")
        ctx.record_artifact(png_path, stats)
    ctx.metrics["samples_verified"] = len(CURATED_SAMPLES)


def case_workspaces_and_profiles(harness: CalibrLiveHarness, ctx: CaseContext) -> None:
    """Audit all 9 workspaces (and their Row 2 tools), Viz+Sketch precedence, and 6 Part profiles."""
    workspace_fixtures: dict[str, str] = {
        "sheetmetal": "sheet-metal-u-bracket",
        "sim": "fea-l-bracket",
    }
    invoked_tools_count = 0

    # 1. Switch through all 9 workspaces, verify ui-tree workspace.<slug> + tool.*, and invoke every non-file-modal Row 2 tool
    for ws_arg, ws_label, ws_ui_id in WORKSPACES:
        fixture_sample = workspace_fixtures.get(ws_arg, "mounting-bracket")
        ctx.step(f"Auditing workspace '{ws_label}' (fixture={fixture_sample})")
        r_fix = harness.action(["--sample", fixture_sample])
        ctx.check(f"ws_{ws_arg}_fixture_ok", r_fix.get("ok") is True, f"result={r_fix!r}")
        r_ws = harness.action(["--workspace", ws_arg])
        ctx.check(f"ws_{ws_arg}_ok", r_ws.get("ok") is True, f"result={r_ws!r}")
        actual_ws = (r_ws.get("state") or {}).get("active_view", {}).get("workspace")
        ctx.check_eq(f"ws_{ws_arg}_active", actual_ws, ws_label)

        tree = harness.run_cu(["ui-tree"])
        elements = tree.get("elements", [])
        elem_by_id = {e.get("id"): e for e in elements if isinstance(e, dict)}

        ws_elem = elem_by_id.get(ws_ui_id)
        ctx.check(
            f"ws_{ws_arg}_tab_visible",
            isinstance(ws_elem, dict) and ws_elem.get("visible") is True and ws_elem.get("enabled") is True,
            f"element={ws_elem!r}",
        )
        visible_tools = [
            e["id"]
            for e in elements
            if isinstance(e, dict)
            and isinstance(e.get("id"), str)
            and e["id"].startswith("tool.")
            and e.get("visible") is True
        ]
        ctx.check(
            f"ws_{ws_arg}_has_tools",
            len(visible_tools) >= 1,
            f"visible_tools={visible_tools!r}",
        )

        # Invoke every visible non-file-modal Row 2 tool on non-Part workspaces (Part is covered across all 6 profiles below)
        if ws_arg != "part":
            if ws_arg == "sketch":
                # Seed two overlapping closed profiles so Region Union/Cut/Intersect, Trim, Extend, Offset, Fillet, Constraint, and Dimension operate on live geometry.
                harness.action_json({"action": "sketch_draw_rect", "min": [0.0, 0.0], "max": [24.0, 20.0]})
                harness.action_json({"action": "sketch_draw_rect", "min": [12.0, 6.0], "max": [36.0, 26.0]})
            for tool_id in visible_tools:
                if tool_id in FILE_MODAL_TOOL_SLUGS:
                    continue
                label = TOOL_SLUG_TO_LABEL.get(tool_id)
                ctx.check(
                    f"ws_{ws_arg}_known_slug:{tool_id}",
                    label is not None,
                    f"unmapped ui-tree tool id {tool_id!r}",
                )
                assert label is not None
                r_tool = harness.action(["--tool", label])
                ctx.check(
                    f"ws_{ws_arg}_tool:{label}",
                    r_tool.get("ok") is True,
                    f"result={r_tool!r}",
                )
                invoked_tools_count += 1
                r_close = harness.action_json({"action": "inspector_close"})
                ctx.check(
                    f"ws_{ws_arg}_inspector_close_after:{label}",
                    r_close.get("ok") is True,
                    f"result={r_close!r}",
                )

    # 2. ProfileSet("viz") + WorkspaceSet("sketch") -> tool.line visible (Sketch takes precedence!)
    ctx.step("Testing Viz profile + Sketch workspace precedence")
    r_viz = harness.action(["--profile", "viz"])
    ctx.check("viz_profile_ok", r_viz.get("ok") is True, f"result={r_viz!r}")
    r_sk = harness.action(["--workspace", "sketch"])
    ctx.check("viz_then_sketch_ws_ok", r_sk.get("ok") is True, f"result={r_sk!r}")
    sk_tree = harness.run_cu(["ui-tree"])
    sk_tool_ids = {
        e.get("id")
        for e in sk_tree.get("elements", [])
        if isinstance(e, dict) and e.get("visible") is True
    }
    ctx.check(
        "viz_sketch_precedence_tool_line_visible",
        "tool.line" in sk_tool_ids,
        f"visible_tool_ids={sorted(t for t in sk_tool_ids if isinstance(t, str) and t.startswith('tool.'))!r}",
    )

    # 3. All 6 profiles on Part + dynamic Row 2 non-file-modal toolbar audit
    for profile_arg, marker_tool_id, fixture_sample in PROFILES_ON_PART:
        ctx.step(f"Auditing Part profile '{profile_arg}' (fixture={fixture_sample})")
        harness.action(["--sample", fixture_sample])
        r_ws_part = harness.action(["--workspace", "part"])
        ctx.check(f"profile_{profile_arg}_part_ws_ok", r_ws_part.get("ok") is True, f"result={r_ws_part!r}")

        r_prof = harness.action(["--profile", profile_arg])
        ctx.check(f"profile_{profile_arg}_set_ok", r_prof.get("ok") is True, f"result={r_prof!r}")

        tree = harness.run_cu(["ui-tree"])
        visible_tool_ids = [
            e["id"]
            for e in tree.get("elements", [])
            if isinstance(e, dict)
            and isinstance(e.get("id"), str)
            and e["id"].startswith("tool.")
            and e.get("visible") is True
        ]
        ctx.check(
            f"profile_{profile_arg}_marker_visible",
            marker_tool_id in visible_tool_ids,
            f"expected={marker_tool_id!r}, visible={visible_tool_ids!r}",
        )

        for tool_id in visible_tool_ids:
            if tool_id in FILE_MODAL_TOOL_SLUGS:
                continue
            label = TOOL_SLUG_TO_LABEL.get(tool_id)
            ctx.check(
                f"profile_{profile_arg}_known_slug:{tool_id}",
                label is not None,
                f"unmapped ui-tree tool id {tool_id!r}",
            )
            assert label is not None
            r_tool = harness.action(["--tool", label])
            ctx.check(
                f"profile_{profile_arg}_tool:{label}",
                r_tool.get("ok") is True,
                f"result={r_tool!r}",
            )
            invoked_tools_count += 1
            r_close = harness.action_json({"action": "inspector_close"})
            ctx.check(
                f"profile_{profile_arg}_inspector_close_after:{label}",
                r_close.get("ok") is True,
                f"result={r_close!r}",
            )

    # Restore default MCAD profile on Part
    harness.action(["--profile", "mcad"])
    harness.action(["--workspace", "part"])
    ctx.metrics["workspaces_verified"] = len(WORKSPACES)
    ctx.metrics["profiles_verified"] = len(PROFILES_ON_PART)
    ctx.metrics["row2_tools_invoked"] = invoked_tools_count


def case_x11_interaction(harness: CalibrLiveHarness, ctx: CaseContext) -> None:
    """Real OS X11 pointer clicks (`workspace.drawing`/`workspace.part`) and camera orbit/pan."""
    ctx.check(
        "xdotool_available",
        shutil.which("xdotool") is not None,
        "xdotool not found in PATH",
    )

    ctx.step("Loading mounting-bracket in Part workspace")
    r_sample = harness.action(["--sample", "mounting-bracket"])
    ctx.check("x11_sample_ok", r_sample.get("ok") is True, f"result={r_sample!r}")
    r_part = harness.action(["--workspace", "part"])
    ctx.check("x11_part_ws_ok", r_part.get("ok") is True, f"result={r_part!r}")

    png_part, stats_part = harness.capture_screenshot("x11_part.png")
    ctx.record_artifact(png_part, stats_part)

    # 1. Click workspace.drawing via real X11 mouse movement & button 1 click
    ctx.step("Clicking `workspace.drawing` via X11 (`calibr-cu click`)")
    r_click_draw = harness.run_cu(["click", "--force", "workspace.drawing"])
    ctx.check("click_workspace_drawing_ok", r_click_draw.get("ok") is True, f"result={r_click_draw!r}")

    draw_state: dict[str, Any] = {}
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        draw_state = harness.run_cu(["state"])
        if draw_state.get("active_view", {}).get("workspace") == "Drawing":
            break
        time.sleep(0.15)

    draw_av = draw_state.get("active_view", {})
    ctx.check_eq("x11_workspace_is_drawing", draw_av.get("workspace"), "Drawing")
    ctx.check(
        "x11_active_drawing_sheet_set",
        bool(draw_av.get("active_drawing_sheet")),
        f"active_drawing_sheet={draw_av.get('active_drawing_sheet')!r}",
    )

    png_draw, stats_draw = harness.capture_screenshot("x11_drawing.png")
    ctx.record_artifact(png_draw, stats_draw)
    if png_part is not None and png_draw is not None:
        diff_part_draw = png_diff_fraction(png_part, png_draw)
        ctx.metrics["diff_part_to_drawing"] = round(diff_part_draw, 4)
        ctx.check(
            "pixel_diff_part_vs_drawing",
            diff_part_draw > 0.005,
            f"diff_fraction={diff_part_draw:.4f}, expected > 0.005",
        )

    # 2. Click workspace.part via X11
    ctx.step("Clicking `workspace.part` via X11 (`calibr-cu click`)")
    r_click_part = harness.run_cu(["click", "--force", "workspace.part"])
    ctx.check("click_workspace_part_ok", r_click_part.get("ok") is True, f"result={r_click_part!r}")

    part_state: dict[str, Any] = {}
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        part_state = harness.run_cu(["state"])
        if part_state.get("active_view", {}).get("workspace") == "Modeling":
            break
        time.sleep(0.15)
    ctx.check_eq("x11_returned_to_part", part_state.get("active_view", {}).get("workspace"), "Modeling")

    # 3. Orbit & Pan camera via real X11 drags and verify eye_mm moves
    eye_initial = list(part_state.get("active_view", {}).get("eye_mm", [0.0, 0.0, 0.0]))
    ctx.step(f"Orbiting 3D camera (initial eye_mm={[round(v, 2) for v in eye_initial]})")
    r_orbit = harness.run_cu(["orbit", "--force", "--dx", "70", "--dy", "35"])
    ctx.check("x11_orbit_ok", r_orbit.get("ok") is True, f"result={r_orbit!r}")

    eye_after_orbit = eye_initial
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        st_orb = harness.run_cu(["state"])
        eye_after_orbit = list(st_orb.get("active_view", {}).get("eye_mm", eye_initial))
        if _vec3_dist(eye_initial, eye_after_orbit) > 1e-3:
            break
        time.sleep(0.1)

    orbit_delta = _vec3_dist(eye_initial, eye_after_orbit)
    ctx.metrics["orbit_eye_delta_mm"] = round(orbit_delta, 3)
    ctx.check(
        "x11_orbit_changed_eye_mm",
        orbit_delta > 1e-3,
        f"eye_before={eye_initial!r}, eye_after={eye_after_orbit!r}, delta={orbit_delta:.4f}",
    )

    ctx.step("Panning 3D camera")
    r_pan = harness.run_cu(["pan", "--force", "--dx", "30", "--dy", "20"])
    ctx.check("x11_pan_ok", r_pan.get("ok") is True, f"result={r_pan!r}")

    eye_after_pan = eye_after_orbit
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        st_pan = harness.run_cu(["state"])
        eye_after_pan = list(st_pan.get("active_view", {}).get("eye_mm", eye_after_orbit))
        if _vec3_dist(eye_after_orbit, eye_after_pan) > 1e-3:
            break
        time.sleep(0.1)

    pan_delta = _vec3_dist(eye_after_orbit, eye_after_pan)
    ctx.metrics["pan_eye_delta_mm"] = round(pan_delta, 3)
    ctx.check(
        "x11_pan_changed_eye_mm",
        pan_delta > 1e-3,
        f"eye_before={eye_after_orbit!r}, eye_after={eye_after_pan!r}, delta={pan_delta:.4f}",
    )
    # 4. Real X11 click-click interactive Line drawing on blank Sketch canvas
    ctx.step("Drawing a 2D line via two real X11 mouse clicks on blank Sketch canvas")
    r_sk_new = harness.action(["--force", "--new", "sketch"])
    ctx.check("x11_sketch_new_ok", r_sk_new.get("ok") is True, f"result={r_sk_new!r}")
    r_line_tool = harness.action(["--force", "--tool", "Line"])
    ctx.check("x11_sketch_line_tool_ok", r_line_tool.get("ok") is True, f"result={r_line_tool!r}")

    sk_tree = harness.run_cu(["ui-tree"])
    center = sk_tree.get("safe_open_center", [harness.width // 2, harness.height // 2])
    cx, cy = int(center[0]), int(center[1])
    p1 = (cx - 90, cy)
    p2 = (cx + 90, cy)
    for idx, (px, py) in enumerate((p1, p2), start=1):
        proc = subprocess.run(
            ["xdotool", "mousemove", "--sync", str(px), str(py), "click", "1"],
            env=harness.child_env(),
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        ctx.check(
            f"x11_sketch_click_{idx}_ok",
            proc.returncode == 0,
            f"exit={proc.returncode}, stderr={proc.stderr.strip()!r}",
        )
        time.sleep(0.2)

    sk_after: dict[str, Any] = {}
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        sk_after = harness.run_cu(["state"])
        dof = sk_after.get("active_view", {}).get("active_sketch_dof")
        if isinstance(dof, int) and dof > 0:
            break
        time.sleep(0.15)

    sk_dof = sk_after.get("active_view", {}).get("active_sketch_dof")
    ctx.metrics["x11_sketch_dof_after_clicks"] = sk_dof
    ctx.check(
        "x11_sketch_clicks_created_line",
        isinstance(sk_dof, int) and sk_dof > 0,
        f"active_sketch_dof={sk_dof!r}",
    )
    png_sk, stats_sk = harness.capture_screenshot("x11_sketch_drawn.png")
    ctx.record_artifact(png_sk, stats_sk)
    if stats_sk is not None:
        ctx.check(
            "x11_sketch_png_non_blank",
            stats_sk.is_non_blank,
            f"colors={stats_sk.distinct_colors}, spread={stats_sk.channel_spread}",
        )


def case_feature_builders(harness: CalibrLiveHarness, ctx: CaseContext) -> None:
    """Apply all 8 FeatureBuilder operations live (extrude, cut, revolve, hole, fillet, chamfer, shell, draft)."""
    def _make_clean_block(tag: str) -> None:
        r_new = harness.action(["--new", "sketch"])
        ctx.check(f"{tag}_new_sketch_ok", r_new.get("ok") is True, f"result={r_new!r}")
        r_rect = harness.action_json({"action": "sketch_draw_rect", "min": [0.0, 0.0], "max": [60.0, 40.0]})
        ctx.check(f"{tag}_rect_ok", r_rect.get("ok") is True, f"result={r_rect!r}")
        r_ws = harness.action(["--workspace", "part"])
        ctx.check(f"{tag}_part_ws_ok", r_ws.get("ok") is True, f"result={r_ws!r}")
        r_open = harness.action(["--feature", "extrude"])
        ctx.check(f"{tag}_extrude_open_ok", r_open.get("ok") is True, f"result={r_open!r}")
        r_param = harness.action_json({"action": "feature_builder_set_param", "key": "primary", "value": "20 mm"})
        ctx.check(f"{tag}_extrude_param_ok", r_param.get("ok") is True, f"result={r_param!r}")
        r_apply = harness.action(["--feature-apply"])
        ctx.check(f"{tag}_extrude_apply_ok", r_apply.get("ok") is True, f"result={r_apply!r}")

    # 1. Extrude (from blank sketch with inner circle) + Cut + Revolve + Hole + Fillet
    ctx.step("Applying Extrude, Cut, Revolve, and Hole builders")
    _make_clean_block("base")
    for kind in ("cut", "revolve", "hole"):
        r_open = harness.action(["--feature", kind])
        ctx.check(f"fb_{kind}_open_ok", r_open.get("ok") is True, f"result={r_open!r}")
        r_apply = harness.action(["--feature-apply"])
        ctx.check(f"fb_{kind}_apply_ok", r_apply.get("ok") is True, f"result={r_apply!r}")

    # 2. Fillet, Chamfer, Shell, and Draft each on a clean extruded solid
    for kind in ("fillet", "chamfer", "shell", "draft"):
        ctx.step(f"Applying {kind.title()} builder on clean block")
        _make_clean_block(kind)
        r_open = harness.action(["--feature", kind])
        ctx.check(f"fb_{kind}_open_ok", r_open.get("ok") is True, f"result={r_open!r}")
        r_apply = harness.action(["--feature-apply"])
        ctx.check(f"fb_{kind}_apply_ok", r_apply.get("ok") is True, f"result={r_apply!r}")

    ctx.metrics["builders_applied"] = 8


def case_chrome_sidebar_assistant_exports(harness: CalibrLiveHarness, ctx: CaseContext) -> None:
    """Exercise TopBar chrome, Sidebar, StatusBar, Overlays, real file Exports, Tutorials, and Assistant."""
    ctx.step("Loading mounting-bracket fixture")
    r_sample = harness.action(["--sample", "mounting-bracket"])
    ctx.check("unit1_sample_ok", r_sample.get("ok") is True, f"result={r_sample!r}")

    # 1. TopBar chrome: Theme toggle (+ visual PNG diff), Zen toggle, Config cycle, Palette execute
    ctx.step("Testing TopBar Theme toggle, Zen toggle, Config cycle, and Command Palette")
    png_theme_a, _ = harness.capture_screenshot("theme_before.png")
    r_theme1 = harness.action_json({"action": "theme_toggle"})
    ctx.check("theme_toggle_1_ok", r_theme1.get("ok") is True, f"result={r_theme1!r}")
    png_theme_b, stats_theme_b = harness.capture_screenshot("theme_after.png")
    ctx.record_artifact(png_theme_b, stats_theme_b)
    if png_theme_a is not None and png_theme_b is not None:
        diff_theme = png_diff_fraction(png_theme_a, png_theme_b)
        ctx.metrics["theme_toggle_diff"] = round(diff_theme, 4)
        ctx.check("theme_toggle_visual_change", diff_theme > 0.1, f"diff={diff_theme:.4f}")
    r_theme2 = harness.action_json({"action": "theme_toggle"})
    ctx.check("theme_toggle_restore_ok", r_theme2.get("ok") is True, f"result={r_theme2!r}")

    r_zen1 = harness.action_json({"action": "zen_toggle"})
    ctx.check("zen_toggle_on_ok", r_zen1.get("ok") is True, f"result={r_zen1!r}")
    r_zen2 = harness.action_json({"action": "zen_toggle"})
    ctx.check("zen_toggle_off_ok", r_zen2.get("ok") is True, f"result={r_zen2!r}")

    r_cfg = harness.action_json({"action": "config_cycle"})
    ctx.check("config_cycle_ok", r_cfg.get("ok") is True, f"result={r_cfg!r}")

    r_pal_open = harness.action_json({"action": "palette_toggle"})
    ctx.check("palette_toggle_open_ok", r_pal_open.get("ok") is True, f"result={r_pal_open!r}")
    r_pal_exec = harness.action_json({"action": "palette_execute", "label": "Extrude Boss"})
    ctx.check("palette_execute_ok", r_pal_exec.get("ok") is True, f"result={r_pal_exec!r}")
    harness.action_json({"action": "inspector_close"})

    # 2. Sidebar: select, rollback, expand, visibility, isolate, apply_config, Maker shape actions
    ctx.step("Testing Sidebar feature/body/config/Maker actions")
    harness.action(["--sample", "mounting-bracket"])
    for name, payload in (
        ("sidebar_select_feature", {"action": "sidebar_select_feature", "feature_id": 1}),
        ("sidebar_set_rollback", {"action": "sidebar_set_rollback", "feature_id": 1}),
        ("sidebar_clear_rollback", {"action": "sidebar_set_rollback", "feature_id": None}),
        ("sidebar_toggle_body_expanded", {"action": "sidebar_toggle_body_expanded", "body_id": 1}),
        ("sidebar_toggle_body_visibility_off", {"action": "sidebar_toggle_body_visibility", "body_id": 1}),
        ("sidebar_toggle_body_visibility_on", {"action": "sidebar_toggle_body_visibility", "body_id": 1}),
        ("sidebar_isolate_body", {"action": "sidebar_isolate_body", "body_id": 1}),
        ("sidebar_unisolate_body", {"action": "sidebar_isolate_body", "body_id": None}),
        ("sidebar_apply_config", {"action": "sidebar_apply_config", "name": "Production"}),
    ):
        res = harness.action_json(payload)
        ctx.check(f"{name}_ok", res.get("ok") is True, f"result={res!r}")

    for name, payload in (
        ("maker_append_box", {"action": "sidebar_append_maker_shape", "shape": "box"}),
        ("maker_append_cylinder", {"action": "sidebar_append_maker_shape", "shape": "cylinder"}),
        ("maker_toggle_hole", {"action": "sidebar_maker_toggle_hole"}),
        ("maker_drop_workplane", {"action": "sidebar_maker_drop_to_workplane"}),
        ("maker_align", {"action": "sidebar_maker_align"}),
        ("maker_group", {"action": "sidebar_maker_group"}),
    ):
        res = harness.action_json(payload)
        ctx.check(f"{name}_ok", res.get("ok") is True, f"result={res!r}")

    # 3. Status Bar: ui-tree positive rects + OSNAP / ORTHO / NavPreset toggles
    ctx.step("Testing StatusBar toggles and ui-tree rects")
    tree = harness.run_cu(["ui-tree"])
    elem_by_id = {e.get("id"): e for e in tree.get("elements", []) if isinstance(e, dict)}
    for sid in ("status.osnap", "status.ortho", "status.nav-preset"):
        el = elem_by_id.get(sid)
        rect = (el or {}).get("rect_physical") or [0, 0, 0, 0]
        ctx.check(
            f"ui_tree_{sid}_positive",
            isinstance(el, dict) and el.get("visible") is True and rect[2] > 0 and rect[3] > 0,
            f"element={el!r}",
        )
    for act in ("status_toggle_osnap", "status_toggle_ortho", "status_cycle_nav_preset"):
        res = harness.action_json({"action": act})
        ctx.check(f"{act}_ok", res.get("ok") is True, f"result={res!r}")

    # 4. Viewport Overlays: 2D> drafting commands + PaperSheet add/select
    ctx.step("Testing 2D> drafting commands and Drawing PaperSheet tabs")
    harness.action(["--new", "sketch"])
    for cmd in ("LINE 25", "CIRCLE 10", "DIM"):
        res = harness.action(["--drafting", cmd])
        ctx.check(f"drafting_{cmd.split()[0].lower()}_ok", res.get("ok") is True, f"result={res!r}")

    harness.action(["--sample", "mounting-bracket"])
    harness.action(["--workspace", "drawing"])
    r_add_sheet = harness.action_json({"action": "paper_sheet_add"})
    ctx.check("paper_sheet_add_ok", r_add_sheet.get("ok") is True, f"result={r_add_sheet!r}")
    r_sel_sheet = harness.action_json({"action": "paper_sheet_select", "index": 0})
    ctx.check("paper_sheet_select_ok", r_sel_sheet.get("ok") is True, f"result={r_sel_sheet!r}")

    # 5. Real File Exports: STEP, STL, 3MF, DXF
    ctx.step("Testing real STEP, STL, 3MF, and DXF file exports")
    export_dir = harness.out_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exported_count = 0
    for fmt, ext in (("STEP", "step"), ("STL", "stl"), ("3MF", "3mf"), ("DXF", "dxf")):
        out_file = export_dir / f"bracket.{ext}"
        if out_file.exists():
            out_file.unlink()
        res = harness.action_json({"action": "export_execute", "format": fmt, "path": str(out_file)})
        ctx.check(f"export_{ext}_ok", res.get("ok") is True, f"result={res!r}")
        bytes_written = int((res.get("data") or {}).get("bytes_written") or 0)
        ctx.check(
            f"export_{ext}_file_non_empty",
            out_file.is_file() and out_file.stat().st_size > 100 and bytes_written > 100,
            f"exists={out_file.is_file()}, bytes={bytes_written}",
        )
        exported_count += 1

    # 6. Start Hub Tutorials: open hub -> start -> advance -> dismiss
    ctx.step("Testing Start Hub tutorial flow")
    r_hub = harness.action(["--hub-open"])
    ctx.check("tutorial_hub_open_ok", r_hub.get("ok") is True, f"result={r_hub!r}")
    r_tstart = harness.action_json({"action": "tutorial_start", "tutorial_id": "sketch-extrude"})
    ctx.check("tutorial_start_ok", r_tstart.get("ok") is True, f"result={r_tstart!r}")
    r_tadv = harness.action_json({"action": "tutorial_advance"})
    ctx.check("tutorial_advance_ok", r_tadv.get("ok") is True, f"result={r_tadv!r}")
    r_tdism = harness.action_json({"action": "tutorial_dismiss"})
    ctx.check("tutorial_dismiss_ok", r_tdism.get("ok") is True, f"result={r_tdism!r}")

    # 7. Assistant Drawer: open, tabs, deterministic playbooks, patch discard, new thread, close
    ctx.step("Testing Assistant drawer tabs, built-in playbooks, and thread management")
    r_cop_open = harness.action_json({"action": "copilot_toggle"})
    ctx.check("assistant_open_ok", r_cop_open.get("ok") is True, f"result={r_cop_open!r}")
    for tab in ("playbooks", "settings", "chat"):
        r_tab = harness.action_json({"action": "assistant_set_tab", "tab": tab})
        ctx.check(f"assistant_tab_{tab}_ok", r_tab.get("ok") is True, f"result={r_tab!r}")

    playbooks_run = 0
    for pb in ("drawing_review", "sketch_tutor", "hygiene_audit", "tooling_review"):
        r_pb = harness.action_json({"action": "assistant_run_playbook", "playbook": pb})
        ctx.check(f"assistant_playbook_{pb}_ok", r_pb.get("ok") is True, f"result={r_pb!r}")
        report_text = (r_pb.get("data") or {}).get("playbook_report", "")
        ctx.check(f"assistant_playbook_{pb}_has_report", bool(report_text), f"report={report_text!r}")
        playbooks_run += 1

    r_disc = harness.action_json({"action": "assistant_discard_pending_patch"})
    ctx.check("assistant_discard_patch_ok", r_disc.get("ok") is True, f"result={r_disc!r}")
    r_new_t = harness.action_json({"action": "assistant_new_thread"})
    ctx.check("assistant_new_thread_ok", r_new_t.get("ok") is True, f"result={r_new_t!r}")
    r_cop_close = harness.action_json({"action": "copilot_toggle"})
    ctx.check("assistant_close_ok", r_cop_close.get("ok") is True, f"result={r_cop_close!r}")

    ctx.metrics["exports_verified"] = exported_count
    ctx.metrics["playbooks_verified"] = playbooks_run


def case_specialized_panels(harness: CalibrLiveHarness, ctx: CaseContext) -> None:
    """Exercise all specialized inspector panels live (DirectEdit, Mold, Explode, DesignStudy, Ergo, Print, Render, Sim, Surface)."""
    # 1. Mounting bracket: DirectEdit, Mold, Explode, DesignStudy, Ergo, PrintPreflight, RenderStudio
    ctx.step("Testing DirectEdit, Mold, Explode, DesignStudy, Ergo, PrintPreflight, and RenderStudio on mounting-bracket")
    harness.action(["--sample", "mounting-bracket"])
    harness.action(["--workspace", "part"])

    r_de_open = harness.action(["--tool", "Direct Edit"])
    ctx.check("direct_edit_open_ok", r_de_open.get("ok") is True, f"result={r_de_open!r}")
    r_de_apply = harness.action_json({"action": "direct_edit_apply"})
    ctx.check("direct_edit_apply_ok", r_de_apply.get("ok") is True, f"result={r_de_apply!r}")

    r_mold_dir = harness.action_json({"action": "mold_set_pull_dir", "dir": [1.0, 0.0, 0.0]})
    ctx.check("mold_pull_dir_ok", r_mold_dir.get("ok") is True, f"result={r_mold_dir!r}")
    r_mold_deg = harness.action_json({"action": "mold_set_min_draft_deg", "deg": 2.5})
    ctx.check("mold_min_draft_ok", r_mold_deg.get("ok") is True, f"result={r_mold_deg!r}")

    r_exp_auto = harness.action_json({"action": "explode_auto"})
    ctx.check("explode_auto_ok", r_exp_auto.get("ok") is True, f"result={r_exp_auto!r}")
    ctx.check_eq("explode_auto_pct", (r_exp_auto.get("data") or {}).get("exploded_pct"), 100.0)
    r_exp_half = harness.action_json({"action": "explode_set_factor", "factor": 0.5})
    ctx.check("explode_half_ok", r_exp_half.get("ok") is True, f"result={r_exp_half!r}")
    r_exp_col = harness.action_json({"action": "explode_collapse"})
    ctx.check("explode_collapse_ok", r_exp_col.get("ok") is True, f"result={r_exp_col!r}")
    ctx.check_eq("explode_collapse_pct", (r_exp_col.get("data") or {}).get("exploded_pct"), 0.0)

    r_ds_ref = harness.action_json({"action": "design_study_refresh"})
    ctx.check("design_study_refresh_ok", r_ds_ref.get("ok") is True, f"result={r_ds_ref!r}")
    r_ds_run = harness.action_json({"action": "design_study_run"}, timeout_s=60.0)
    ctx.check("design_study_run_ok", r_ds_run.get("ok") is True, f"result={r_ds_run!r}")
    ctx.check(
        "design_study_evals_positive",
        int((r_ds_run.get("data") or {}).get("eval_count") or 0) > 0,
        f"data={r_ds_run.get('data')!r}",
    )

    r_ergo_p = harness.action_json({"action": "ergo_set_posture", "posture": "seated"})
    ctx.check("ergo_set_posture_ok", r_ergo_p.get("ok") is True, f"result={r_ergo_p!r}")
    r_ergo_r = harness.action_json({"action": "ergo_recompute"})
    ctx.check("ergo_recompute_ok", r_ergo_r.get("ok") is True, f"result={r_ergo_r!r}")
    ctx.check(
        "ergo_has_rula_reba",
        (r_ergo_r.get("data") or {}).get("rula_score") is not None
        and (r_ergo_r.get("data") or {}).get("reba_score") is not None,
        f"data={r_ergo_r.get('data')!r}",
    )

    r_pp_r = harness.action_json({"action": "print_preflight_recompute"})
    ctx.check("print_preflight_recompute_ok", r_pp_r.get("ok") is True, f"result={r_pp_r!r}")
    r_pp_c = harness.action_json({"action": "print_preflight_clear_highlights"})
    ctx.check("print_preflight_clear_ok", r_pp_c.get("ok") is True, f"result={r_pp_c!r}")

    render_png = harness.out_dir / "render_studio_preview.png"
    if render_png.exists():
        render_png.unlink()
    r_rs_q = harness.action_json({"action": "render_studio_set_quality", "preset": "draft"})
    ctx.check("render_studio_quality_ok", r_rs_q.get("ok") is True, f"result={r_rs_q!r}")
    r_rs_run = harness.action_json(
        {"action": "render_studio_run", "output_path": str(render_png)},
        timeout_s=60.0,
    )
    ctx.check("render_studio_run_ok", r_rs_run.get("ok") is True, f"result={r_rs_run!r}")
    ctx.check("render_studio_png_exists", render_png.is_file() and render_png.stat().st_size > 100, f"path={render_png}")
    if render_png.is_file():
        rs_stats = png_stats(render_png)
        ctx.record_artifact(render_png, rs_stats)
        ctx.check(
            "render_studio_png_non_blank",
            rs_stats.is_non_blank,
            f"colors={rs_stats.distinct_colors}, spread={rs_stats.channel_spread}",
        )
    harness.action_json({"action": "inspector_close"})

    # 2. FEA L-Bracket: SimApplyMaterial, SimGenerateMesh, SimRunFea
    ctx.step("Testing SimSetup material, mesh, and live FEA solve on fea-l-bracket")
    harness.action(["--sample", "fea-l-bracket"])
    harness.action(["--workspace", "sim"])
    r_mat = harness.action_json({"action": "sim_apply_material", "slug": "steel_1045"})
    ctx.check("sim_apply_material_ok", r_mat.get("ok") is True, f"result={r_mat!r}")
    r_mesh = harness.action_json({"action": "sim_generate_mesh"})
    ctx.check("sim_generate_mesh_ok", r_mesh.get("ok") is True, f"result={r_mesh!r}")
    r_fea = harness.action_json({"action": "sim_run_fea"}, timeout_s=60.0)
    ctx.check("sim_run_fea_ok", r_fea.get("ok") is True, f"result={r_fea!r}")
    vm_mpa = float((r_fea.get("data") or {}).get("von_mises_mpa") or 0.0)
    ctx.metrics["fea_von_mises_mpa"] = round(vm_mpa, 3)
    ctx.check("sim_run_fea_positive_stress", vm_mpa > 0.0, f"von_mises_mpa={vm_mpa}")

    # 3. Surface Knit & Thicken on Loft Surface
    ctx.step("Testing SurfaceKnitApply and SurfaceThickenApply on Loft Surface")
    harness.action(["--sample", "mounting-bracket"])
    harness.action(["--workspace", "surface"])
    harness.action(["--tool", "Loft Surface"])
    r_knit = harness.action_json({"action": "surface_knit_apply", "tolerance_mm": 0.05})
    ctx.check("surface_knit_apply_ok", r_knit.get("ok") is True, f"result={r_knit!r}")
    harness.action(["--tool", "Loft Surface"])
    r_thick = harness.action_json({"action": "surface_thicken_apply", "thickness_mm": 2.0})
    ctx.check("surface_thicken_apply_ok", r_thick.get("ok") is True, f"result={r_thick!r}")
    harness.action_json({"action": "inspector_close"})
    ctx.metrics["panels_verified"] = 9


CASE_REGISTRY: dict[str, Callable[[CalibrLiveHarness, CaseContext], None]] = {
    "discovery": case_discovery,
    "sse": case_sse,
    "smoke": case_smoke,
    "templates": case_templates,
    "samples": case_samples,
    "workspaces_and_profiles": case_workspaces_and_profiles,
    "feature_builders": case_feature_builders,
    "chrome_sidebar_assistant_exports": case_chrome_sidebar_assistant_exports,
    "specialized_panels": case_specialized_panels,
    "x11_interaction": case_x11_interaction,
}


# ---------------------------------------------------------------------------
# CLI & reporting
# ---------------------------------------------------------------------------


def _parse_display(raw: str) -> int:
    cleaned = raw.strip().lstrip(":")
    try:
        val = int(cleaned)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid display number: {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"display number must be >= 0: {val}")
    return val


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Live headless E2E test runner for Calibr Studio over AXP 0.2.0-beta.1.",
    )

    mode = parser.add_argument_group("test selection (default: --smoke)")
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Run only the fast single-journey smoke test (default when no mode is specified).",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help=f"Run all {len(ALL_CASES)} test cases: {', '.join(ALL_CASES)}.",
    )
    mode.add_argument(
        "--case",
        dest="cases",
        action="append",
        choices=ALL_CASES,
        metavar="NAME",
        help=f"Run specific named test case(s) (repeatable). Choices: {', '.join(ALL_CASES)}.",
    )

    parser.add_argument(
        "--app-bin",
        type=Path,
        default=None,
        help="Path to calibr-app binary (default: auto-detect target/debug then target/release).",
    )
    parser.add_argument(
        "--cu-bin",
        type=Path,
        default=None,
        help="Path to calibr-cu binary (default: auto-detect target/debug then target/release).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "tmp-artifacts" / "live-e2e",
        help="Directory for screenshots, calibr-app.log, and report.json.",
    )
    parser.add_argument(
        "--display",
        type=_parse_display,
        default=None,
        help="Explicit Xvfb display number (e.g. 99 or :99); default auto-scans :90..:199.",
    )
    parser.add_argument("--width", type=int, default=1440, help="Xvfb screen width (default: 1440).")
    parser.add_argument("--height", type=int, default=900, help="Xvfb screen height (default: 900).")
    parser.add_argument(
        "--settle-s",
        type=float,
        default=0.45,
        help="Seconds to settle after an action before capturing a screenshot (default: 0.45).",
    )
    parser.add_argument(
        "--keep-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep captured PNG artifacts on disk (default: true; pass --no-keep-artifacts to remove).",
    )
    parser.add_argument(
        "--no-screenshots",
        action="store_true",
        help="Skip PNG screenshot capture and pixel assertions.",
    )
    parser.add_argument(
        "--startup-timeout-s",
        type=float,
        default=20.0,
        help="Maximum seconds to wait for calibr-app AXP endpoint discovery (default: 20.0).",
    )

    args = parser.parse_args(argv)
    selected_modes = sum([bool(args.smoke), bool(args.full), bool(args.cases)])
    if selected_modes > 1:
        parser.error("--smoke, --full, and --case are mutually exclusive")
    if args.full:
        args.selected_cases = list(ALL_CASES)
    elif args.cases:
        # Preserve order while deduplicating
        args.selected_cases = list(dict.fromkeys(args.cases))
    else:
        args.selected_cases = ["smoke"]
    args.repo_root = repo_root
    return args


def _print_summary_table(results: list[CaseResult], total_duration_s: float, report_path: Path) -> None:
    """Print a clean ASCII summary table of all executed cases."""
    print("\n" + "=" * 96)
    print(f"{'CASE':<26} {'STATUS':<8} {'TIME':>7}  {'CHECKS':>8}  METRICS / ARTIFACTS")
    print("-" * 96)
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        passed_cnt = sum(1 for a in res.assertions if a.passed)
        total_cnt = len(res.assertions)
        parts: list[str] = []
        if res.metrics:
            parts.append(", ".join(f"{k}={v}" for k, v in res.metrics.items()))
        if res.artifacts:
            parts.append(f"pngs={len(res.artifacts)}")
        if res.error:
            first_line = res.error.splitlines()[0]
            parts.append(f"ERR: {first_line}")
        detail = " | ".join(parts)
        print(
            f"{res.name:<26} {status:<8} {res.duration_s:>6.2f}s  "
            f"{passed_cnt:>3}/{total_cnt:<4}  {detail}"
        )
    print("-" * 96)
    passed_cases = sum(1 for r in results if r.passed)
    overall = "PASS" if passed_cases == len(results) else "FAIL"
    print(
        f"OVERALL: {overall} ({passed_cases}/{len(results)} cases passed) "
        f"in {total_duration_s:.2f}s | report: {report_path}"
    )
    print("=" * 96, flush=True)


def main(argv: list[str] | None = None) -> int:
    """Run selected live E2E cases, write report.json, and return exit status."""
    args = parse_args(argv)
    t_start = time.monotonic()

    try:
        app_bin = resolve_binary(args.app_bin, args.repo_root, "calibr-app")
        cu_bin = resolve_binary(args.cu_bin, args.repo_root, "calibr-cu")
    except HarnessError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    harness = CalibrLiveHarness(
        app_bin=app_bin,
        cu_bin=cu_bin,
        out_dir=args.out_dir.resolve(),
        display=args.display,
        width=args.width,
        height=args.height,
        settle_s=args.settle_s,
        keep_artifacts=args.keep_artifacts,
        no_screenshots=args.no_screenshots,
        startup_timeout_s=args.startup_timeout_s,
    )

    results: list[CaseResult] = []
    startup_error: str | None = None

    try:
        print(
            f"Starting Calibr live E2E harness "
            f"(display={harness.display_str}, size={harness.width}x{harness.height}, "
            f"cases={','.join(args.selected_cases)})",
            flush=True,
        )
        print(f"  app_bin : {app_bin}", flush=True)
        print(f"  cu_bin  : {cu_bin}", flush=True)
        print(f"  out_dir : {harness.out_dir}", flush=True)

        discovery = harness.start()
        print(
            f"  AXP live: {discovery.get('title')} "
            f"(protocol={discovery.get('protocol')} {discovery.get('protocol_version')}, "
            f"runtime_dir={harness.axp_runtime_dir})",
            flush=True,
        )

        for case_name in args.selected_cases:
            fn = CASE_REGISTRY[case_name]
            ctx = CaseContext(case_name)
            print(f"\n==> Running case: {case_name}", flush=True)
            t_case = time.monotonic()
            passed = True
            err_msg: str | None = None
            try:
                fn(harness, ctx)
            except (AssertionFailure, HarnessError) as exc:
                passed = False
                err_msg = str(exc)
                print(f"  [FAIL] {case_name}: {err_msg}", file=sys.stderr, flush=True)
            except Exception as exc:
                passed = False
                err_msg = f"unexpected {type(exc).__name__}: {exc}"
                print(f"  [FAIL] {case_name}: {err_msg}", file=sys.stderr, flush=True)
            duration_s = time.monotonic() - t_case
            results.append(
                CaseResult(
                    name=case_name,
                    passed=passed,
                    duration_s=round(duration_s, 3),
                    assertions=ctx.assertions,
                    metrics=ctx.metrics,
                    artifacts=ctx.artifacts,
                    error=err_msg,
                )
            )
            print(
                f"<== Case {case_name}: {'PASS' if passed else 'FAIL'} ({duration_s:.2f}s)",
                flush=True,
            )
    except HarnessError as exc:
        startup_error = str(exc)
        print(f"\nHARNESS ERROR: {startup_error}", file=sys.stderr, flush=True)
    finally:
        harness.cleanup()

    total_duration_s = round(time.monotonic() - t_start, 3)
    report_path = harness.out_dir / "report.json"
    harness.out_dir.mkdir(parents=True, exist_ok=True)
    all_passed = startup_error is None and bool(results) and all(r.passed for r in results)

    report = {
        "passed": all_passed,
        "duration_s": total_duration_s,
        "app_bin": str(app_bin),
        "cu_bin": str(cu_bin),
        "display": harness.display_str,
        "resolution": [harness.width, harness.height],
        "app_log": str(harness.app_log_path),
        "startup_error": startup_error,
        "cases": [asdict(r) for r in results],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if results:
        _print_summary_table(results, total_duration_s, report_path)
    else:
        print(f"Report written to {report_path}", flush=True)

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
