"""Animated GIF of a Hermes mission in the 3D view (OpenGL), like docs/wiki/images/cassini_1997.gif.

The flight is played from the escape burn to the arrival while the camera turns about the Sun; the date (UTC) and
T+ from the escape burn are written in the lower left corner, the last frame is held for a while.

Usage (needs the OpenGL 3D view, e.g. WSLg in WSL):

    python tools/make_mission_gif.py <run folder> [--correction correction_<date>.json] [--out mission.gif]

Without --correction: the n-body recalculation of the run (nbody.json). With it: that correction with the flown part
from the recalculation, as the app shows it. The defaults (840 x 560, 224 frames of 40 ms, elevation 30°, azimuth
100° → 140°, zoom 1.6) give an animation like the one on the wiki Home page; see --help for the options.
The app's settings are not touched (a separate settings entry), the frames go to a temporary folder.
"""

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def render_frames(run, correction, frames, size, elev, az0, az1, zoom, language, folder):
    """PNG frames of the 3D view in ``folder``; returns the date / T+ labels of the frames."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from hermes.gui import settings
    settings.ORG = "HermesGif"            # own settings entry: the user's settings stay untouched
    settings.settings().clear()
    from hermes import i18n
    i18n.set_language(language)
    from hermes.mission import nbody_store, run_store
    from hermes.conic.model import Mga1dsm
    from hermes.report.nbody_scene import build_scene, with_history
    from hermes.gui.views.trajectory import TrajectoryView

    data, cfg = run_store.load_result(run)
    udp = Mga1dsm(cfg)
    traj = udp.trajectory(data["x"])
    res = nbody_store.load_nbody(run)
    if res is None:
        raise SystemExit(f"No n-body recalculation (nbody.json) in {run}")
    if correction:
        res = with_history(nbody_store.load_correction(Path(run) / correction), res)
    view = TrajectoryView()
    if not hasattr(view.plot, "gl"):
        raise SystemExit("The 3D view has no OpenGL here (needs a display with OpenGL, e.g. WSLg).")
    view.plot.gl.setFixedSize(*size)
    view.show()
    view.show_trajectory(udp, traj, nbody=res, scene=build_scene(udp, traj, res), probe_name=cfg.probe_name)
    app.processEvents()
    t0, t1 = view._t_range
    labels = []
    for k in range(frames):
        f = k / max(frames - 1, 1)
        view.jump_to(t0 + (t1 - t0) * f)
        view.plot.set_camera(elev, az0 + (az1 - az0) * f, zoom)
        for _ in range(3):
            app.processEvents()
        view.plot.gl.grabFramebuffer().save(str(Path(folder) / f"f{k:03d}.png"))
        labels.append(view.time_label.text())
    settings.settings().clear()
    return labels


def assemble(folder, labels, out, frame_ms, hold_ms, font_px):
    """GIF from the frames with the labels drawn in; one palette from the last frame (the most colours)."""
    import matplotlib
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono.ttf"), font_px)
    frames = []
    for k, text in enumerate(labels):
        im = Image.open(Path(folder) / f"f{k:03d}.png").convert("RGB")
        ImageDraw.Draw(im).text((12, im.height - font_px - 14), text, font=font, fill=(216, 220, 230))
        frames.append(im)
    palette = frames[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    q[0].save(out, save_all=True, append_images=q[1:], duration=[frame_ms] * (len(q) - 1) + [hold_ms], loop=0,
              optimize=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", help="run folder (with result.json and nbody.json)")
    p.add_argument("--correction", help="correction file in the run folder (correction_*.json)")
    p.add_argument("--out", default="mission.gif", help="output GIF (default: mission.gif)")
    p.add_argument("--frames", type=int, default=224)
    p.add_argument("--size", default="840x560", help="width x height [px] (default 840x560)")
    p.add_argument("--elev", type=float, default=30.0, help="camera elevation [°] (default 30)")
    p.add_argument("--azim-start", type=float, default=100.0, help="azimuth at the start [°] (default 100)")
    p.add_argument("--azim-end", type=float, default=140.0, help="azimuth at the end [°] (default 140)")
    p.add_argument("--zoom", type=float, default=1.6, help="zoom (1 = the whole scene; default 1.6)")
    p.add_argument("--frame-ms", type=int, default=40)
    p.add_argument("--hold-ms", type=int, default=2500, help="how long the last frame stays [ms]")
    p.add_argument("--font", type=int, default=14, help="date label size [px]")
    p.add_argument("--language", default="en", choices=["en", "pl"])
    a = p.parse_args()
    size = tuple(int(x) for x in a.size.lower().split("x"))
    with tempfile.TemporaryDirectory() as folder:
        labels = render_frames(Path(a.run), a.correction, a.frames, size, a.elev, a.azim_start, a.azim_end, a.zoom,
                               a.language, folder)
        assemble(folder, labels, a.out, a.frame_ms, a.hold_ms, a.font)
    print(f"{a.out}: {len(labels)} frames, {Path(a.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
