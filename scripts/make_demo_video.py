"""C27.1 (Mac): turn the screen recording into a small MP4 for the Space.

    python scripts/make_demo_video.py [--src ~/Movies/receipt_vlm_demo.mov] [--crf 26]

A macOS screen recording is large (the C26 one is 462 MB) and QuickTime's .mov does not
play in every browser. This writes data/c27/demo.mp4: H.264 at constant quality (CRF),
at most 1920 px wide, 30 frames per second, no sound, with the index at the start so
the browser can play it while it downloads. The ffmpeg binary comes from imageio-ffmpeg
(requirements-space.txt), so nothing has to be installed with Homebrew. The recording
itself stays outside git; the MP4 goes to the Space only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_SRC = Path.home() / "Movies" / "receipt_vlm_demo.mov"
MAX_MB = 100  # well under what the Hub stores comfortably in a Space repo


def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def has_encoder(exe: str, name: str) -> bool:
    out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True)
    return any(line.split()[1:2] == [name] for line in out.stdout.splitlines() if line.strip())


def command(exe: str, src: Path, dst: Path, crf: int, encoder: str) -> list[str]:
    """libx264 at a CRF where available; otherwise Apple's hardware encoder at 2 Mbit/s."""
    quality = (["-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast"]
               if encoder == "libx264" else ["-c:v", encoder, "-b:v", "2M"])  # fmt: skip
    return [exe, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
            "-vf", "scale='min(1920,iw)':-2,fps=30", *quality, "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-an", str(dst)]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    from rvlm.config import load_config

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--crf", type=int, default=26, help="lower = better and larger")
    args = ap.parse_args(argv)
    if not args.src.exists():
        print(f"{args.src} not found: pass --src with the recording's path")
        return 1
    cfg = load_config()
    dst = cfg.resolve(cfg.paths.data_dir) / "c27" / "demo.mp4"
    dst.parent.mkdir(parents=True, exist_ok=True)
    exe = ffmpeg_exe()
    encoder = next((e for e in ("libx264", "h264_videotoolbox") if has_encoder(exe, e)), None)
    if encoder is None:
        print(f"{exe} has no H.264 encoder")
        return 1
    print(f"{args.src} ({args.src.stat().st_size / 1e6:.0f} MB) -> {dst} with {encoder} ...",
          flush=True)  # fmt: skip
    rc = subprocess.run(command(exe, args.src, dst, args.crf, encoder)).returncode
    if rc != 0 or not dst.exists():
        print(f"ffmpeg failed (exit {rc})")
        return 1
    mb = dst.stat().st_size / 1e6
    print(f"wrote {dst}: {mb:.1f} MB")
    if mb > MAX_MB:
        print(f"larger than {MAX_MB} MB: rerun with a higher --crf (e.g. 30)")
        return 1
    print("VIDEO OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
