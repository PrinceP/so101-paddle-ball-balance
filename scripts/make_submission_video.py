"""Cut the hackathon submission video and the README GIFs from the clips in media/.

    uv run python scripts/make_submission_video.py            # media/submission.mp4 + docs/gifs/*.gif
    uv run python scripts/make_submission_video.py --gifs-only

The submission video is title cards plus five clips, all 1280x720 at 30 fps:
the Cyberwave scene, the Cyberwave simulation with no controller, the training
progression, the local demo, and the policy balancing in the Cyberwave simulation.
Needs ffmpeg and the DejaVu fonts.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDIA, GIFS = ROOT / "media", ROOT / "docs" / "gifs"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
W, H, FPS = 1280, 720, 30
BG = "0x0b1220"


def ff(*args: str):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def card(out: Path, seconds: float, title: str, lines: list[str], tmp: Path):
    """A text card: a title and a few lines, centred."""
    parts = []
    y = H // 2 - 40 - 22 * len(lines)
    f = tmp / f"{out.stem}_t.txt"
    f.write_text(title)
    parts.append(f"drawtext=expansion=none:fontfile={BOLD}:textfile={f}:fontsize=46:fontcolor=white:x=(w-text_w)/2:y={y}")
    y += 86
    for i, line in enumerate(lines):
        f = tmp / f"{out.stem}_{i}.txt"
        f.write_text(line)
        parts.append(f"drawtext=expansion=none:fontfile={REG}:textfile={f}:fontsize=27:fontcolor=0xc8d3e6:x=(w-text_w)/2:y={y}")
        y += 44
    ff("-f", "lavfi", "-i", f"color=c={BG}:s={W}x{H}:r={FPS}:d={seconds}", "-vf", ",".join(parts),
       "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out))


def fit(src: Path, out: Path, start: float = 0.0, seconds: float | None = None, loop_image: float | None = None):
    """Scale a clip (or a still, shown for `loop_image` seconds) into the 1280x720 frame."""
    vf = f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color={BG},fps={FPS},setsar=1"
    pre = ["-loop", "1", "-t", str(loop_image)] if loop_image else ["-ss", str(start)] + (["-t", str(seconds)] if seconds else [])
    ff(*pre, "-i", str(src), "-an", "-vf", vf, "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out))


def gif(src: Path, out: Path, start: float, seconds: float, speed: float, width: int = 560, fps: int = 12, colors: int = 96):
    vf = (f"setpts=PTS/{speed},fps={fps},scale={width}:-2:flags=lanczos,split[a][b];"
          f"[a]palettegen=max_colors={colors}[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
    ff("-ss", str(start), "-t", str(seconds), "-i", str(src), "-vf", vf, str(out))
    print(f"{out.relative_to(ROOT)}  {out.stat().st_size / 1e6:.1f} MB")


def make_gifs():
    GIFS.mkdir(parents=True, exist_ok=True)
    gif(MEDIA / "cyberwave_sim_balance.mp4", GIFS / "cyberwave_sim_balance.gif", 0, 36, 3)
    gif(MEDIA / "cyberwave_sim_no_controller.mp4", GIFS / "cyberwave_sim_no_controller.gif", 0, 7, 1)
    gif(MEDIA / "training_progress.mp4", GIFS / "training_progress.gif", 0, 11, 1, width=640, colors=128)
    gif(MEDIA / "demo.mp4", GIFS / "demo.gif", 8.5, 21, 2, width=560)
    if (MEDIA / "submission.mp4").exists():
        gif(MEDIA / "submission.mp4", GIFS / "submission.gif", 0, 200, 6, width=480, fps=10, colors=96)


def make_video():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        seq = []

        def add_card(name, seconds, title, lines):
            p = tmp / f"{name}.mp4"
            card(p, seconds, title, lines, tmp)
            seq.append(p)

        def add_clip(name, src, **kw):
            p = tmp / f"{name}.mp4"
            fit(src, p, **kw)
            seq.append(p)

        add_card("c0", 4.5, "SO-101 Paddle Ball Balance", [
            "An SO-101 arm with a table-tennis paddle learns to keep a ping-pong ball on it.",
            "Cyberwave hackathon, Simulation Track",
            "Trained with PPO in local MuJoCo. Run in the Cyberwave cloud simulation."])
        add_card("c1", 3.0, "The scene on Cyberwave", [
            "Two digital twins: the SO-101 arm with a paddle, and the ball.",
            "Image rendered by Cyberwave's environment viewer."])
        add_clip("s1", ROOT / "docs/screenshots/cyberwave_environment_preview.png", loop_image=4.0)
        add_card("c2", 3.5, "Cyberwave simulation, no controller", [
            "The arm holds its pose, but nothing keeps the ball centred.",
            "The ball rolls off the paddle within a few seconds."])
        add_clip("s2", MEDIA / "cyberwave_sim_no_controller.mp4")
        add_card("c3", 3.5, "Training in local MuJoCo", [
            "The Cyberwave scene is exported to MuJoCo and trained with PPO.",
            "Six stages of training play the same episode.",
            "The curve is the success rate on held-out episodes."])
        add_clip("s3", MEDIA / "training_progress.mp4")
        add_card("c4", 3.5, "The trained policy in local MuJoCo", [
            "The ball is shoved at 0.10 to 0.20 m/s.",
            "The policy keeps it on the paddle for the whole episode."])
        add_clip("s4", MEDIA / "demo.mp4", start=8.5, seconds=21)   # the policy part of the demo
        add_card("c5", 4.5, "The policy in the Cyberwave cloud simulation", [
            "The arm twin is driven through the Cyberwave SDK by the locally trained policy.",
            "Recorded from the environment page in Simulate mode, real time.",
            "The ball stays on the paddle for 60 s."])
        add_clip("s5", MEDIA / "cyberwave_sim_balance.mp4")
        add_card("c6", 5.0, "Results", [
            "Local MuJoCo: 100% of 100 held-out episodes (ppo_v6_quiet).",
            "Cyberwave cloud simulation: ball held for 60 s and 61 s in two runs.",
            "Task code, training adapter and checkpoints are uploaded to the Cyberwave RL task.",
            "Code: github.com/PrinceP/so101-paddle-ball-balance"])

        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in seq))
        out = MEDIA / "submission.mp4"
        ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-crf", "21", "-preset", "slow",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out))
        d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True).stdout.strip()
        print(f"{out.relative_to(ROOT)}  {float(d):.1f} s  {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gifs-only", action="store_true")
    a = p.parse_args()
    if not a.gifs_only:
        make_video()
    make_gifs()
