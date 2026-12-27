"""Cut the hackathon demo video (with explanations) and the README GIFs from the clips in media/.

    uv run python scripts/make_submission_video.py            # media/submission.mp4 + docs/gifs/*.gif
    uv run python scripts/make_submission_video.py --gifs-only

The video tells the project from the start: the problem, the two Cyberwave assets, the
environment, what happens with no controller, the architecture, local training, the slow
link and how the bridge handles it, and the policy balancing in the Cyberwave simulation.
Every clip has an explanation in a caption strip below it. 1280x720 at 30 fps, no audio.
The same text is written to media/submission_narration.md as a voice-over script.
Needs ffmpeg and the DejaVu fonts.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDIA, GIFS, SHOTS = ROOT / "media", ROOT / "docs" / "gifs", ROOT / "docs" / "screenshots"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
W, H, FPS = 1280, 720, 30
STRIP = 132                      # caption strip under every clip
BG, STRIP_BG = "0x0b1220", "0x111a2e"
ENC = ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"]


def ff(*args: str):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


def text(tmp: Path, key: str, s: str, font: str, size: int, color: str, x: str, y: int) -> str:
    f = tmp / f"{key}.txt"
    f.write_text(s)
    return f"drawtext=expansion=none:fontfile={font}:textfile={f}:fontsize={size}:fontcolor={color}:x={x}:y={y}"


def card(out: Path, seconds: float, title: str, lines: list[str], tmp: Path):
    """A text card: a title and a few lines, centred."""
    y = H // 2 - 40 - 22 * len(lines)
    parts = [text(tmp, f"{out.stem}_t", title, BOLD, 44, "white", "(w-text_w)/2", y)]
    y += 86
    for i, line in enumerate(lines):
        parts.append(text(tmp, f"{out.stem}_{i}", line, REG, 27, "0xc8d3e6", "(w-text_w)/2", y))
        y += 44
    ff("-f", "lavfi", "-i", f"color=c={BG}:s={W}x{H}:r={FPS}:d={seconds}", "-vf", ",".join(parts), *ENC, str(out))


def clip(out: Path, src: Path, heading: str, lines: list[str], tmp: Path, start: float = 0.0,
         seconds: float | None = None, still: float | None = None, pad: str = BG):
    """A clip (or a still shown for `still` seconds) above a caption strip: a heading and up to two lines."""
    top = H - STRIP
    vf = [f"scale={W}:{top}:force_original_aspect_ratio=decrease:flags=lanczos",
          f"pad={W}:{top}:(ow-iw)/2:(oh-ih)/2:color={pad}", f"pad={W}:{H}:0:0:color={STRIP_BG}", f"fps={FPS}", "setsar=1",
          text(tmp, f"{out.stem}_h", heading, BOLD, 26, "white", "28", top + 14)]
    for i, line in enumerate(lines):
        vf.append(text(tmp, f"{out.stem}_{i}", line, REG, 21, "0xc8d3e6", "28", top + 54 + 32 * i))
    pre = ["-loop", "1", "-t", str(still)] if still else ["-ss", str(start)] + (["-t", str(seconds)] if seconds else [])
    ff(*pre, "-i", str(src), "-an", "-vf", ",".join(vf), *ENC, str(out))


def side_by_side(out: Path, left: Path, right: Path):
    ff("-i", str(left), "-i", str(right), "-filter_complex", "[0]scale=640:336[a];[1]scale=640:336[b];[a][b]hstack",
       "-frames:v", "1", str(out))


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
        gif(MEDIA / "submission.mp4", GIFS / "submission.gif", 0, 300, 6, width=480, fps=10, colors=96)


def make_video():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        seq: list[Path] = []
        script: list[str] = []

        def add_card(seconds, title, lines):
            p = tmp / f"p{len(seq):02d}.mp4"
            card(p, seconds, title, lines, tmp)
            seq.append(p)
            script.append(f"**{title}** ({seconds:g} s)\n\n" + " ".join(lines))

        def add_clip(src, heading, lines, **kw):
            p = tmp / f"p{len(seq):02d}.mp4"
            clip(p, src, heading, lines, tmp, **kw)
            seq.append(p)
            script.append(f"**{heading}**\n\n" + " ".join(lines))

        add_card(5, "SO-101 Paddle Ball Balance", [
            "An SO-101 arm with a table-tennis paddle keeps a ping-pong ball on it.",
            "Built on Cyberwave. Trained with PPO in local MuJoCo.",
            "Run in the Cyberwave cloud simulation through the SDK.",
            "Cyberwave Builders Program, Cohort 3, Simulation Track"])
        add_card(8, "The problem", [
            "A ball on a flat paddle does not stay there. Any small tilt makes it roll off.",
            "Keeping it on needs a controller that reacts to the ball all the time.",
            "Can a policy trained on a local PC do that for a robot twin",
            "that runs in Cyberwave's cloud simulation?"])

        both = tmp / "assets.png"
        side_by_side(both, SHOTS / "asset_arm_paddle.png", SHOTS / "asset_ball.png")
        add_clip(both, "Step 1. Two assets made on Cyberwave", [
            "Left: an SO-101 arm with a table-tennis paddle fixed in its gripper. Right: a table-tennis ball.",
            "Both images are Cyberwave's own previews of the assets."], still=7, pad="white")
        add_clip(SHOTS / "cyberwave_environment_preview.png", "Step 2. A Cyberwave environment with two digital twins", [
            "The environment \"Ping Pong Balance on SO101\" places the ball on the paddle.",
            "An RL task, \"SO101 Paddle Ball Balance\", is defined on this environment."], still=6)
        add_clip(MEDIA / "cyberwave_sim_no_controller.mp4", "Step 3. Cyberwave simulation with no controller", [
            "The arm holds its pose, but the paddle is not perfectly level.",
            "The ball rolls off within a few seconds. (The camera is being zoomed during this clip.)"])
        # the diagram is wide, so it is panned from left to right instead of being shrunk to fit
        pan = tmp / "architecture_pan.mp4"
        top = H - STRIP
        ff("-loop", "1", "-t", "14", "-i", str(GIFS / "architecture.png"), "-vf",
           f"scale=-2:500:flags=lanczos,crop={W}:500:x='(iw-{W})*min(max((t-1.5)/10\\,0)\\,1)':y=0,"
           f"pad={W}:{top}:0:(oh-ih)/2:color=white,fps={FPS}", *ENC, str(pan))
        add_clip(pan, "Step 4. The plan", [
            "Export the scene from Cyberwave, train a policy locally, push the task back to Cyberwave,",
            "then drive the arm twin in the Cyberwave cloud simulation with the trained policy."])
        add_clip(MEDIA / "training_progress.mp4", "Step 5. Training with PPO in local MuJoCo", [
            "The same episode at six stages of training. Early policies drop the ball; later ones keep it on.",
            "The curve is the success rate on held-out episodes."])
        add_clip(MEDIA / "demo.mp4", "Step 6. The trained policy in local MuJoCo", [
            "The ball is shoved at 0.10 to 0.20 m/s and the policy brings it back to the centre.",
            "Locally the policy sees the ball with no delay. In the cloud simulation it does not."], start=8.5, seconds=14)
        add_card(11, "Step 7. The link to the cloud simulation is slow", [
            "A joint command takes 0.2 to 0.55 s to act in the Cyberwave simulation.",
            "The state that comes back is about 0.5 s old, and commands arrive in bursts.",
            "So the policy acts on a local copy of the scene that runs ahead by that delay.",
            "The same joint targets go to the Cyberwave arm through the SDK.",
            "Cyberwave's joint and ball measurements keep correcting the local copy."])
        add_clip(MEDIA / "cyberwave_sim_balance.mp4", "Step 8. The policy balances the ball in the Cyberwave cloud simulation", [
            "Cyberwave environment page, Simulate mode, real time. The arm is driven from a local PC through the SDK.",
            "The ball in Cyberwave's physics stays on the paddle for the full 60 s run."])
        add_card(8, "Results", [
            "Local MuJoCo: 100% of 100 held-out episodes.",
            "Cyberwave cloud simulation: ball held for 60 s and 61 s in two runs.",
            "Task code, training adapter and checkpoints are uploaded to the Cyberwave RL task.",
            "Code and README: github.com/PrinceP/so101-paddle-ball-balance"])

        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in seq))
        out = MEDIA / "submission.mp4"
        ff("-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-crf", "21", "-preset", "slow",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out))
        d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True).stdout.strip()
        print(f"{out.relative_to(ROOT)}  {float(d):.1f} s  {out.stat().st_size / 1e6:.1f} MB")
        (MEDIA / "submission_narration.md").write_text(
            "# Narration script for `submission.mp4`\n\nThe on-screen text of the video, section by section. "
            "It can be read as a voice-over.\n\n" + "\n\n".join(script) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gifs-only", action="store_true")
    a = p.parse_args()
    if not a.gifs_only:
        make_video()
    make_gifs()
