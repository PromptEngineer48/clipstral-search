"""Join one excerpt per clip into a single long video, so every moment has exact start and end times."""
import json, random, subprocess, pathlib
from engine import media_files, duration_of
work = pathlib.Path("reel_parts"); work.mkdir(exist_ok=True)
files = media_files("media/videos"); random.Random(48).shuffle(files)
t, truth, listing = 0.0, [], []
for f in files:
    d = duration_of(f); take = min(10.0, d); start = max(0.0, (d - take) / 2)
    part = work / (f.stem + ".mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{start}", "-i", str(f), "-t", f"{take}", "-an",
        "-vf", "scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,fps=25",
        "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(part)], check=True)
    real = duration_of(part)
    truth.append(dict(id=f.stem, start=round(t, 3), end=round(t + real, 3))); t += real
    listing.append(f"file '{part.resolve().as_posix()}'")
(work / "list.txt").write_text("\n".join(listing))
pathlib.Path("media/reel").mkdir(parents=True, exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(work / "list.txt"),
                "-c", "copy", "media/reel/reel.mp4"], check=True)
pathlib.Path("reel_truth.json").write_text(json.dumps(truth, indent=1))
print(len(truth), "segments, reel", round(duration_of("media/reel/reel.mp4"), 2), "s, truth end", round(t, 2))
