"""Round 2 (added after round 1 saturated): can the embedding tell which way time runs?

Each trial shows one clip and two captions that differ only in direction. Correct if the right caption
scores higher. Forward and reversed versions use exactly the same frames, so anything that ignores
frame order gets exactly 50%. Captions were written before this test was run.
"""
import json
from math import comb
from pathlib import Path
import numpy as np
from PIL import Image
from engine import Clipstral, Siglip2, media_files, duration_of, sample_windows

# (clip id, caption when played forward, caption when played in reverse)
REAL = [
 ("c29", "coffee dripping into the glass jug, the jug filling up", "the glass jug draining until it is empty"),
 ("c33", "the sky getting darker as evening falls and lights come on", "the sky getting brighter as lights go off"),
 ("c05", "penguins walking forward toward the camera", "penguins moving backwards away from the camera"),
 ("c18", "an airplane coming down to land on a runway", "an airplane taking off from a runway and climbing"),
 ("c30", "a straight glowing metal bar being bent into a curve", "a curved glowing metal bar being straightened"),
]
SYNTH = {"zoom": ("the camera zooming in", "the camera zooming out"),
         "pan": ("the camera panning to the right", "the camera panning to the left")}


def synth_frames(img, kind, n):
    w, h = img.size
    out = []
    for i in range(n):
        a = i / max(1, n - 1)
        if kind == "zoom":
            s = 1 - 0.45 * a
            cw, ch = w * s, h * s
            x, y = (w - cw) / 2, (h - ch) / 2
        else:
            cw, ch = w * 0.6, h * 0.8
            x, y = (w - cw) * a, (h - ch) / 2
        out.append(img.crop((int(x), int(y), int(x + cw), int(y + ch))).resize((640, int(640 * ch / cw))))
    return out


def binom_p(k, n):
    """Exact two-sided binomial test against 50%."""
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def run(backend, clips, photos):
    text = {}
    def sim(v, t):
        if t not in text:
            text[t] = backend.encode_text(t)
        return float(v @ text[t])
    trials = []
    def pair(group, ident, frames, fwd_cap, rev_cap):
        for direction, seq, good, bad in (("forward", frames, fwd_cap, rev_cap),
                                          ("reversed", frames[::-1], rev_cap, fwd_cap)):
            v = backend.encode_video(backend.prep_video(seq))
            margin = sim(v, good) - sim(v, bad)
            trials.append(dict(group=group, id=ident, direction=direction, margin=margin,
                               credit=1.0 if margin > 1e-4 else 0.0 if margin < -1e-4 else 0.5))
    for cid, f, r in REAL:
        frames = sample_windows(clips[cid], [(0, duration_of(clips[cid]))], backend.frames)[0]
        pair("real", cid, frames, f, r)
    for kind, (f, r) in SYNTH.items():
        for p in photos:
            pair(kind, p.stem, synth_frames(Image.open(p).convert("RGB"), kind, backend.frames), f, r)
    summary = {}
    for g in ("real", "zoom", "pan", "all"):
        rows = [t for t in trials if g in ("all", t["group"])]
        score = sum(t["credit"] for t in rows)
        # Forward and reversed trials of one clip are one pair; count pairs where BOTH are right.
        pairs = [rows[i:i + 2] for i in range(0, len(rows), 2)]
        summary[g] = dict(correct=score, n=len(rows), pct=100 * score / len(rows),
                          pairs_both_right=sum(all(t["credit"] == 1 for t in p) for p in pairs), pairs=len(pairs))
    return dict(name=backend.name, summary=summary, trials=trials)


if __name__ == "__main__":
    clips = {p.stem: p for p in media_files("media/videos")}
    photos = media_files("media/images")
    out = []
    model = Clipstral(448, 16)
    for frames in (16, 8, 4):
        out.append(run(model.set(448, frames), clips, photos))
        print(out[-1]["name"], out[-1]["summary"], flush=True)
    del model
    import torch; torch.cuda.empty_cache()
    out.append(run(Siglip2(16), clips, photos))
    print(out[-1]["name"], out[-1]["summary"], flush=True)
    Path("results/motion.json").write_text(json.dumps(out, indent=1))
