"""Core of the demo: frame sampling, embedding backends, moment index and search."""
import json
import time
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

CLIPSTRAL_ID = "mistralai/Mistral-Multimodal-Embed-1B"
CLIPSTRAL_REV = "4d0e936674cff0439f1727058fcf98fc15066090"  # pinned: the custom code in this commit was reviewed
SIGLIP_ID = "google/siglip2-so400m-patch14-384"

VIDEO_EXT = {".mp4", ".webm", ".ogv", ".mkv", ".mov", ".avi"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- media
def duration_of(path):
    with av.open(str(path)) as c:
        if c.duration:
            return c.duration / av.time_base
        s = c.streams.video[0]
        return float(s.duration * s.time_base)


def windows(duration, length=4.0, stride=2.0):
    """Overlapping (start, end) windows that cover the whole video."""
    if duration <= length:
        return [(0.0, duration)]
    out, t = [], 0.0
    while t + length < duration:
        out.append((t, t + length))
        t += stride
    out.append((duration - length, duration))
    return out


def sample_windows(path, spans, n):
    """Decode the file once and return n evenly spaced PIL frames for every span."""
    wanted = sorted((t0 + (t1 - t0) * (i + 0.5) / n, w, i)
                    for w, (t0, t1) in enumerate(spans) for i in range(n))
    frames = [[None] * n for _ in spans]
    k, last, origin = 0, None, None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            if origin is None:
                origin = frame.time
            if k < len(wanted) and frame.time - origin >= wanted[k][0]:
                last = frame.to_image()
                while k < len(wanted) and frame.time - origin >= wanted[k][0]:
                    _, w, i = wanted[k]
                    frames[w][i] = last
                    k += 1
            if k == len(wanted):
                break
        if k < len(wanted):  # timestamps past the last decoded frame
            if last is None:
                raise RuntimeError(f"no usable frames in {path}")
            for _, w, i in wanted[k:]:
                frames[w][i] = last
    return frames


# ---------------------------------------------------------------- backends
class Clipstral:
    """Mistral Multimodal Embed. Video windows go through the joint space-time encoder."""

    def __init__(self, size=448, frames=16):
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
        kw = dict(trust_remote_code=True, revision=CLIPSTRAL_REV)
        self.model = AutoModel.from_pretrained(CLIPSTRAL_ID, dtype=DTYPE, **kw).eval().to(DEVICE)
        self.tok = AutoTokenizer.from_pretrained(CLIPSTRAL_ID, **kw)
        self.proc = AutoImageProcessor.from_pretrained(CLIPSTRAL_ID, size=size, **kw)
        self.size, self.frames = size, frames
        self.name = f"clipstral-{size}px-{frames}f"

    def set(self, size, frames):
        from transformers import AutoImageProcessor
        self.proc = AutoImageProcessor.from_pretrained(
            CLIPSTRAL_ID, size=size, trust_remote_code=True, revision=CLIPSTRAL_REV)
        self.size, self.frames = size, frames
        self.name = f"clipstral-{size}px-{frames}f"
        return self

    def prep_video(self, frames):
        return torch.stack(self.proc(frames)["pixel_values"])

    def prep_image(self, image):
        return self.proc([image])["pixel_values"][0]

    @torch.inference_mode()
    def encode_video(self, clip):
        return self.model.get_video_features([clip.to(DEVICE, DTYPE)]).float().cpu().numpy()[0]

    @torch.inference_mode()
    def encode_image(self, pixels):
        return self.model.get_image_features([pixels.to(DEVICE, DTYPE)]).float().cpu().numpy()[0]

    @torch.inference_mode()
    def encode_text(self, text):
        t = self.tok([text], padding=True, return_tensors="pt")
        out = self.model.get_text_features(t.input_ids.to(DEVICE), t.attention_mask.to(DEVICE))
        return out.float().cpu().numpy()[0]


class Siglip2:
    """Baseline: image encoder per frame, then the mean of the normalized frame vectors."""

    def __init__(self, frames=16):
        from transformers import AutoModel, AutoProcessor
        self.model = AutoModel.from_pretrained(SIGLIP_ID, dtype=DTYPE).eval().to(DEVICE)
        self.proc = AutoProcessor.from_pretrained(SIGLIP_ID)
        self.frames, self.name = frames, f"siglip2-so400m-384px-{frames}f-mean"

    def set(self, frames):
        self.frames, self.name = frames, f"siglip2-so400m-384px-{frames}f-mean"
        return self

    def prep_video(self, frames):
        return self.proc(images=frames, return_tensors="pt")["pixel_values"]

    def prep_image(self, image):
        return self.proc(images=[image], return_tensors="pt")["pixel_values"]

    def _norm(self, x):
        x = getattr(x, "pooler_output", x).float()
        return x / x.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def encode_video(self, pixels):
        feats = self._norm(self.model.get_image_features(pixel_values=pixels.to(DEVICE, DTYPE)))
        mean = feats.mean(0)
        return (mean / mean.norm()).cpu().numpy()

    encode_image = encode_video

    @torch.inference_mode()
    def encode_text(self, text):
        # SigLIP2 was trained on lowercased text padded to 64 tokens.
        t = self.proc(text=[text.lower()], padding="max_length", max_length=64,
                      truncation=True, return_tensors="pt").to(DEVICE)
        return self._norm(self.model.get_text_features(**t)).cpu().numpy()[0]


# ---------------------------------------------------------------- index
def media_files(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in VIDEO_EXT | IMAGE_EXT)


def build_index(backend, files, window=4.0, stride=2.0, whole_clip=False, log=print):
    """Embed every image and every video window. Returns vectors, items and per-stage seconds."""
    vectors, items = [], []
    timing = dict(decode=0.0, preprocess=0.0, encode=0.0, video_seconds=0.0)
    start = time.perf_counter()
    for path in map(Path, files):
        t = time.perf_counter()
        if path.suffix.lower() in IMAGE_EXT:
            media = [(Image.open(path).convert("RGB"), None, None)]
        else:
            dur = duration_of(path)
            timing["video_seconds"] += dur
            spans = [(0.0, dur)] if whole_clip else windows(dur, window, stride)
            media = [(f, a, b) for f, (a, b) in zip(sample_windows(path, spans, backend.frames), spans)]
        timing["decode"] += time.perf_counter() - t
        for data, a, b in media:
            t = time.perf_counter()
            pixels = backend.prep_image(data) if a is None else backend.prep_video(data)
            timing["preprocess"] += time.perf_counter() - t
            sync()
            t = time.perf_counter()
            vec = backend.encode_image(pixels) if a is None else backend.encode_video(pixels)
            sync()
            timing["encode"] += time.perf_counter() - t
            vectors.append(vec)
            items.append(dict(path=str(path), start=a, end=b))
        log(f"indexed {path.name}: {len(media)} item(s)")
    timing["total"] = time.perf_counter() - start
    timing["items"] = len(items)
    return np.stack(vectors), items, timing


def save_index(folder, vectors, items, meta):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "vectors.npy", vectors)
    (folder / "index.json").write_text(json.dumps(dict(meta=meta, items=items), indent=1), encoding="utf-8")


def load_index(folder):
    folder = Path(folder)
    data = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    return np.load(folder / "vectors.npy"), data["items"], data["meta"]


def rank(query_vec, vectors, items, top=5):
    """Cosine ranking with temporal de-duplication: a hit hides overlapping windows of the same file."""
    scores = vectors @ query_vec
    hits = []
    for i in np.argsort(-scores):
        it = items[i]
        if any(h["path"] == it["path"] and (it["start"] is None or
               min(h["end"], it["end"]) - max(h["start"], it["start"]) > 0) for h in hits):
            continue
        hits.append(dict(it, score=float(scores[i])))
        if len(hits) == top:
            break
    return hits
