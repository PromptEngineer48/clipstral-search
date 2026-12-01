"""Sanity check for the motion result: does frame order change the Clipstral vector at all, and did all weights load?"""
import numpy as np, torch
from transformers import AutoModel
from engine import CLIPSTRAL_ID, CLIPSTRAL_REV, DTYPE, Clipstral, media_files, duration_of, sample_windows
_, info = AutoModel.from_pretrained(CLIPSTRAL_ID, revision=CLIPSTRAL_REV, trust_remote_code=True, dtype=DTYPE, output_loading_info=True)
print("loading info:", {k: (len(v), list(v)[:4]) for k, v in info.items()})
m = Clipstral(448, 16)
clips = {p.stem: p for p in media_files("media/videos")}
rng = np.random.default_rng(0)
for cid in ("c29", "c05", "c30"):
    fr = sample_windows(clips[cid], [(0, duration_of(clips[cid]))], 16)[0]
    px = m.prep_video(fr)
    v = m.encode_video(px)
    print(cid, "same input twice %.6f" % float(v @ m.encode_video(px)),
          "reversed %.6f" % float(v @ m.encode_video(px.flip(0))),
          "shuffled %.6f" % float(v @ m.encode_video(px[torch.from_numpy(rng.permutation(16))])),
          "different clip %.4f" % float(v @ m.encode_video(m.prep_video(sample_windows(clips['c12'], [(0, 5)], 16)[0]))))
    with torch.inference_mode():
        b = m.model.get_video_features(px[None].to("cuda", DTYPE)).float().cpu().numpy()[0]
    print("    tensor (B,T,3,H,W) path vs list path %.6f" % float(v @ b))
