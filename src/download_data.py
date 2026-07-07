"""Download selected MVTec-AD categories from the Voxel51 HuggingFace mirror
and lay them out in the standard MVTec folder structure:

    data/raw/<category>/train/good/*.png
    data/raw/<category>/test/good/*.png
    data/raw/<category>/test/<defect_type>/*.png

The mirror stores images in opaque shards with a `samples.json` manifest that
maps each file to its category / split / defect label, so we resolve only the
files we need and copy them into a clean, reproducible layout.
"""
import json
import shutil
from collections import Counter

from huggingface_hub import hf_hub_download

import config as C


def _label(x):
    return x.get("label") if isinstance(x, dict) else x


def main():
    manifest = hf_hub_download(C.HF_REPO, "samples.json", repo_type="dataset")
    samples = json.load(open(manifest, encoding="utf-8"))["samples"]

    wanted = [s for s in samples if _label(s["category"]) in C.CATEGORIES]
    print(f"{len(wanted)} images across categories {C.CATEGORIES}")

    tally = Counter()
    for s in wanted:
        cat = _label(s["category"])
        split = s["split"]
        defect = _label(s["defect"]) or "good"
        sub = "good" if defect == "good" else defect
        dest_dir = C.DATA_RAW / cat / split / sub
        dest_dir.mkdir(parents=True, exist_ok=True)
        # deterministic filename derived from the source shard path
        stem = s["filepath"].replace("/", "_").replace("data_", "")
        dest = dest_dir / stem
        if dest.exists():
            tally[f"{cat}/{split}/{sub}"] += 1
            continue
        src = hf_hub_download(C.HF_REPO, s["filepath"], repo_type="dataset")
        shutil.copy(src, dest)
        tally[f"{cat}/{split}/{sub}"] += 1

    print("\nDownloaded / verified:")
    for k in sorted(tally):
        print(f"  {k:32s} {tally[k]}")


if __name__ == "__main__":
    main()
