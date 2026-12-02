#!/usr/bin/env python3
"""Matched source backgrounds for species adaption with synthesis (task 2).

For every 512 px window of the adapted flight, the nearest label-free windows of the
base's source sites, so the synthetic samples (datasets/adapt_synthetic_dataset.py) show
backgrounds that look like the new site but contain no plant of the new species.

Target side: every window of every tile of the flight (train, test and val folders) with
>= 50% valid pixels (image alpha > 0). Only the images are read, never the masks: the
match uses no target label. Each window gets the DINOv2 CLS embedding of
background_pool.py (branch synthesis-experiments): same model, resized to 518, model norm.

Source side: the pool of background_pool.py (label-free windows of the train + test
folders of all sites, with embeddings), restricted to the base's training folders, i.e.
the cv3 training list minus every site with the new species (Alexandru's base,
data.novel.stage=base), and to windows with >= --min-valid valid pixels.

Each target window votes for its --nn nearest source windows (cosine similarity). One row
per source window that got a vote: the pool columns + `count` (votes; the synthetic dataset
draws with this weight, so the background mix follows the flight's) + `sim` (mean cosine).

    python scripts/match_backgrounds.py --flight 2024/Basel_2_3 \
        --species A_altissima B_davidii S_inaequidens \
        --pool ../ai4good-neophytes-synthesis/results/background_pool

Outputs (--out-dir): <species>_<flight>.csv per species; emb_<flight>.npz + windows_<flight>.csv
(the flight's window embeddings, reused on a rerun). Derived from the confidential data:
keep everything on the node.
"""

import argparse
import os

import numpy as np
import pandas as pd
import rasterio
import torch
import yaml

DINO_MODEL = "vit_base_patch14_reg4_dinov2.lvd142m"  # as background_pool.py


class FlightWindows(torch.utils.data.Dataset):
    """One tile -> its windows with >= 50% valid pixels (uint8, n x 3 x size x size) + offsets."""

    def __init__(self, img_paths, size):
        self.img_paths, self.size = list(img_paths), size

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        s = self.size
        with rasterio.open(self.img_paths[i]) as src:
            image = src.read([1, 2, 3])
            alpha = src.read(4) if src.count >= 4 else np.full(image.shape[1:], 255, np.uint8)
        crops, meta = [], []
        for y0 in range(0, alpha.shape[0] - s + 1, s):
            for x0 in range(0, alpha.shape[1] - s + 1, s):
                if (alpha[y0:y0 + s, x0:x0 + s] > 0).mean() >= 0.5:
                    crops.append(image[:, y0:y0 + s, x0:x0 + s])
                    meta.append({"img_path": self.img_paths[i], "y0": y0, "x0": x0})
        crops = torch.from_numpy(np.stack(crops)) if crops else torch.zeros(0, 3, s, s, dtype=torch.uint8)
        return crops, meta


def embed_flight(img_paths, size, batch, workers):
    """DINOv2 CLS embeddings of all windows of the given tiles (as background_pool.py)."""
    import timm
    import torch.nn.functional as F

    model = timm.create_model(DINO_MODEL, pretrained=True, num_classes=0).cuda().eval()
    cfg = timm.data.resolve_model_data_config(model)
    mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1)
    res = cfg["input_size"][-1]
    loader = torch.utils.data.DataLoader(FlightWindows(img_paths, size), batch_size=None, num_workers=workers)
    embs, metas = [], []
    with torch.no_grad():
        for n, (crops, meta) in enumerate(loader):
            for b in range(0, len(crops), batch):
                x = crops[b:b + batch].cuda().float().div(255)
                x = F.interpolate(x, size=(res, res), mode="bicubic", antialias=True, align_corners=False)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    embs.append(model((x.clamp(0, 1) - mean) / std).half().cpu())
            metas += meta
            if (n + 1) % 200 == 0:
                print(f"  tiles {n + 1}/{len(img_paths)}, {len(metas)} windows", flush=True)
    return torch.cat(embs).numpy(), pd.DataFrame(metas)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flight", required=True, help="<year>/<flight>, e.g. 2024/Basel_2_3")
    parser.add_argument("--species", nargs="+", required=True, help="stats names of the new species")
    parser.add_argument("--pool", default="../ai4good-neophytes-synthesis/results/background_pool",
                        help="output dir of background_pool.py (pool.csv, emb.npz)")
    parser.add_argument("--split-yaml", default="configs/data/split_cv3.yaml", help="the bases' training list")
    parser.add_argument("--stats-csv", default="../data/Neophytes/stats_imagewise.csv")
    parser.add_argument("--out-dir", default="results/matched_bg")
    parser.add_argument("--nn", type=int, default=1, help="source windows per target window")
    parser.add_argument("--min-valid", type=float, default=0.9, help="min valid share of a source window")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    year, flight = args.flight.split("/")
    os.makedirs(args.out_dir, exist_ok=True)
    stats = pd.read_csv(args.stats_csv)

    # %% target: all windows of the flight (images only), embedded once per flight
    emb_file = os.path.join(args.out_dir, f"emb_{flight}.npz")
    win_file = os.path.join(args.out_dir, f"windows_{flight}.csv")
    if os.path.exists(emb_file):
        t_emb, t_win = np.load(emb_file)["emb"], pd.read_csv(win_file)
        print(f"{flight}: loaded {len(t_win)} window embeddings from {emb_file}")
    else:
        tiles = stats[(stats["site"] == flight) & (stats["year"] == int(year))]["img_path"]
        print(f"{flight}: {len(tiles)} tiles (train, test, val)", flush=True)
        t_emb, t_win = embed_flight(tiles, args.size, args.batch, args.workers)
        np.savez(emb_file, emb=t_emb)
        t_win.to_csv(win_file, index=False)
        print(f"{flight}: {len(t_win)} windows -> {emb_file}")

    pool = pd.read_csv(os.path.join(args.pool, "pool.csv"))
    p_emb = np.load(os.path.join(args.pool, "emb.npz"))["emb"]
    with open(args.split_yaml) as f:
        train_dirs = [d.rstrip("/") + "/" for d in yaml.safe_load(f)["image_dir"]["train"]]
    in_train = pool["img_path"].str.startswith(tuple(train_dirs)) & (pool["valid_frac"] >= args.min_valid)
    t = torch.nn.functional.normalize(torch.from_numpy(t_emb).float().cuda(), dim=1)

    for sp in args.species:
        # %% source: the base's training folders, without any site that has the species
        sp_sites = set(stats.loc[stats[f"{sp}_px"] > 0, "site"].str.rsplit("_", n=1).str[0])
        src = pool[in_train & ~pool["site"].isin(sp_sites)]
        s = torch.nn.functional.normalize(torch.from_numpy(p_emb[src.index.to_numpy()]).float().cuda(), dim=1)
        sims, idx = [], []
        for b in range(0, len(t), 2048):
            v, i = (t[b:b + 2048] @ s.T).topk(args.nn, dim=1)
            sims.append(v.cpu()), idx.append(i.cpu())
        sims, idx = torch.cat(sims).numpy().ravel(), torch.cat(idx).numpy().ravel()

        # %% one row per matched source window, with its votes
        votes = pd.DataFrame({"row": idx, "sim": sims}).groupby("row").agg(count=("sim", "size"), sim=("sim", "mean"))
        out = src.iloc[votes.index].reset_index(drop=True)
        out["count"], out["sim"] = votes["count"].to_numpy(), votes["sim"].to_numpy()
        path = os.path.join(args.out_dir, f"{sp}_{flight}.csv")
        out.to_csv(path, index=False)
        top_sites = (out.groupby("site")["count"].sum() / out["count"].sum()).sort_values(ascending=False)
        print(f"{sp} @ {flight}: {len(src)} source windows of {src['site'].nunique()} sites "
              f"(left out: {', '.join(sorted(sp_sites))}); {len(t)} target windows -> {len(out)} distinct "
              f"matches, median cosine {np.median(sims):.3f}; votes per site: "
              + ", ".join(f"{k} {v:.0%}" for k, v in top_sites.head(6).items()) + f" -> {path}")


if __name__ == "__main__":
    main()
