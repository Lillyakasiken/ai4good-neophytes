"""Synthetic training samples for species adaption (task 2): the new species cut from the
k labelled tiles and pasted onto matched source backgrounds, or those backgrounds alone.

Backgrounds: label-free windows of the base's source sites, matched to the windows of the
adapted flight by scripts/match_backgrounds.py; drawn with weight `count` (the number of
flight windows matched to it), so the mix follows the flight. The source sites have no
plant of the new species, so a background window is a true negative for it.

    mode 'paste'       a crop of one of the k tiles, anchored on a random pixel of the new
                       species, is scaled to the background GSD (x jitter), rotated by a
                       multiple of 90 degrees and flipped; its new-species pixels are pasted
                       onto the background window with a soft edge (Gaussian-blurred mask, as
                       synthesis.py of branch synthesis-experiments). The crop may cut a plant,
                       as a real training crop does, so large plants are not dropped. Only the
                       new species is pasted; other labels of the k tile stay behind.
    mode 'background'  the background window alone (against false positives).
    mode 'known'       a window of a labelled source tile, anchored on a plant of one of the
                       known species (species drawn uniformly, then a tile with it, then one
                       of its pixels): hard negatives that look like plants. Source tiles:
                       the base's training folders (split_yaml) without any site that has
                       the new species, as scripts/match_backgrounds.py. Labels as read;
                       RelabelKnown (below) turns the known species into background.

Label: the background mask as the dataset reads it (254/255 -> ignore), the pasted pixels
get the class. The train augmentations then run without the crop step, since a background
window already has the crop size.
"""

import cv2
import numpy as np
import yaml
import pandas as pd
import rasterio
import torch
from rasterio.windows import Window
from scipy import ndimage
from torch.utils.data import Dataset

from datasets.neophyte_dataset import _tile_month
from utils.utils import extract_dataset_name


class AdaptSyntheticDataset(Dataset):
    """`length` virtual samples (the index is ignored; each call draws a new one)."""

    def __init__(self, tiles, cls, backgrounds_csv, transform, length, mode, value_mapping=None,
                 size=512, sigma=2.0, scale_jitter=(0.9, 1.1), max_anchors=20000,
                 known=None, novel=None, stats_csv=None, split_yaml=None):
        assert mode in ("paste", "background", "known"), mode
        self.cls, self.transform, self.length, self.mode = int(cls), transform, length, mode
        self.value_mapping, self.size, self.sigma = value_mapping, size, sigma
        self.scale_jitter = tuple(scale_jitter)
        self.rng = None  # per worker, created on first use

        bg = pd.read_csv(backgrounds_csv)
        self.backgrounds = bg.reset_index(drop=True)
        self.bg_p = (bg["count"] / bg["count"].sum()).to_numpy()

        # # paste sources: per k tile its GSD, size and (a sample of) the new species' pixels
        self.sources = []
        if mode == "paste":
            rng = np.random.default_rng(0)
            for img_path, mask_path in tiles:
                with rasterio.open(mask_path) as src:
                    mask = self._map_mask(src.read(1).astype(np.int64), mask_path)
                yx = np.argwhere(mask == self.cls)
                if len(yx) == 0:
                    continue
                if len(yx) > max_anchors:
                    yx = yx[rng.choice(len(yx), max_anchors, replace=False)]
                with rasterio.open(img_path) as src:
                    gsd = abs(src.transform.a) * 1000.0
                self.sources.append({"img_path": img_path, "mask_path": mask_path, "gsd": gsd,
                                     "shape": mask.shape, "anchors": yx})
            assert self.sources, f"no tile with class {self.cls} to paste from"

        # # hard negatives: per known species (stats name -> class id) its source tiles
        self.known_tiles = {}
        if mode == "known":
            stats = pd.read_csv(stats_csv)
            with open(split_yaml) as f:
                train_dirs = tuple(d.rstrip("/") + "/" for d in yaml.safe_load(f)["image_dir"]["train"])
            novel_sites = set(stats.loc[stats[f"{novel}_px"] > 0, "site"].str.rsplit("_", n=1).str[0])
            src = stats[stats["img_path"].str.startswith(train_dirs)
                        & ~stats["site"].str.rsplit("_", n=1).str[0].isin(novel_sites)]
            for name, c in known.items():
                rows = src[src[f"{name}_px"] > 0]
                if len(rows):
                    self.known_tiles[int(c)] = list(zip(rows["img_path"], rows["mask_path"]))
            assert self.known_tiles, "no source tile with a known species"
            print(f"AdaptSyntheticDataset (known): {src['site'].str.rsplit('_', n=1).str[0].nunique()} source sites, "
                  "tiles per class " + ", ".join(f"{c}: {len(v)}" for c, v in sorted(self.known_tiles.items())))
            return
        print(f"AdaptSyntheticDataset ({mode}): {len(bg)} background windows of {bg['site'].nunique()} sites"
              + (f", class {self.cls} cut from {len(self.sources)} of {len(tiles)} tiles" if mode == "paste" else ""))

    def __len__(self):
        return self.length

    # %% reading
    def _map_mask(self, mask, path):
        """Same value mapping as NeophyteDataset (254/255 -> ignore)."""
        if self.value_mapping:
            mapping = self.value_mapping.get(extract_dataset_name(path, self.value_mapping.keys()))
            for old, new in (mapping or {}).items():
                mask[mask == int(old)] = new
        return mask

    def _read(self, img_path, mask_path, window):
        with rasterio.open(img_path) as src:
            image = np.ascontiguousarray(src.read([1, 2, 3], window=window).transpose(1, 2, 0))
            gsd = abs(src.transform.a) * 1000.0
        with rasterio.open(mask_path) as src:
            mask = self._map_mask(src.read(1, window=window).astype(np.int64), mask_path)
        return image, mask, gsd

    # %% paste
    def _cut(self, bg_gsd):
        """A crop of a k tile around a random new-species pixel, at the background GSD:
        (patch size x size x 3, alpha size x size bool)."""
        s = self.sources[self.rng.integers(len(self.sources))]
        ay, ax = s["anchors"][self.rng.integers(len(s["anchors"]))]
        H, W = s["shape"]
        side = int(round(self.size * bg_gsd / s["gsd"] * self.rng.uniform(*self.scale_jitter)))
        side = min(side, H, W)
        # # the anchor lies anywhere in the crop, the crop inside the tile
        y0 = int(self.rng.integers(max(0, ay - side + 1), min(ay, H - side) + 1))
        x0 = int(self.rng.integers(max(0, ax - side + 1), min(ax, W - side) + 1))
        image, mask, _ = self._read(s["img_path"], s["mask_path"], Window(x0, y0, side, side))
        patch = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_CUBIC)
        alpha = cv2.resize((mask == self.cls).astype(np.float32), (self.size, self.size),
                           interpolation=cv2.INTER_LINEAR) > 0.5
        k = int(self.rng.integers(4))
        patch, alpha = np.rot90(patch, k), np.rot90(alpha, k)
        if self.rng.random() < 0.5:
            patch, alpha = patch[:, ::-1], alpha[:, ::-1]
        return patch, alpha

    def _known(self):
        """A size x size window of a source tile around a random pixel of a known species."""
        c = list(self.known_tiles)[self.rng.integers(len(self.known_tiles))]
        img_path, mask_path = self.known_tiles[c][self.rng.integers(len(self.known_tiles[c]))]
        with rasterio.open(mask_path) as src:
            full = self._map_mask(src.read(1).astype(np.int64), mask_path)
        yx = np.argwhere(full == c)
        H, W = full.shape
        if len(yx) == 0:  # # stats and mask disagree: any window of the tile
            ay, ax = int(self.rng.integers(H)), int(self.rng.integers(W))
        else:
            ay, ax = yx[self.rng.integers(len(yx))]
        y0 = int(self.rng.integers(max(0, ay - self.size + 1), min(ay, H - self.size) + 1))
        x0 = int(self.rng.integers(max(0, ax - self.size + 1), min(ax, W - self.size) + 1))
        image, _, gsd = self._read(img_path, mask_path, Window(x0, y0, self.size, self.size))
        return image, full[y0:y0 + self.size, x0:x0 + self.size].copy(), gsd, img_path

    def __getitem__(self, idx):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed() % (1 << 32))
        if self.mode == "known":
            image, mask, bg_gsd, path = self._known()
            bg = {"img_path": path}
        else:
            bg = self.backgrounds.iloc[self.rng.choice(len(self.backgrounds), p=self.bg_p)]
            image, mask, bg_gsd = self._read(bg["img_path"], bg["mask_path"],
                                             Window(int(bg["x0"]), int(bg["y0"]), self.size, self.size))
        if self.mode == "paste":
            patch, alpha = self._cut(bg_gsd)
            a = np.clip(ndimage.gaussian_filter(alpha.astype(np.float32), self.sigma), 0, 1)[..., None]
            image = (a * patch + (1 - a) * image).round().astype(np.uint8)
            mask[alpha] = self.cls

        # %% same augmentations as the real samples (without the crop)
        if self.transform:
            from utils.transform_utils import set_tile_context
            set_tile_context(self.transform, gsd=bg_gsd, month=_tile_month(bg["img_path"]))
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]
        return {"image": image, "mask": torch.as_tensor(mask).long(), "meta": {},
                "name": f"{self.mode}:{bg['img_path']}"}


class RelabelKnown(Dataset):
    """Wraps a training dataset: every class except background, ignore and the new species
    becomes background, so the model learns the new species against everything else."""

    def __init__(self, dataset, cls):
        self.dataset, self.cls = dataset, int(cls)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        m = sample["mask"]
        sample["mask"] = torch.where((m > 0) & (m != self.cls), torch.zeros_like(m), m)
        return sample
