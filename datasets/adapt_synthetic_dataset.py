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

Label: the background mask as the dataset reads it (254/255 -> ignore), the pasted pixels
get the class. The train augmentations then run without the crop step, since a background
window already has the crop size.
"""

import cv2
import numpy as np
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
                 size=512, sigma=2.0, scale_jitter=(0.9, 1.1), max_anchors=20000):
        assert mode in ("paste", "background"), mode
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

    def __getitem__(self, idx):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed() % (1 << 32))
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
