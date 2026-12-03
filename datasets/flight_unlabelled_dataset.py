"""Unlabelled windows of the adapted flight, for species adaption with flight-PU.

A new species is labelled on k tiles of one flight. Every other tile of that flight is
available as an image, but without labels. The species covers well under 1% of a flight,
so nearly all of those pixels are background: they are the negatives the k tiles lack,
and they come from exactly the ground the adapted model is later run on.

This dataset draws random windows from those tiles. It never opens a mask file. Every
pixel of a window carries the mask value UNLABELLED; the model turns it into a training
target (background, or ignored if the pixel may be the new species), see
SegmentationModel._pu_targets.

A window has the same footprint as a training crop of the labelled tiles (an area share
`scale` of the tile, resized to `size`) and then runs through the same augmentations
without the crop step. Windows that are mostly empty orthophoto margin are redrawn.
"""

import os

import cv2
import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import Dataset

from datasets.neophyte_dataset import _tile_gsd_mm, _tile_month

# # mask value of a pixel without a label; distinct from every class id and from ignore_index (-1)
UNLABELLED = -2


class FlightUnlabelledDataset(Dataset):
    """`length` virtual samples (the index is ignored; each call draws a new window).

    Args:
        image_dirs: split folders of the adapted flight (each holds an images/ folder).
        exclude_files: image paths that must not be drawn (the labelled k tiles), matched
            by file name.
        transform: the train augmentations without the crop step.
        length: number of virtual samples.
        size: side of the returned window in pixels.
        scale: range of the window's area as a share of the tile (as the labelled crops).
        max_nodata_frac: a window with a larger share of empty pixels is redrawn.
    """

    def __init__(self, image_dirs, exclude_files, transform, length, size=512,
                 scale=(0.050, 0.075), max_nodata_frac=0.5, max_tries=10):
        self.transform, self.length, self.size = transform, length, size
        self.scale, self.max_nodata_frac, self.max_tries = tuple(scale), max_nodata_frac, max_tries
        self.rng = None  # per worker, created on first use

        excluded = {os.path.basename(f) for f in exclude_files}
        self.image_files = []
        for image_dir in image_dirs:
            for root, _, files in sorted(os.walk(os.path.join(image_dir, "images"))):
                self.image_files.extend(sorted(os.path.join(root, f) for f in files
                                               if f.lower().endswith(".tif") and f not in excluded))
        assert self.image_files, f"no unlabelled tiles found in {list(image_dirs)}"
        print(f"FlightUnlabelledDataset: {len(self.image_files)} unlabelled tiles "
              f"({len(excluded)} labelled tiles left out)")

    def __len__(self):
        return self.length

    def _window(self):
        """A random window of a random tile: (RGB uint8, share of empty pixels, GSD, path)."""
        path = self.image_files[self.rng.integers(len(self.image_files))]
        with rasterio.open(path) as src:
            side = int(round(np.sqrt(self.rng.uniform(*self.scale) * src.height * src.width)))
            side = min(side, src.height, src.width)
            window = Window(int(self.rng.integers(src.width - side + 1)),
                            int(self.rng.integers(src.height - side + 1)), side, side)
            image = np.ascontiguousarray(src.read([1, 2, 3], window=window).transpose(1, 2, 0))
            # # empty orthophoto margin: the alpha band, as dataset_stats.count_nodata
            nodata = float((src.dataset_mask(window=window) == 0).mean())
            gsd = _tile_gsd_mm(src)
        return image, nodata, gsd, path

    def __getitem__(self, idx):
        if self.rng is None:
            self.rng = np.random.default_rng(torch.initial_seed() % (1 << 32))
        for _ in range(self.max_tries):
            image, nodata, gsd, path = self._window()
            if nodata <= self.max_nodata_frac:
                break
        if image.shape[0] != self.size:
            image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_CUBIC)

        mask = np.zeros(image.shape[:2], dtype=np.int64)  # placeholder for the transform
        if self.transform:
            from utils.transform_utils import set_tile_context
            set_tile_context(self.transform, gsd=gsd, month=_tile_month(path))
            image = self.transform(image=image, mask=mask)["image"]
        return {"image": image, "mask": torch.full(tuple(image.shape[-2:]), UNLABELLED, dtype=torch.long),
                "meta": {}, "name": f"unlabelled:{path}"}
