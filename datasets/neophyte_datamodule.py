import os
from torch.utils.data import DataLoader, WeightedRandomSampler
import pytorch_lightning as pl

from datasets.neophyte_dataset import NeophyteDataset
from utils.utils import ensure_list_values


def resolve_val_subset(val_subset, few_shot_k, few_shot_mode, few_shot_bg_k):
    """Map the opt-in ``val_subset`` config onto the existing few-shot arguments.

    ``enabled: false`` (the default) leaves validation on the full val set.
    ``labelled: all`` keeps every tile that contains a neophyte and adds
    ``bg_k`` background-only tiles. ``labelled: <int>`` keeps that many tiles
    per class instead. This chooses which tiles are scored. It does not change
    how a metric is computed. An explicit ``val_few_shot_k`` is left alone
    unless the subset is enabled.
    """
    if val_subset is None:
        return few_shot_k, few_shot_mode, few_shot_bg_k
    enabled = val_subset["enabled"] if "enabled" in val_subset else True
    if not enabled:
        return few_shot_k, few_shot_mode, few_shot_bg_k
    labelled = val_subset["labelled"]
    bg_k = int(val_subset["bg_k"])
    if str(labelled) == "all":
        # mode 'all' returns every candidate when k is larger than the class
        new_k = 10**9
        described = "all labelled tiles"
    else:
        new_k = int(labelled)
        described = f"{new_k} tiles per class"
    print(f"val_subset: {described} plus {bg_k} background tiles. "
          f"Tiles left out are not scored, so false positives there stay invisible.")
    return new_k, "all", bg_k


def _has_elevation(image_dirs):
    """True if any of the given image dirs has a non-empty 'dsm' subfolder."""
    dirs = [image_dirs] if isinstance(image_dirs, str) else list(image_dirs)
    for d in dirs:
        dsm_dir = os.path.join(d, "dsm")
        if os.path.isdir(dsm_dir) and any(
            f.lower().endswith(".tif") for f in os.listdir(dsm_dir)
        ):
            return True
    return False

class NeophyteDataModule(pl.LightningDataModule):
    def __init__(self, image_dirs, classes, transform_train, transform_val, transform_test, dsm_transform=False, ndsm_transform=False, dataset_stats=None, weighted_sampling=False, cap_quantile=None, lift_quantile=None, bg_fraction=None, min_strat_images=10, value_mapping=None, ignore_index=-1, load_auxiliary=False, load_dsm=False, load_dtm=False, load_ndsm=False, few_shot_k=None, few_shot_mode='max_px_site_pheno', few_shot_bg_k=100, few_shot_species=None, train_site=None, max_nodata_frac=None, val_few_shot_k=None, val_few_shot_mode='all', val_few_shot_bg_k=0, val_subset=None, pick_few_shot_k=10, pick_few_shot_mode='max_px_site_pheno', pick_few_shot_bg_k=0, load_into_ram=False, batch_size_train=16, batch_size_val=16, batch_size_test=16, num_workers=4, train_stages=None, stage_apply_val=True, novel=None, exclude_flights=None, novel_fraction=None, few_shot_tiles=None, exclude_tiles=None):
        super().__init__()
        self.image_dirs = ensure_list_values(image_dirs)
        self.classes = classes
        self.transform_train = transform_train
        self.transform_val = transform_val
        self.transform_test = transform_test
        self.dsm_transform = dsm_transform
        self.ndsm_transform = ndsm_transform
        self.dataset_stats = dataset_stats
        self.weighted_sampling = weighted_sampling
        self.cap_quantile = cap_quantile
        self.lift_quantile = lift_quantile
        self.bg_fraction = bg_fraction
        self.min_strat_images = min_strat_images
        self.value_mapping = value_mapping
        self.ignore_index = ignore_index
        self.load_auxiliary = load_auxiliary
        self.load_dsm = load_dsm
        self.load_dtm = load_dtm
        self.load_ndsm = load_ndsm
        self.few_shot_k = few_shot_k
        self.few_shot_mode = few_shot_mode
        self.few_shot_bg_k = few_shot_bg_k
        self.few_shot_species = few_shot_species
        self.train_site = train_site or None
        self.train_stages = train_stages
        self.stage_apply_val = bool(stage_apply_val)
        self.few_shot_tiles = few_shot_tiles  # few_shot_mode=exact: file of the training tiles
        self.exclude_tiles = exclude_tiles    # test set only: file of tiles to leave out
        self.max_nodata_frac = max_nodata_frac
        self.val_few_shot_k, self.val_few_shot_mode, self.val_few_shot_bg_k = resolve_val_subset(
            val_subset, val_few_shot_k, val_few_shot_mode, val_few_shot_bg_k)
        self.pick_few_shot_k = pick_few_shot_k
        self.pick_few_shot_mode = pick_few_shot_mode
        self.pick_few_shot_bg_k = pick_few_shot_bg_k
        self.batch_size_train = batch_size_train
        self.batch_size_val = batch_size_val
        self.batch_size_test = batch_size_test
        self.num_workers = num_workers
        self.load_into_ram = load_into_ram
        self.novel = novel
        self.novel_fraction = novel_fraction
        self.sampler = None
        names = [str(name) for name in (exclude_flights or []) if str(name)]
        if novel is not None:
            from utils.novel_split import _settings
            _species, _flights, _mode, _stage, extra, place = _settings(novel)
            names.extend(name for name in extra if name not in names)
            names.extend(
                folder for folder, role in place.items()
                if role == "excluded" and folder not in names
            )
        self.exclude_flights = names

    def setup(self, stage=None):
        # Initialize Datasets
        if stage == "fit" and not hasattr(self, "train_dataset") or stage is None:
            # # Train dataset
            self.train_dataset = NeophyteDataset(self.image_dirs.train, self.classes, transform=self.transform_train, dsm_transform=self.dsm_transform, ndsm_transform=self.ndsm_transform, dataset_stats=self.dataset_stats, weighted_sampling=self.weighted_sampling, cap_quantile=self.cap_quantile, lift_quantile=self.lift_quantile, bg_fraction=self.bg_fraction, min_strat_images=self.min_strat_images, value_mapping=self.value_mapping, ignore_index=self.ignore_index, load_auxiliary=self.load_auxiliary, load_dsm=self.load_dsm, load_dtm=self.load_dtm, load_ndsm=self.load_ndsm, few_shot_k=self.few_shot_k, few_shot_mode=self.few_shot_mode, few_shot_bg_k=self.few_shot_bg_k, few_shot_species=self.few_shot_species, train_site=self.train_site, max_nodata_frac=self.max_nodata_frac, load_into_ram=self.load_into_ram, preload_workers=self.num_workers, train_stages=self.train_stages, novel=self.novel, exclude_flights=self.exclude_flights, few_shot_tiles=self.few_shot_tiles)
            # # Val dataset. val_few_shot_k restricts it to labelled images, which makes
            # # validation much faster but also removes every background-only tile -- see
            # # the note in configs/data/data.yaml before switching it on.
            # # Always load the stage band here. The per-stage metrics are logged every
            # # validation epoch, and the training set stays on load_auxiliary.
            val_stages = self.train_stages if self.stage_apply_val else None
            self.val_dataset = NeophyteDataset(self.image_dirs.val, self.classes, transform=self.transform_val, dsm_transform=self.dsm_transform, ndsm_transform=self.ndsm_transform, dataset_stats=self.dataset_stats, value_mapping=self.value_mapping, ignore_index=self.ignore_index, load_auxiliary=True, load_dsm=self.load_dsm, load_dtm=self.load_dtm, load_ndsm=self.load_ndsm, few_shot_k=self.val_few_shot_k, few_shot_mode=self.val_few_shot_mode, few_shot_bg_k=self.val_few_shot_bg_k, few_shot_species=self.few_shot_species, train_site=self.train_site, load_into_ram=self.load_into_ram, preload_workers=self.num_workers, train_stages=val_stages, novel=self.novel, exclude_flights=self.exclude_flights)
            self.data_dims = self.train_dataset[0]['image'].shape
            # Initialize WeightedRandomSampler (only for train dataset)
            if self.weighted_sampling:
                self.sampler = WeightedRandomSampler(self.train_dataset.sample_weights, num_samples=len(self.train_dataset), replacement=True)
            if self.novel_fraction:
                from utils.novel_split import _settings
                species = _settings(self.novel)[0]
                weights = self.train_dataset.novel_sample_weights(species, self.novel_fraction)
                self.sampler = WeightedRandomSampler(weights, num_samples=len(self.train_dataset), replacement=True)
        if stage == "test" or stage is None:
            # Initialize Datasets
            # # Same for the test pass at the end of training (test_phenology on W&B).
            # score_extras stays on for an ordinary test. A novel-species test
            # turns it off so the mask's stage bands are not read for a pass
            # that does not score them.
            load_auxiliary = True if getattr(self, "score_extras", True) else self.load_auxiliary
            self.test_dataset = NeophyteDataset(self.image_dirs.test, self.classes, transform=self.transform_test, dsm_transform=self.dsm_transform, ndsm_transform=self.ndsm_transform, dataset_stats=self.dataset_stats, value_mapping=self.value_mapping, ignore_index=self.ignore_index, load_auxiliary=load_auxiliary, load_dsm=self.load_dsm, load_dtm=self.load_dtm, load_ndsm=self.load_ndsm, return_dsm_dtm=True, exclude_flights=self.exclude_flights, exclude_tiles=self.exclude_tiles)
            # Load ndsm for qualitative plots when elevation data is available; for
            # RGB-only datasets (no dsm/ folder) fall back to RGB+mask only so the
            # pick still works (save_model_predictions drops the ndsm column itself).
            # return_dsm_dtm keeps dsm/dtm in the batch alongside ndsm so models that
            # need those channels still work.
            pick_load_ndsm = _has_elevation(self.image_dirs.test)
            self.pick_dataset = NeophyteDataset(self.image_dirs.test, self.classes, transform=self.transform_test, dsm_transform=self.dsm_transform, ndsm_transform=self.ndsm_transform, dataset_stats=self.dataset_stats, value_mapping=self.value_mapping, ignore_index=self.ignore_index, load_auxiliary=self.load_auxiliary, load_dsm=self.load_dsm, load_dtm=self.load_dtm, load_ndsm=pick_load_ndsm, few_shot_k=self.pick_few_shot_k, few_shot_mode=self.pick_few_shot_mode, few_shot_bg_k=self.pick_few_shot_bg_k, return_dsm_dtm=True, exclude_flights=self.exclude_flights, exclude_tiles=self.exclude_tiles)
            self.data_dims = self.test_dataset[0]['image'].shape

    # you could each add: multiprocessing_context='fork', persistent_workers=True, timeout=120
    def _loader_kwargs(self):
        """DataLoader options affecting throughput only, never the data itself.

        Each worker builds a whole batch and batches are yielded in worker order,
        so one expensive batch stalls the pipeline while other workers idle. A
        deeper prefetch queue absorbs that, which matters whenever the cost of an
        augmentation varies from sample to sample.
        """
        if self.num_workers == 0:                      # both need worker processes
            return {}
        return dict(persistent_workers=True, prefetch_factor=4, pin_memory=True)

    def train_dataloader(self):
        if self.sampler is not None:
            return DataLoader(self.train_dataset, sampler=self.sampler, batch_size=self.batch_size_train, num_workers=self.num_workers, **self._loader_kwargs()) # shuffling automatically in sampler
        else:
            return DataLoader(self.train_dataset, batch_size=self.batch_size_train, shuffle=True, num_workers=self.num_workers, **self._loader_kwargs())

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size_val, shuffle=False, num_workers=self.num_workers, **self._loader_kwargs())

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size_test, shuffle=False, num_workers=self.num_workers)
    
    def pick_dataloader(self):
        return DataLoader(self.pick_dataset, batch_size=self.batch_size_test, shuffle=False, num_workers=self.num_workers)
