"""One 7-class PlantCLEF head for a task 1 cell, then the rest-of-flight score.

Frozen PlantCLEF ViT-B/14 (blocks 3/6/9/12 concatenated, 3072-d), BatchNorm + 1x1 conv
to the 7 classes. The head trains on the tiles in --tiles for --steps steps: the same
512 crops, inverse_image sampling, Focal loss and step count as the U-Net fine-tune
(configs/experiment/adapt_site_a1.yaml). It then scores every tile of the flight except
the ones in --excl (the cover draw and the 10 local background tiles).

Logs to the W&B project ai4good-neophytes under --name (flight, variant and draw, the
same data_name as the fine-tune): the training loss each step, and once the
rest-of-flight F1-avg-wo0, precision and recall. Writes
lightning_logs/pc_<name>/quantitative/metrics_semseg.json.

    python scripts/task1_plantclef.py --tiles <list> --excl <list> --steps 1740 \
        --seed 1 --year 2024 --flight Aarau_1_1 --name np_cv1_adapt_Aarau_1_1_a1k10_d1
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS = '/zfs/ai4good/groups/neophytes/zhixuan_li/pretrained/plantclef2024/vitd2pc24all_backbone_ema.pth'
TIMM_NAME = 'vit_base_patch14_reg4_dinov2.lvd142m'
WINDOW = 512
LR = 1e-3


def repo_root():
    """The queue runs this as a script, so the repo root is not on sys.path yet."""
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(root)
    if root not in sys.path:
        sys.path.insert(0, root)


def read_paths(path):
    with open(path) as f:
        return [os.path.normpath(l.strip()) for l in f if l.strip() and not l.startswith('#')]


def compose_train():
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=os.path.abspath('configs'), version_base=None):
        return compose(config_name='train', overrides=['data=neophytes_split_cv3_train_512'])


class ViTFeatures(nn.Module):
    """Concatenated outputs of blocks 3/6/9/12 on the stride-14 token grid."""

    def __init__(self, vit, block_indices=(2, 5, 8, 11)):
        super().__init__()
        self.vit = vit
        self.block_indices = list(block_indices)
        self.pad_to = self.vit.patch_embed.patch_size[0]
        self.out_channels = self.vit.embed_dim * len(block_indices)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.pad_to, 0, -h % self.pad_to))
        tokens = self.vit.forward_intermediates(x, indices=self.block_indices, norm=True,
                                                output_fmt='NCHW', intermediates_only=True)
        return torch.cat(tokens, dim=1)


def load_backbone():
    import timm
    vit = timm.create_model(TIMM_NAME, pretrained=False, num_classes=0, dynamic_img_size=True)
    vit.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    backbone = ViTFeatures(vit).cuda().eval()
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone


def make_head(in_channels, num_classes):
    return nn.Sequential(nn.BatchNorm2d(in_channels), nn.Conv2d(in_channels, num_classes, 1))


def pixel_logits(logits, x, pad_to):
    h, w = x.shape[-2:]
    hp, wp = h + (-h % pad_to), w + (-w % pad_to)
    return F.interpolate(logits, size=(hp, wp), mode='bilinear', align_corners=False)[..., :h, :w]


def folders_of(paths):
    return sorted({os.path.dirname(os.path.dirname(p)) for p in paths})


def make_dataset(cfg, image_dirs, transform, tiles=None, exclude=None):
    from datasets.neophyte_dataset import NeophyteDataset
    from omegaconf import OmegaConf

    d = cfg.data
    return NeophyteDataset(
        image_dirs, OmegaConf.to_container(d.classes, resolve=True), transform=transform,
        dataset_stats=d.dataset_stats, weighted_sampling=d.weighted_sampling if tiles else None,
        cap_quantile=d.cap_quantile, lift_quantile=d.lift_quantile, bg_fraction=d.bg_fraction,
        min_strat_images=d.min_strat_images, value_mapping=OmegaConf.to_container(d.value_mapping, resolve=True),
        ignore_index=d.ignore_index, load_auxiliary=False, load_dsm=False, load_dtm=False, load_ndsm=False,
        few_shot_k=10 if tiles else None, few_shot_mode='exact', few_shot_bg_k=0,
        few_shot_tiles=tiles, exclude_tiles=exclude)


def class_scores(conf):
    """Per-class scores. A species with no labelled pixels is missing, as in test.py.

    Counting that species as 0 when the model predicted it pulled F1-avg-wo0 down
    against the U-Net, which leaves it out of the mean.
    """
    tp = np.diag(conf).astype(np.float64)
    fp, fn = conf.sum(0) - tp, conf.sum(1) - tp
    has_gt = tp + fn > 0
    with np.errstate(invalid='ignore', divide='ignore'):
        f1 = np.where(has_gt, 2 * tp / (2 * tp + fp + fn), np.nan)
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = np.where(has_gt, tp / (tp + fn), np.nan)
    return {'F1': f1.tolist(), 'Precision': precision.tolist(), 'Recall': recall.tolist(),
            'F1-avg-wo0': float(np.nanmean(f1[1:])),
            'Precision-avg-wo0': float(np.nanmean(precision[1:])),
            'Recall-avg-wo0': float(np.nanmean(recall[1:]))}


def fit_head(backbone, loader, num_classes, ignore_index, steps, name):
    import segmentation_models_pytorch as smp
    import wandb

    head = make_head(backbone.out_channels, num_classes).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=LR * 0.01)
    criterion = smp.losses.FocalLoss(mode='multiclass', ignore_index=ignore_index)
    wandb.init(project='ai4good-neophytes', name=name,
               config={'steps': steps, 'lr': LR, 'tiles': len(loader.dataset), 'window': WINDOW})
    head.train()
    step = 0
    while step < steps:
        for batch in loader:
            if step >= steps:
                break
            x = batch['image'].cuda(non_blocking=True)
            y = batch['mask'].cuda(non_blocking=True).long()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                feats = backbone(x)
            loss = criterion(pixel_logits(head(feats.float()), x, backbone.pad_to), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            wandb.log({'train/loss': loss.item()}, step=step)
            if step % 50 == 0 or step == steps:
                print(f'{name} step {step}/{steps}, loss {loss.item():.4f}', flush=True)
    return head.eval()


def score_flight(backbone, head, loader, num_classes, ignore_index):
    from models.semseg_plm import merge_output_patches_to_image, patch_image_to_batch

    conf = torch.zeros(num_classes, num_classes, dtype=torch.long, device='cuda')
    head.eval()
    for batch in loader:
        x = batch['image'].cuda(non_blocking=True)
        y = batch['mask'].cuda(non_blocking=True).long()
        patches, num_patches, stride, pad = patch_image_to_batch(x, WINDOW)
        feats = []
        for i in range(0, patches.shape[0], 8):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                feats.append(backbone(patches[i:i + 8]).float())
        logits = pixel_logits(head(torch.cat(feats)), patches, backbone.pad_to)
        logits = merge_output_patches_to_image(logits, num_patches, WINDOW, stride,
                                               x.shape[0], x.shape[-1], pad)
        pred = logits.argmax(1)
        valid = y != ignore_index
        idx = (y[valid] * num_classes + pred[valid]).reshape(-1)
        conf += torch.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return class_scores(conf.cpu().numpy())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tiles', required=True)
    ap.add_argument('--excl', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--year', required=True)
    ap.add_argument('--flight', required=True)
    ap.add_argument('--name', required=True, help='W&B run name and output directory suffix')
    ap.add_argument('--check', action='store_true', help='build the training set and exit (no GPU)')
    args = ap.parse_args()
    repo_root()
    from scripts.wandb_compat import install as install_wandb_compat
    install_wandb_compat()

    out = os.path.join('lightning_logs', 'pc_' + args.name)
    metrics_path = os.path.join(out, 'quantitative', 'metrics_semseg.json')
    if os.path.isfile(metrics_path) and not args.check:
        print('Training finished')
        print(f'METRICS {metrics_path}')
        return

    from pytorch_lightning import seed_everything
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from utils.transform_utils import get_transforms

    from omegaconf import OmegaConf
    seed_everything(args.seed, workers=True)
    cfg = compose_train()
    OmegaConf.set_struct(cfg, False)
    d = cfg.data
    # # the same sampling as the fine-tune; the tile list already is the whole training set
    d.weighted_sampling = 'inverse_image'
    d.cap_quantile = None
    d.lift_quantile = 0.15
    d.bg_fraction = 0.10
    train_tf = get_transforms(d.train_transforms, d.transforms_additional_targets)
    test_tf = get_transforms(d.test_transforms, d.transforms_additional_targets)

    tiles = read_paths(args.tiles)
    train_ds = make_dataset(cfg, folders_of(tiles), train_tf, tiles=os.path.abspath(args.tiles))
    print(f'{args.name}: {len(train_ds)} training tiles, {args.steps} steps', flush=True)
    if len(train_ds) != len(tiles):
        raise RuntimeError(f'{len(train_ds)} tiles found for the {len(tiles)} listed')
    if args.check:
        return

    if not torch.cuda.is_available():
        raise RuntimeError('PlantCLEF training needs a GPU')
    num_classes = len(d.classes)
    if num_classes != 7:
        raise RuntimeError(f'expected 7 classes, got {num_classes}')

    os.makedirs(out, exist_ok=True)
    head_path = os.path.join(out, 'head.pt')
    backbone = load_backbone()
    if os.path.isfile(head_path):
        import wandb
        head = make_head(backbone.out_channels, num_classes).cuda()
        saved = torch.load(head_path, map_location='cpu', weights_only=False)
        head.load_state_dict(saved['state_dict'])
        head.eval()
        wandb.init(project='ai4good-neophytes', name=args.name, resume='allow')
    else:
        sampler = WeightedRandomSampler(train_ds.sample_weights, num_samples=len(train_ds), replacement=True)
        loader = DataLoader(train_ds, batch_size=8, sampler=sampler, num_workers=4,
                            persistent_workers=True, prefetch_factor=4, pin_memory=True)
        head = fit_head(backbone, loader, num_classes, d.ignore_index, args.steps, args.name)
        del loader
        torch.save({'state_dict': head.state_dict(),
                    'info': {'name': args.name, 'steps': args.steps, 'seed': args.seed,
                             'flight': args.flight, 'n_tiles': len(tiles), 'lr': LR}}, head_path)

    flight_root = os.path.normpath(f'../data/Neophytes/{args.year}/{args.flight}')
    flight_dirs = [os.path.join(flight_root, s) for s in ('train', 'test', 'val')
                   if os.path.isdir(os.path.join(flight_root, s))]
    score_ds = make_dataset(cfg, flight_dirs, test_tf, exclude=os.path.abspath(args.excl))
    score_loader = DataLoader(score_ds, batch_size=1, shuffle=False, num_workers=2)
    print(f'{args.name}: scoring {len(score_ds)} tiles', flush=True)
    result = score_flight(backbone, head, score_loader, num_classes, d.ignore_index)
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, 'w') as f:
        json.dump(result, f, indent=1)
    import wandb
    wandb.log({'F1-avg-wo0': result['F1-avg-wo0'], 'precision': result['Precision-avg-wo0'],
               'recall': result['Recall-avg-wo0']})
    wandb.finish()
    print(f"{args.name}: F1-avg-wo0 {result['F1-avg-wo0']:.3f}  "
          f"precision {result['Precision-avg-wo0']:.3f}  recall {result['Recall-avg-wo0']:.3f}")
    print('Training finished')
    print(f'METRICS {metrics_path}')


if __name__ == '__main__':
    main()
