"""PyTorch-Lightning module for semantic segmentation of neophytes.

``SegmentationModel`` wraps an architecture from segmentation-models-pytorch (SMP)
and adds the pieces this project needs:

- optional fusion of an auxiliary elevation channel (DSM / DTM / nDSM), either by
  concatenating it to the RGB input or by injecting it into a pretrained RGB
  encoder at every scale (``ElevationFusion``),
- patch-wise inference for transformer encoders whose positional embedding fixes
  the input size,
- the usual train/val/test metrics (macro accuracy, IoU, F1, AUROC + per-class F1),
- per-stage mean recall and error shares on val and test, when the batch carries
  a phenology band (``val_phenology/<metric>/<stage>/mean``). The per-species grid
  is one W&B table, ``val_phenology/breakdown``.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pytorch_lightning as pl
import segmentation_models_pytorch as smp

from torchmetrics.classification import (
    MulticlassAccuracy, MulticlassAUROC, MulticlassF1Score, MulticlassJaccardIndex,
    MulticlassStatScores,
)

from models.vit_encoder import ViTUnet
from utils.eval_utils import (
    phenology_breakdown, phenology_scalar_dict, phenology_stage_keys,
    phenology_table_rows, restore_compact_labels, update_phenology_counts,
)
from utils.scheduler_utils import get_scheduler


class ElevationFusion(nn.Module):
    """Multi-scale fusion of an auxiliary input (DSM/DTM/nDSM) into encoder features.

    For every encoder stage the auxiliary input is resampled to that stage's
    resolution and projected to a per-channel scale and shift, which modulate the
    encoder features (FiLM-style): ``feat * (1 + gamma) + beta``.

    The theoretical advantage over concatenation is that the RGB encoder keeps its
    pretrained weights: the first conv still sees three channels, whereas a
    concatenated fourth channel changes its shape and throws those weights away.
    The last BatchNorm is zero-initialised, so at the start of training the fusion
    contributes exactly nothing and the model behaves like the RGB baseline.
    Whether that translates into better scores is an empirical question -- both
    modes are available (``fusion_mode``) so they can be compared.
    """

    def __init__(self, aux_channels, encoder_out_channels):
        super().__init__()
        self.projections = nn.ModuleList()
        for i, ch in enumerate(encoder_out_channels):
            if i == 0 or ch == 0:
                # Skip stage 0 (raw input) and dummy stages with 0 channels (e.g. MiT encoders)
                self.projections.append(None)
            else:
                hidden = max(aux_channels * 4, 16)
                bn = nn.BatchNorm2d(2 * ch)
                nn.init.zeros_(bn.weight)  # zero-init gamma: fusion adds nothing at start
                self.projections.append(nn.Sequential(
                    nn.Conv2d(aux_channels, hidden, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(hidden, 2 * ch, kernel_size=1, bias=False),
                    bn,
                ))

    def forward(self, aux, encoder_features):
        fused = []
        for feat, proj in zip(encoder_features, self.projections):
            if proj is None:
                fused.append(feat)
            else:
                h, w = feat.shape[2:]
                aux_down = F.interpolate(aux, size=(h, w), mode='bilinear', align_corners=False)
                gamma, beta = proj(aux_down).chunk(2, dim=1)
                fused.append(feat * (1 + gamma) + beta)
        return fused

    def get_fusion_scales(self):
        """Mean absolute BN weight per active stage -- a proxy for how much the
        model actually leans on elevation at that scale. Logged during training."""
        return {f"elev_fusion_scale_stage{i}": proj[-1].weight.abs().mean().item()
                for i, proj in enumerate(self.projections) if proj is not None}


class SegmentationModel(pl.LightningModule):
    """Lightning wrapper around an SMP segmentation network.

    Args:
        model: SMP architecture name, e.g. ``Unet``, ``DeepLabV3+``, ``SegFormer``.
        encoder_name: SMP/timm encoder, e.g. ``mit_b2`` or ``tu-resnet50``.
        img_size: training crop size; only used when ``patch_2_img_size`` is set.
        num_classes: number of classes including background.
        learning_rate: initial LR of the optimizer.
        in_channels: dict of input name -> channel count, e.g.
            ``{'image': 3, 'ndsm': 1}``. The keys must exist in the batch.
        fusion_mode: ``concat`` (all channels into the encoder, pretrained stem is
            re-initialised) or ``stem`` (RGB encoder untouched, auxiliary fused via
            :class:`ElevationFusion`).
        patch_2_img_size: if True, inputs larger than ``img_size`` are split into
            overlapping patches, pushed through the model and stitched back
            together. Needed for encoders with a fixed positional embedding.
        phenology_names: the three stage names, band values 1, 2, 3. Hyphens are
            turned into underscores for the log keys.
        class_names: one key per class index, background first (``stats_name``).
        phenology_min_px: cells with fewer labelled pixels are not logged as scores.
        head_lr, decoder_lr: learning rates of the segmentation head and the decoder
            (None = ``learning_rate``), e.g. 10x for a newly initialised output row.
        freeze_encoder: if True the encoder's weights stay fixed (no gradient, kept in
            eval mode, so dropout / drop-path are off); only decoder and head train.
    """

    def __init__(self, model, encoder_name, img_size, num_classes, learning_rate,
                 in_channels=None, ignore_index=-1, optimizer='AdamW', lr_scheduler=None,
                 loss='CE', weight=None, patch_2_img_size=False, fusion_mode='concat',
                 phenology_names=None, class_names=None, phenology_min_px=10000,
                 head_lr=None, decoder_lr=None, freeze_encoder=False):
        super().__init__()
        self.save_hyperparameters()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.fusion_mode = fusion_mode

        # # Determine encoder input channels based on fusion mode
        if fusion_mode == 'stem':
            # RGB-only encoder (preserves pretrained weights), aux fused via ElevationFusion
            num_channels = in_channels.get('image', 3)
            aux_channels = sum(v for k, v in in_channels.items() if k != 'image')
        else:
            # Default: concatenate all channels as input
            num_channels = sum(in_channels.values())

        # # Load model architecture
        smp_models = {
            'Unet': smp.Unet, 'Unet++': smp.UnetPlusPlus, 'DeepLabV3+': smp.DeepLabV3Plus,
            'SegFormer': smp.Segformer, 'DPT': smp.DPT, 'UPerNet': smp.UPerNet,
            'MAnet': smp.MAnet, 'PAN': smp.PAN,
        }
        if model not in smp_models:
            raise ValueError(f"Unknown model '{model}'. Available: {sorted(smp_models)} "
                             f"(many more exist in segmentation-models-pytorch).")
        # Plain ViTs (DINOv2, PlantCLEF 2024) come from timm via models/vit_encoder.py.
        # encoder_weights_path is dropped on load_from_checkpoint (not an __init__ arg);
        # the fine-tuned backbone is filled from the checkpoint state dict.
        if encoder_name.startswith('vit_'):
            if model != 'Unet' or num_channels != 3:
                raise ValueError("ViT encoders support model=Unet with RGB input only; "
                                 "add elevation with fusion_mode=stem.")
            self.model = ViTUnet(encoder_name, num_classes)
        else:
            self.model = smp_models[model](encoder_name=encoder_name, in_channels=num_channels,
                                           classes=num_classes)

        # # Build elevation fusion module when using stem fusion
        self.elevation_fusion = None
        if fusion_mode == 'stem' and aux_channels > 0:
            self.elevation_fusion = ElevationFusion(aux_channels, self.model.encoder.out_channels)

        # # frozen encoder: only decoder and head train
        if freeze_encoder:
            for param in self.model.encoder.parameters():
                param.requires_grad = False
            print(f'Encoder frozen; trainable params: '
                  f'{sum(p.numel() for p in self.parameters() if p.requires_grad):,}')

        # # Loss
        if weight:
            weight = torch.tensor(weight)
        if loss == 'CE':
            self.criterion = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index)
        elif loss == 'Focal':
            # down-weights easy pixels; the background class dominates by orders of magnitude
            self.criterion = smp.losses.FocalLoss(mode='multiclass', ignore_index=ignore_index)
        else:
            raise ValueError(f"Unknown loss '{loss}'. Available: CE, Focal.")

        # # Metrics
        for split in ["train", "val", "test"]:
            setattr(self, f"{split}_acc", MulticlassAccuracy(num_classes=num_classes, average='macro', ignore_index=ignore_index))
            setattr(self, f"{split}_iou", MulticlassJaccardIndex(num_classes=num_classes, average='macro', ignore_index=ignore_index))
            setattr(self, f"{split}_f1", MulticlassF1Score(num_classes=num_classes, average='macro', ignore_index=ignore_index))
            setattr(self, f"{split}_auc", MulticlassAUROC(num_classes=num_classes, average='macro', ignore_index=ignore_index, thresholds=5))
            setattr(self, f"{split}_f1_per_class", MulticlassF1Score(num_classes=num_classes, average=None, ignore_index=ignore_index))
            # # per-class tp/fp/fn for the species F1 (see species_f1)
            setattr(self, f"{split}_stats", MulticlassStatScores(num_classes=num_classes, average=None, ignore_index=ignore_index))

        # # Per-stage counters. CPU tensors on purpose: validation runs under
        # # inference mode, and these must stay ordinary tensors so they can be
        # # updated and are not written into the checkpoint.
        self.phenology_stage_names = phenology_stage_keys(phenology_names)
        if class_names is None:
            class_names = [f"class_{i}" for i in range(num_classes)]
        if len(class_names) != num_classes:
            raise ValueError(f"class_names has length {len(class_names)}, expected {num_classes}")
        self.phenology_class_names = list(class_names)
        self.phenology_min_px = int(phenology_min_px)
        # Set for a novel-species fine-tune. The checkpoint then follows this
        # class instead of the mean of whichever species happen to be in val.
        self.novel_class_index = None
        # Decoder and output layer learning rate relative to the encoder.
        self.head_lr_mult = 1.0
        for split in ("val", "test"):
            setattr(self, f"{split}_pheno_counts",
                    torch.zeros(num_classes, len(self.phenology_stage_names), num_classes, dtype=torch.long))
        self._pheno_seen = {"val": False, "test": False}

    # -------------------------------------------------------------------------
    # setup
    # -------------------------------------------------------------------------
    def set_patch_2_img_size(self, new_patch_2_img_size):
        self.hparams.patch_2_img_size = new_patch_2_img_size

    def train(self, mode=True):
        # # a frozen encoder stays in eval mode (no dropout / drop-path)
        super().train(mode)
        if mode and self.hparams.get('freeze_encoder'):
            self.model.encoder.eval()
        return self

    def load_init_state_dict(self, state_dict):
        """Load weights from a checkpoint that may have fewer output classes.

        Extra output rows (for a new species) start as the mean of the
        checkpoint's species rows, background excluded. Call
        :meth:`seed_class_head` afterwards when a fine-tune restarts that row.
        """
        state = dict(state_dict)
        key_w = "model.segmentation_head.0.weight"
        key_b = "model.segmentation_head.0.bias"
        if key_w in state:
            k = int(state[key_w].shape[0])
            if k > self.num_classes:
                raise ValueError(
                    f"checkpoint has {k} output classes, model has {self.num_classes}"
                )
            if k < self.num_classes:
                weight = self.model.segmentation_head[0].weight.data.clone()
                bias = self.model.segmentation_head[0].bias.data.clone()
                weight[:k] = state[key_w]
                bias[:k] = state[key_b]
                mean_w = state[key_w][1:].mean(dim=0, keepdim=True)
                mean_b = state[key_b][1:].mean()
                for index in range(k, self.num_classes):
                    weight[index] = mean_w
                    bias[index] = mean_b
                state[key_w] = weight
                state[key_b] = bias
                print(
                    f"Output layer grown from {k} to {self.num_classes} classes "
                    f"(new rows = mean of the checkpoint species)"
                )
        self.load_state_dict(state)

    def seed_class_head(self, index, mode="mean"):
        """Restart one class of the output layer.

        ``mean`` copies the average of the other species, background excluded.
        ``random`` draws small weights and sets the bias to 0. Returns the
        old and new bias.
        """
        if mode not in ("mean", "random"):
            raise ValueError("head init must be 'mean' or 'random'")
        conv = self.model.segmentation_head[0]
        with torch.no_grad():
            old_bias = float(conv.bias[index])
            if mode == "random":
                nn.init.kaiming_normal_(conv.weight[index:index + 1], nonlinearity="linear")
                conv.bias[index] = 0
            else:
                rows = [i for i in range(1, conv.out_channels) if i != index]
                conv.weight[index] = conv.weight[rows].mean(dim=0)
                conv.bias[index] = conv.bias[rows].mean()
        return old_bias, float(conv.bias[index])

    def _param_groups(self):
        lr = self.hparams.learning_rate
        mult = float(self.head_lr_mult or 1.0)
        if mult == 1.0:
            return self.parameters()
        encoder = list(self.model.encoder.parameters())
        ids = {id(param) for param in encoder}
        rest = [param for param in self.parameters() if id(param) not in ids]
        return [{"params": encoder, "lr": lr}, {"params": rest, "lr": lr * mult}]

    def _absolute_lr_groups(self):
        """Head and decoder at their own learning rates. A frozen encoder is left out.

        ``head_lr`` and ``decoder_lr`` are absolute rates. None means the optimizer
        default (``learning_rate``). A new output row needs the larger rate to rise
        above background.
        """
        lrs = {'model.segmentation_head.': self.hparams.get('head_lr'),
               'model.decoder.': self.hparams.get('decoder_lr')}
        groups = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                prefix = next((k for k, lr in lrs.items() if lr and name.startswith(k)), None)
                groups.setdefault(prefix, []).append(param)
        return [{'params': ps, 'lr': lrs[k]} if k else {'params': ps} for k, ps in groups.items()]

    def configure_optimizers(self):
        # Absolute head/decoder rates (adaption) take precedence over head_lr_mult.
        if self.hparams.get('head_lr') or self.hparams.get('decoder_lr'):
            params = self._absolute_lr_groups()
        else:
            params = self._param_groups()
        if self.hparams.optimizer == 'Adam':
            optimizer = optim.Adam(params, lr=self.hparams.learning_rate)
        elif self.hparams.optimizer == 'AdamW':
            optimizer = optim.AdamW(params, lr=self.hparams.learning_rate)
        else:
            raise ValueError(f"Unknown optimizer '{self.hparams.optimizer}'. Available: Adam, AdamW.")
        if self.hparams.lr_scheduler:
            scheduler = get_scheduler(optimizer, self.hparams.lr_scheduler)
            interval = self.hparams.lr_scheduler.get("interval", "epoch")
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": interval}}
        return optimizer

    # -------------------------------------------------------------------------
    # forward
    # -------------------------------------------------------------------------
    def prepare_inputs(self, batch):
        """Split a batch into (main input, auxiliary input) according to fusion_mode.

        Returns ``(input_tensor, aux_tensor_or_None)``.
        """
        if self.fusion_mode == 'stem':
            rgb = batch['image']
            aux_parts = [batch[k] for k in self.in_channels if k != 'image']
            aux = torch.cat(aux_parts, dim=1) if aux_parts else None
            return rgb, aux
        if self.in_channels:
            inputs = []
            for key in self.in_channels:
                if key not in batch:
                    raise KeyError(f"Expected key '{key}' in batch but not found.")
                inputs.append(batch[key])
            return torch.cat(inputs, dim=1), None
        return batch['image'], None

    def _forward_stem(self, rgb, aux):
        """RGB through the pretrained encoder, auxiliary fused at every scale."""
        features = self.model.encoder(rgb)
        if self.elevation_fusion is not None and aux is not None:
            features = self.elevation_fusion(aux, features)
        decoder_output = self.model.decoder(features)
        return self.model.segmentation_head(decoder_output)

    def _forward_with_patches(self, x, aux=None, patch_batch_size=4):
        batch_size, channels, img_size, _ = x.shape
        patches, num_patches, stride, pad = patch_image_to_batch(x, self.hparams.img_size)
        aux_patches = patch_image_to_batch(aux, self.hparams.img_size)[0] if aux is not None else None

        # Score windows in small stacks so a full-tile OOM retry still fits.
        outputs = []
        for start in range(0, patches.shape[0], patch_batch_size):
            end = start + patch_batch_size
            chunk = patches[start:end]
            aux_chunk = None if aux_patches is None else aux_patches[start:end]
            if self.fusion_mode == 'stem':
                outputs.append(self._forward_stem(chunk, aux_chunk))
            else:
                outputs.append(self.model(chunk))
        output_patches = torch.cat(outputs, dim=0)
        return merge_output_patches_to_image(output_patches, num_patches, self.hparams.img_size,
                                             stride, batch_size, img_size, pad)

    def _forward(self, x, aux=None):
        """Raw logits -- no final activation, the losses apply their own."""
        if x.shape[-1] != self.hparams.img_size and self.hparams.patch_2_img_size:
            return self._forward_with_patches(x, aux)
        if self.fusion_mode == 'stem':
            return self._forward_stem(x, aux)
        return self.model(x)

    def forward(self, x, aux=None):
        """Inference forward: per-pixel class probabilities (B, K, H, W)."""
        return torch.softmax(self._forward(x, aux), dim=1)

    # -------------------------------------------------------------------------
    # train / val / test
    # -------------------------------------------------------------------------
    def _step(self, batch, stage):
        # Labels arrive as int8/uint8. This casts them back, on device, to the
        # long/float tensors the loss and the metrics have always seen.
        restore_compact_labels(batch)
        masks = batch['mask']
        inputs, aux = self.prepare_inputs(batch)
        logits = self._forward(inputs, aux)
        loss = self.criterion(logits, masks.long())
        preds = torch.argmax(logits, dim=1)

        self.log(f'{stage}_loss', loss, on_step=stage == 'train', on_epoch=True,
                 prog_bar=True, batch_size=inputs.shape[0])
        getattr(self, f"{stage}_acc").update(preds.detach(), masks.detach())
        getattr(self, f"{stage}_iou").update(preds.detach(), masks.detach())
        getattr(self, f"{stage}_f1").update(preds.detach(), masks.detach())
        getattr(self, f"{stage}_auc").update(logits.detach(), masks.detach().long())
        getattr(self, f"{stage}_f1_per_class").update(preds.detach(), masks.detach())
        getattr(self, f"{stage}_stats").update(preds.detach(), masks.detach())
        if stage in ("val", "test") and "phenology" in batch:
            self._accumulate_phenology(stage, preds, masks, batch["phenology"])
        return loss

    def _accumulate_phenology(self, stage, preds, masks, phenology):
        """Count label pixels by species, stage and predicted class. No grad."""
        if not torch.is_tensor(phenology):
            phenology = torch.as_tensor(phenology, device=preds.device)
        phenology = phenology.to(device=preds.device).long()
        if phenology.shape != masks.shape and phenology.ndim == masks.ndim + 1 and phenology.shape[1] == 1:
            phenology = phenology[:, 0]
        if phenology.shape != masks.shape:
            raise ValueError(f"phenology shape {tuple(phenology.shape)} != mask shape {tuple(masks.shape)}")
        update_phenology_counts(getattr(self, f"{stage}_pheno_counts"), preds.detach(), masks.detach(), phenology)
        self._pheno_seen[stage] = True

    def _log_phenology(self, stage):
        """Log stage means, and one species-by-stage table on W&B.

        Skipped when the batch had no stage band. The table goes out with
        ``commit=False`` so it stays on the same step as the means Lightning logs.
        """
        if not self._pheno_seen.get(stage):
            return
        counts = getattr(self, f"{stage}_pheno_counts")
        breakdown = phenology_breakdown(counts, self.phenology_stage_names,
                                        self.phenology_class_names, self.phenology_min_px)
        prefix = f"{stage}_phenology"
        for key, value in phenology_scalar_dict(prefix, breakdown).items():
            self.log(key, value, prog_bar=False)
        self._log_phenology_table(prefix, breakdown)
        counts.zero_()
        self._pheno_seen[stage] = False

    def _log_phenology_table(self, prefix, breakdown):
        experiment = getattr(getattr(self, "logger", None), "experiment", None)
        if type(experiment).__module__.split(".")[0] != "wandb":
            return
        import wandb
        columns, rows = phenology_table_rows(breakdown)
        experiment.log({f"{prefix}/breakdown": wandb.Table(columns=columns, data=rows)}, commit=False)

    @staticmethod
    def species_f1(stats):
        """Mean F1 over the species, background (class 0) excluded.

        Same definition as ``F1-avg-wo0`` in test.py: a class that neither occurs nor
        is predicted has no F1 (nan) and is left out of the mean. ``val_f1`` instead
        averages over all classes including background, whose F1 sits at ~0.999 and
        hides how well the species themselves are segmented.
        """
        tp, fp, fn = stats[:, 0].float(), stats[:, 1].float(), stats[:, 3].float()
        denom = 2 * tp + fp + fn
        f1 = torch.where(denom > 0, 2 * tp / denom.clamp(min=1), torch.full_like(tp, float('nan')))
        return torch.nanmean(f1[1:])

    def _epoch_end(self, stage, prog_bar=True):
        self.log_dict({
            f"{stage}_acc": getattr(self, f"{stage}_acc").compute(),
            f"{stage}_iou": getattr(self, f"{stage}_iou").compute(),
            f"{stage}_f1": getattr(self, f"{stage}_f1").compute(),
            f"{stage}_f1_species": self.species_f1(getattr(self, f"{stage}_stats").compute()),
            f"{stage}_auc": getattr(self, f"{stage}_auc").compute(),
        }, prog_bar=prog_bar)

        per_class = getattr(self, f"{stage}_f1_per_class").compute()
        for i, f1 in enumerate(per_class):
            self.log(f"{stage}_f1_class_{i}", f1, prog_bar=False)
        # A class the model never emits scores 0 and is drowned by the other
        # five inside val_f1_species. The fine-tune checkpoint watches this one.
        if stage == "val" and self.novel_class_index is not None:
            score = per_class[self.novel_class_index]
            if not torch.isfinite(score):
                score = torch.zeros((), device=score.device, dtype=score.dtype)
            self.log("val_f1_novel", score, prog_bar=True)

        if stage == 'train' and self.elevation_fusion is not None:
            for k, v in self.elevation_fusion.get_fusion_scales().items():
                self.log(k, v, prog_bar=False)

        for metric in ("acc", "iou", "f1", "auc", "f1_per_class", "stats"):
            getattr(self, f"{stage}_{metric}").reset()

        if stage in ("val", "test"):
            self._log_phenology(stage)

    def training_step(self, batch, batch_idx):
        return self._step(batch, 'train')

    def validation_step(self, batch, batch_idx):
        return self._step(batch, 'val')

    def test_step(self, batch, batch_idx):
        return self._step(batch, 'test')

    def on_train_epoch_end(self):
        self._epoch_end("train")

    def on_validation_epoch_end(self):
        self._epoch_end("val")

    def on_test_epoch_end(self):
        self._epoch_end("test")


# =============================================================================
# Patch-wise inference for encoders with a fixed input size
# =============================================================================

def compute_patch_params(img_size, patch_size, overlap_ratio=0.1):
    """Stride and padding so that patches cover the image plus a border of overlap."""
    desired_overlap = 2 * round((patch_size * overlap_ratio) / 2)  # keep it even
    stride = patch_size - desired_overlap

    min_covered = img_size + desired_overlap
    num_patches = math.ceil((min_covered - patch_size) / stride) + 1
    total_covered = stride * (num_patches - 1) + patch_size
    pad = (total_covered - img_size) // 2

    return stride, pad


def patch_image_to_batch(image, patch_size, overlap_ratio=0.1):
    """(B, C, S, S) -> (B * num_patches, C, patch_size, patch_size)."""
    _, channels, img_size, _ = image.shape
    stride, pad = compute_patch_params(img_size, patch_size, overlap_ratio)

    image = F.pad(image, (pad, pad, pad, pad), mode="reflect")
    patches = F.unfold(image, kernel_size=patch_size, stride=stride)
    num_patches = patches.shape[-1]
    patches = patches.permute(0, 2, 1).reshape(-1, channels, patch_size, patch_size)

    return patches, num_patches, stride, pad


def merge_output_patches_to_image(output_patches, num_patches, patch_size, stride,
                                  batch_size, img_size, pad):
    """Inverse of :func:`patch_image_to_batch`: crop half the overlap off every
    patch (its least reliable part) and fold the rest back into one image."""
    crop = (patch_size - stride) // 2
    border = pad - crop
    output_patches = output_patches[:, :, crop:patch_size - crop, crop:patch_size - crop]
    output_patches = output_patches.reshape(batch_size, num_patches, -1).permute(0, 2, 1)

    outputs = F.fold(output_patches, output_size=(img_size + border * 2, img_size + border * 2),
                     kernel_size=(stride, stride), stride=(stride, stride))

    return outputs[:, :, border:border + img_size, border:border + img_size]


# =============================================================================
# Fused attention for the SegFormer (MiT) encoder
# =============================================================================
# SMP 0.5.0 materialises the full (queries x keys) score matrix. At a 2048 px
# tile the first stage is 262k queries by 4096 keys, which is most of the
# validation memory traffic. scaled_dot_product_attention computes the same
# softmax(q k^T) v without storing that matrix. The scale, the spatial-reduction
# of keys, and the output projection are unchanged. Summation order inside the
# kernel can move logits by a rounding error; scripts/verify_speed.py checks that
# the logged metrics stay put. CPU, and any shape the fused kernels reject, keep
# the original implementation.

_sdpa_warned = False


def set_efficient_mit_attention(enabled=True):
    """Turn the MiT fused-attention patch on or off. On by default at import."""
    from segmentation_models_pytorch.encoders.mix_transformer import Attention

    if not hasattr(Attention, "_forward_explicit"):
        Attention._forward_explicit = Attention.forward
    Attention.forward = _mit_sdpa_forward if enabled else Attention._forward_explicit


def _mit_sdpa_forward(self, x, height, width):
    global _sdpa_warned
    if not x.is_cuda:
        return type(self)._forward_explicit(self, x, height, width)

    batch_size, tokens, channels = x.shape
    q = (
        self.q(x)
        .reshape(batch_size, tokens, self.num_heads, channels // self.num_heads)
        .permute(0, 2, 1, 3)
    )
    if self.sr_ratio > 1:
        reduced = x.permute(0, 2, 1).reshape(batch_size, channels, height, width)
        reduced = self.sr(reduced).reshape(batch_size, channels, -1).permute(0, 2, 1)
        reduced = self.norm(reduced)
        kv = (
            self.kv(reduced)
            .reshape(batch_size, -1, 2, self.num_heads, channels // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
    else:
        kv = (
            self.kv(x)
            .reshape(batch_size, -1, 2, self.num_heads, channels // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
    k, v = kv[0], kv[1]
    # attn_drop is 0 in the SegFormer configs; honour it if a caller sets it.
    dropout_p = self.attn_drop.p if self.training else 0.0
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            attended = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, scale=self.scale)
    except Exception as exc:
        if not _sdpa_warned:
            print(f"MiT fused attention unavailable ({exc}); using the explicit score matrix.")
            _sdpa_warned = True
        return type(self)._forward_explicit(self, x, height, width)

    attended = attended.transpose(1, 2).reshape(batch_size, tokens, channels)
    attended = self.proj(attended)
    return self.proj_drop(attended)


set_efficient_mit_attention(True)
