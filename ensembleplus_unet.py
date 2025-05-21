import torch
from torch import nn
import torch.nn.functional as F
import os

from basenets import BaseHeightPredictor
from ensemble import UNetEncoder, UNetDecoder, ImageStyleClassifier

class EnsemblePlus(BaseHeightPredictor):
    def __init__(self, cfgs):
        super(EnsemblePlus, self).__init__(cfgs)
        self.data_dir = cfgs.get("data_dir", "/data/gbh_old")
        device = cfgs.get("device", "cuda")
        self.num_classes = cfgs.get("num_classes", 20)

        ndsm_stats_file = os.path.join(self.data_dir, "ndsm_stats.pickle")
        _, _, self.ndsm_min, self.ndsm_max, _ = torch.load(ndsm_stats_file)
        self.slope = torch.log(torch.tensor(self.ndsm_max - self.ndsm_min + 1)).to(device)
        self.cls_edges = (torch.exp(torch.arange(self.num_classes+1) * torch.log(torch.tensor(self.ndsm_max - self.ndsm_min + 1)) / self.num_classes) - 1 + self.ndsm_min).to(device)

        self.train_with = cfgs.get("train_with", "gt")
        self.test_with = cfgs.get("test_with", "prob")

        self.num_ensembles = int(cfgs.get("num_ensembles", 3))
        self.style_classifier = bool(cfgs.get("style_classifier", True))

        self.noise_gt = bool(cfgs.get("noise_gt", True))
        self.dropout_p = float(cfgs.get("noise_dropout", 0.7))
        self.acc_bound = float(cfgs.get("noise_bound", 0.1))

        self.mae_complete = bool(cfgs.get("mae_complete", True))
        self.mae_incomplete = bool(cfgs.get("mae_incomplete", True))
        self.mae_noisy = bool(cfgs.get("mae_noisy", True))
        self.balanced = bool(cfgs.get("balanced", True))

        self.sample_ratio_incomplete = float(cfgs.get("sample_ratio_incomplete", 0.1))
        self.sample_ratio_noisy = float(cfgs.get("sample_ratio_noisy", 0.1))
        self.bound_ratio_incomplete = float(cfgs.get("bound_ratio_incomplete", 0.3))
        self.bound_ratio_noisy = float(cfgs.get("bound_ratio_noisy", 0.5))

        self.use_eqrs = bool(cfgs.get("use_eqrs", True))
        self.ord_hybrid = bool(cfgs.get("ord_hybrid", True))
        self.ord_complete = bool(cfgs.get("ord_complete", False))
        self.ord_incomplete = bool(cfgs.get("ord_incomplete", False))
        self.ord_noisy = bool(cfgs.get("ord_noisy", False))
        self.ord_ratio = float(cfgs.get("ord_ratio", 1))
        assert not (self.ord_hybrid & (self.ord_complete | self.ord_incomplete)), "Hybrid ordinal loss can not be used together with complete or incomplete ordinal loss!"

        self.cross_image_complete = bool(cfgs.get("cross_image_complete", False))
        self.cross_image_incomplete = bool(cfgs.get("cross_image_incomplete", False))
        self.cross_image_noisy = bool(cfgs.get("cross_image_noisy", False))

        if self.noise_gt:
            self.lambda_noise = nn.parameter.Parameter(torch.tensor([1.]), requires_grad=False)
            self.alpha_noise = 0.99

        self.regression_branch = UNetEncoder()
        self.regression_out = nn.ModuleList([UNetDecoder() for _ in range(self.num_ensembles)])
        if self.style_classifier:
            self.classification_out = ImageStyleClassifier(num_output = self.num_ensembles)

    def forward(self, x, gt):
        assert "ndsm" in gt, "nDSM must be contained in GT!"
        feat = self.regression_branch(x)
        outs = [self.regression_out[i](*feat) for i in range(self.num_ensembles)]
        out = torch.cat(outs, dim=1)

        if self.training & self.noise_gt:
            gt = self.noising_gt(out[:, :1, :, :].detach(), gt, self.dropout_p, self.acc_bound)

        if self.style_classifier:
            class_logits = self.classification_out(feat[-1])
            class_prob = F.softmax(class_logits, dim=1)

        B = x.shape[0]
        if self.train_with == "gt":
            train_ndsm = out[torch.arange(B), gt["label"], :, :].unsqueeze(1)
        elif self.train_with == "prob":
            train_ndsm = (out*class_prob[:, :, None, None]).sum(dim=1, keepdim=True)
        elif self.train_with == "one_hot":
            pred_label = torch.argmax(class_prob, dim=1).to(torch.int64)
            train_ndsm = out[torch.arange(B), pred_label, :, :].unsqueeze(1)
        elif self.train_with == "one_hot_d":
            pred_label = torch.argmax(class_prob, dim=1).to(torch.int64).detach()
            train_ndsm = out[torch.arange(B), pred_label, :, :].unsqueeze(1)
        else:
            raise NotImplementedError
        if self.test_with == "prob":
            test_ndsm = (out*class_prob[:, :, None, None]).sum(dim=1, keepdim=True)
        elif self.test_with == "one_hot":
            pred_label = torch.argmax(class_prob, dim=1).to(torch.int64)
            test_ndsm = out[torch.arange(B), pred_label, :, :].unsqueeze(1)
        elif self.test_with == "zero":
            test_ndsm = out[:, :1, :, :]
        else:
            raise NotImplementedError

        pred = {
            "ndsm_train": train_ndsm,
            "ndsm": test_ndsm
        }

        if self.style_classifier:
            pred.update({
                "logit": class_logits
            })
        losses = self.get_losses(pred, gt)

        if self.training:
            return losses, pred
        else:
            metric_params = self.get_metric_params(pred, gt)
            return losses, pred, metric_params

    def get_losses(self, pred, gt):
        if self.test:
            return {"loss_total": torch.tensor(0., device=gt["ndsm"].device)}
        
        losses = {}

        if self.mae_complete:
            losses.update(get_mae_complete(pred["ndsm_train"][gt["label"]==0], gt["ndsm"][gt["label"]==0], dfc="dfc" in self.data_dir))
        if self.mae_incomplete:
            losses.update(get_mae_incomplete(pred["ndsm_train"][gt["label"]==1], gt["ndsm"][gt["label"]==1], self.sample_ratio_incomplete, self.bound_ratio_incomplete, not self.balanced))
        if self.mae_noisy:
            losses.update(get_mae_noisy(pred["ndsm_train"][gt["label"]==2], gt["ndsm"][gt["label"]==2], self.sample_ratio_noisy, self.bound_ratio_noisy, not self.balanced))
        
        if self.training & self.ord_hybrid:
            losses.update(
                self.get_ord_loss(pred["ndsm_train"][gt["label"]<2], gt["ndsm"][gt["label"]<2], True, key="ord_loss_hybrid", ord_ratio=self.ord_ratio)
                )

        if self.training & self.ord_complete:
            losses.update(
                self.get_ord_loss(pred["ndsm_train"][gt["label"]==0], gt["ndsm"][gt["label"]==0], self.cross_image_complete, key="ord_loss_complete")
                )
        if self.training & self.ord_incomplete:
            losses.update(
                self.get_ord_loss(pred["ndsm_train"][gt["label"]==1], gt["ndsm"][gt["label"]==1], self.cross_image_incomplete, key="ord_loss_incomplete")
                )
        if self.training & self.ord_noisy:
            losses.update(
                self.get_ord_loss(pred["ndsm_train"][gt["label"]==2], gt["ndsm"][gt["label"]==2], self.cross_image_noisy, key="ord_loss_noisy")
                )

        if self.style_classifier:
            losses.update({
                "cross_entropy": F.cross_entropy(pred["logit"], gt["label"])
            })
        losses.update({
            "loss_total": sum(losses.values()) + torch.tensor(0., device=gt["ndsm"].device)
        })
        return losses
    
    @torch.no_grad()
    def noising_gt(self, pred0, gt, prob, bound):
        dropout = torch.rand(pred0.shape[0], device=pred0.device)
        label_mask = gt["label"][:, None, None, None] > 0
        dropout_mask = dropout[:, None, None, None] > prob
        batch_mask = torch.logical_and(label_mask, dropout_mask)

        acc_mask = torch.abs(pred0 - gt["ndsm"]) < (bound * gt["ndsm"])
        bg_mask = gt["ndsm"] < 1e-3
        noise_mask = torch.logical_or(acc_mask, bg_mask)
        noise_mask = torch.logical_and(noise_mask, batch_mask)

        gt_noised = self.lambda_noise * gt["ndsm"] + (1 - self.lambda_noise) * pred0
        gt_noised = torch.where(noise_mask, gt_noised, gt["ndsm"])
        gt.update({
            "ndsm": gt_noised
        })
        return gt

    def ndsm2cls(self, ndsm):
        h_shifted = torch.log(ndsm - self.ndsm_min + 1)
        h_cls = torch.floor(h_shifted / self.slope * self.num_classes).to(torch.int64)
        return torch.clamp(h_cls, min=0, max=self.num_classes-1)


    def vis(self, image, pred, gt, validation=False, image_idx=None):
        vis_dict = self._vis(self, image, pred, gt, validation, image_idx)
        if self.noise_gt:
            vis_dict.update({
                "train/lambda": self.lambda_noise.data
            })
        return vis_dict

    def evaluate(self, eval_dict):
        if self.noise_gt:
            self.lambda_noise.data = torch.clamp(self.lambda_noise.data * self.alpha_noise, min=0.5)
        return self._evaluate(self, eval_dict)
    
    def get_ord_loss(self, pred_h, gt_h, cross_image=False, key=None, ord_ratio=1):
        if pred_h.numel() == 0:
            return {}
        else:
            B, _, H, W = pred_h.shape
            num_samples = int(H*W * ord_ratio)
            if cross_image:
                pred_h = pred_h.view(1, 1, B*H, W)
                gt_h = gt_h.view(1, 1, B*H, W)
                num_samples *= B
            valid_mask = (gt_h>0)

            return {key: self.ord_loss(pred_h, gt_h, valid_mask, num_samples, self.use_eqrs)}
        
    def ord_loss(self, pred_h, gt_h, valid_mask, num_samples, eqrs, eps=0.03):
        pred_h = [ph[vm] for ph, vm in zip(pred_h, valid_mask)]
        gt_h = [gh[vm] for gh, vm in zip(gt_h, valid_mask)]
        pred_h1_list = []
        pred_h2_list = []
        gt_h1_list = []
        gt_h2_list = []

        if eqrs:
            gt_h_cls = [self.ndsm2cls(gh) for gh in gt_h] 
            for bcls, b_pred_h, b_gt_h in zip(gt_h_cls, pred_h, gt_h):
                cls_unique, cls_count = torch.unique(bcls, return_counts=True)
                if cls_unique.numel() < 2:
                    continue

                num_types_pairs = cls_unique.numel() * (cls_unique.numel()-1) / 2.
                num_samples_per_pairs = torch.div(num_samples, num_types_pairs, rounding_mode="floor")
                k_smallest_values, _  = torch.topk(cls_count, k=2, largest=False)
                min_samples = k_smallest_values[0].item() * k_smallest_values[1].item()

                num_samples_per_pairs = int(max(min(num_samples_per_pairs, min_samples), 1))
                for i in range(cls_unique.numel()):
                    cls1 = cls_unique[i]
                    mask1 = bcls==cls1
                    pred_h1_raw = b_pred_h[mask1]
                    gt_h1_raw = b_gt_h[mask1]

                    for j in range(i+1, cls_unique.numel()):
                        cls2 = cls_unique[j]

                        rand_indices1 = torch.randint(len(pred_h1_raw), (num_samples_per_pairs,))
                        pred_h1 = pred_h1_raw[rand_indices1]
                        gt_h1 = gt_h1_raw[rand_indices1]
                        pred_h1_list.append(pred_h1)
                        gt_h1_list.append(gt_h1)

                        mask2 = bcls==cls2
                        pred_h2_raw = b_pred_h[mask2]
                        gt_h2_raw = b_gt_h[mask2]

                        rand_indices2 = torch.randint(len(pred_h2_raw), (num_samples_per_pairs,))
                        pred_h2 = pred_h2_raw[rand_indices2]
                        gt_h2 = gt_h2_raw[rand_indices2]
                        pred_h2_list.append(pred_h1)
                        gt_h2_list.append(gt_h2)
        else:
            for b_pred_h, b_gt_h in zip(pred_h, gt_h):
                rand_indices1 = torch.randint(len(b_pred_h), (num_samples,))
                rand_indices2 = torch.randint(len(b_pred_h), (num_samples,))

                pred_h1 = b_pred_h[rand_indices1]
                pred_h2 = b_pred_h[rand_indices2]
                gt_h1 = b_gt_h[rand_indices1]
                gt_h2 = b_gt_h[rand_indices2]

                pred_h1_list.append(pred_h1)
                pred_h2_list.append(pred_h2)
                gt_h1_list.append(gt_h1)
                gt_h2_list.append(gt_h2)

        if len(pred_h1_list) == 0 | len(pred_h2_list) == 0:
            return 0

        pred_h1 = torch.cat(pred_h1_list)
        pred_h2 = torch.cat(pred_h2_list)
        gt_h1 = torch.cat(gt_h1_list)
        gt_h2 = torch.cat(gt_h2_list)
        pred_diff = torch.clamp(pred_h2-pred_h1, min=-80, max=80)
        loss_g = torch.log(1+torch.exp(pred_diff)) * ((gt_h1/gt_h2) >= (1+eps))
        loss_l = torch.log(1+torch.exp(-pred_diff)) * ((gt_h1/gt_h2) <= (1/(1+eps)))
        loss_final = loss_g + loss_l
        return loss_final.mean()
    
def l1_loss(pred_h, gt_h, dfc=False):
    mask = gt_h >= 0
    if mask.sum() == 0:
        return 0
    else:
        return (F.l1_loss(pred_h, gt_h, reduction="none") * mask).sum() / mask.sum()

def soft_l1_loss_random(pred_h, gt_h, num_samples, bound_coef):
    mask = gt_h>0
    pred_h = [p[m] for m, p in zip(mask, pred_h)]
    gt_h = [g[m] for m, g in zip(mask, gt_h)]

    sort_ind = [torch.randint(len(g), (num_samples,)) for g in gt_h]

    gt_h = torch.cat([g[i] for i, g in zip(sort_ind, gt_h)], dim=0)
    pred_h = torch.cat([p[i] for i, p in zip(sort_ind, pred_h)], dim=0)
    bound = gt_h * bound_coef
    
    loss = F.l1_loss(pred_h, gt_h, reduction="none")
    loss_mask = loss>=bound

    if loss_mask.sum() == 0:
        return 0
    else:
        return (loss*loss_mask).sum() / loss_mask.sum()

def soft_l1_loss(pred_h, gt_h, num_samples, bound_coef):
    mask = gt_h>0
    pred_h = [p[m] for m, p in zip(mask, pred_h)]
    gt_h = [g[m] for m, g in zip(mask, gt_h)]
    sample_interval = [max(torch.div(m.sum(), num_samples, rounding_mode="floor").item(), 1) for m in mask]

    sort_ind = [torch.argsort(g)[0:-1:si] for si, g in zip(sample_interval, gt_h)]
    gt_h = torch.cat([g[i] for i, g in zip(sort_ind, gt_h)], dim=0)
    pred_h = torch.cat([p[i] for i, p in zip(sort_ind, pred_h)], dim=0)
    bound = gt_h * bound_coef

    loss = F.l1_loss(pred_h, gt_h, reduction="none")

    loss_mask = loss>=bound
    if loss_mask.sum() == 0:
        return 0
    else:
        return (loss*loss_mask).sum() / loss_mask.sum()

def get_mae_complete(pred_h, gt_h, dfc=False):
    if (pred_h.numel() == 0) | ((gt_h>0).sum() == 0):
        return {}
    else:
        return {
            "mae_complete": l1_loss(pred_h, gt_h, dfc)
        }
    
def get_mae_incomplete(pred_h, gt_h, samples_ratio=0.5, bound=0.1, random=False):
    loss_fn = soft_l1_loss_random if random else soft_l1_loss
    if (pred_h.numel() == 0) | ((gt_h>0).sum() == 0):
        return {}
    else:
        _, _, H, W = pred_h.shape
        num_samples = int(H * W * samples_ratio)
        return {
            "mae_incomplete": loss_fn(pred_h, gt_h, num_samples, bound)
        }

def get_mae_noisy(pred_h, gt_h, samples_ratio=0.1, bound=0.3, random=False):
    loss_fn = soft_l1_loss_random if random else soft_l1_loss
    if (pred_h.numel() == 0) | ((gt_h>0).sum() == 0):
        return {}
    else:
        _, _, H, W = pred_h.shape
        num_samples = int(H * W * samples_ratio)
        return {
            "mae_noisy": loss_fn(pred_h, gt_h, num_samples, bound)
        }
