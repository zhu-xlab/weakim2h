import torch
from torch import nn
import torch.nn.functional as F
import math
from typing import List

def sig_loss(pred, gt, scales=[1, 2, 4, 8, 16], eps=0.001):
    assert pred.shape == gt.shape, \
        "The shape of the prediction and the ground truth must be the same"
    loss = 0
    for s in scales:
        with torch.no_grad():
            gc = gt[:, :, s:-s, s:-s]
            ggv = (gt[:, :, 2*s:, s:-s] - gc) / (gt[:, :, 2*s:, s:-s].abs() + gc.abs()+eps)
            ggh = (gt[:, :, s:-s, 2*s:] - gc) / (gt[:, :, s:-s, 2*s:].abs() + gc.abs()+eps)

        pc = pred[:, :, s:-s, s:-s]
        gpv = (pred[:, :, 2*s:, s:-s] - pc) / (pred[:, :, 2*s:, s:-s].abs() + pc.abs()+eps)
        gph = (pred[:, :, s:-s, 2*s:] - pc) / (pred[:, :, s:-s, 2*s:].abs() + pc.abs()+eps)

        loss += ((gpv - ggv) **  2 + (gph - ggh) ** 2 + eps).sqrt().mean()
    return loss

class BinsDitrLoss(nn.Module):
    def __init__(self, adanum=False):
        super().__init__()
        self.name = "DistrLoss"
        self.adanum = adanum

    def forward(self, bins, target_depth_maps):
        if not self.adanum:
            bin_centers = 0.5 * (bins[:, 1:] + bins[:, :-1])
            num_classes = bin_centers[0].numel()

            target_points = target_depth_maps.flatten(1)
            mask = target_points.ge(1e-3)
            target_points = [p[m] for p, m in zip(target_points, mask)]
            target_lengths = torch.Tensor([len(t) for t in target_points]).long().to(target_depth_maps.device)
            target_points_interval = target_lengths // bin_centers.shape[1]
            target_points = [t[p//2:p//2+num_classes*p:p] if p>=1 else bin_centers[i] for i, (t, p) in enumerate(zip(target_points, target_points_interval))]
            target_points = torch.stack(target_points, dim=0)

            loss = F.l1_loss(bin_centers, target_points)
        else:
            bin_centers = [ 0.5 * (b[1:] + b[:-1]) for b in bins]
            bin_lengths = [b.numel() for b in bin_centers]

            target_points = target_depth_maps.flatten(1)
            mask = target_points.ge(1e-3)
            target_points = [p[m] for p, m in zip(target_points, mask)]
            target_lengths = [len(t) for t in target_points]
            target_points_interval = [tl // bc.numel() for tl, bc in zip(target_lengths, bin_centers)]
            target_points = [t[p//2:p//2+bl*p:p] if p>=1 else bin_centers[i] for i, (t, p, bl) in enumerate(zip(target_points, target_points_interval, bin_lengths))]
            loss = sum([F.l1_loss(bc, tp, reduction="sum") for bc, tp in zip(bin_centers, target_points)]) / sum(bin_lengths)
        return loss

def gaussian_loss(probs, bin_edges, gt, masked=False, reduction=True):
    valid_mask = gt>0
    with torch.no_grad():
        bin_ind = (gt>bin_edges[:, :-1, None, None]) & (gt<=bin_edges[:, 1:, None, None])
        mode_prob = (probs*bin_ind).sum(dim=1, keepdim=True)
        bin_lower_edge = (bin_ind * bin_edges[:, :-1, None, None]).sum(dim=1, keepdim=True)
        bin_upper_edge = (bin_ind * bin_edges[:, 1:, None, None]).sum(dim=1, keepdim=True)
        std = (bin_upper_edge - bin_lower_edge) / 2. / math.sqrt(2) / (torch.erfinv(mode_prob) + 1e-10)
        # print(torch.erfinv(mode_prob))
        # std = torch.clamp(std, 1e-8, 1000)
        cdf_probs = get_gaussian_cdf(std, gt, bin_edges[:, :-1, None, None], bin_edges[:, 1:, None, None], 0)
        cdf_probs = torch.clamp(cdf_probs, 1e-3, 1-1e-3)
        cdf_probs = F.normalize(cdf_probs, p=1, dim=1)
    # print(std)
    # probs_masks = (probs>0) if masked else torch.ones_like(probs)
    probs_masks = valid_mask
    probs = torch.clamp(probs, 1e-3, 1-1e-3)
    probs = F.normalize(probs, p=1, dim=1)
    # print(bin_lower_edge.min(), bin_upper_edge.min())#, std.min(), std.max(), cdf_probs.min(), cdf_probs.max(), probs.min(), probs.max())

    if reduction:
        loss = (F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).sum(dim=1, keepdim=True).mean()
    else:
        loss = (F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).sum(dim=1, keepdim=True)
    # print((F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).shape)
    return loss

def get_gaussian_cdf(std, mean, lower_edge, upper_edge, mode_prob):
    cdf = 0.5 * (torch.erf((upper_edge - mean) / std / math.sqrt(2)) - torch.erf((lower_edge - mean) / std / math.sqrt(2))) - mode_prob
    return cdf

def laplace_loss(probs, bin_edges, gt, masked=False, reduction=True):
    with torch.no_grad():
        bin_ind = (gt>bin_edges[:, :-1, None, None]) & (gt<=bin_edges[:, 1:, None, None])
        mode_prob = (probs*bin_ind).sum(dim=1, keepdim=True)
        bin_lower_edge = (bin_ind * bin_edges[:, :-1, None, None]).sum(dim=1, keepdim=True)
        bin_upper_edge = (bin_ind * bin_edges[:, 1:, None, None]).sum(dim=1, keepdim=True)
        std = -(bin_upper_edge - bin_lower_edge) / 2. / torch.log(1-mode_prob)
        cdf_probs = get_laplace_cdf(std, gt, bin_edges[:, :-1, None, None], bin_edges[:, 1:, None, None], mode_prob, bin_ind)
        cdf_probs = torch.clamp(cdf_probs, 1e-3, 1-1e-3)
        cdf_probs = F.normalize(cdf_probs, p=1, dim=1)
    probs_masks = (probs>0) if masked else torch.ones_like(probs)
    probs = torch.clamp(probs, 1e-3, 1-1e-3)
    probs = F.normalize(probs, p=1, dim=1)
    if reduction:
        loss = (F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).sum(dim=1, keepdim=True).mean()
    else:
        loss = (F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).sum(dim=1, keepdim=True)
    return loss

def get_laplace_cdf(std, mean, lower_edge, upper_edge, mode_prob, bin_ind):
    cdf1 = 0.5 * (torch.exp((upper_edge-mean)/std) - torch.exp((lower_edge-mean)/std))
    cdf2 = 0.5 * (torch.exp(-(lower_edge-mean)/std) - torch.exp(-(upper_edge-mean)/std))
    cdf3 = mode_prob
    cdf = bin_ind * cdf3 + (lower_edge>mean) * cdf1 + (upper_edge<mean) * cdf2
    return cdf

def uniform_loss(probs, bin_edges, gt, masked=False, reduction=True):
    with torch.no_grad():
        bin_ind = (gt>bin_edges[:, :-1, None, None]) & (gt<=bin_edges[:, 1:, None, None])
        mode_prob = (probs*bin_ind).sum(dim=1, keepdim=True)
        bin_lower_edge = (bin_ind * bin_edges[:, :-1, None, None]).sum(dim=1, keepdim=True)
        bin_upper_edge = (bin_ind * bin_edges[:, 1:, None, None]).sum(dim=1, keepdim=True)
        std = (bin_upper_edge - bin_lower_edge) / mode_prob
        cdf_probs = get_uniform_cdf(std, gt, bin_edges[:, :-1, None, None], bin_edges[:, 1:, None, None])
        cdf_probs = torch.clamp(cdf_probs, 1e-3, 1-1e-3)
        cdf_probs = F.normalize(cdf_probs, p=1, dim=1)
    probs_masks = (probs>0) if masked else torch.ones_like(probs)
    probs = torch.clamp(probs, 1e-3, 1-1e-3)
    probs = F.normalize(probs, p=1, dim=1)
    if reduction:
        loss = (F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).sum(dim=1, keepdim=True).mean()
    else:
        loss = (F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).sum(dim=1, keepdim=True)
    return loss

def get_uniform_cdf(std, mean, lower_edge, upper_edge):
    lower_bound = mean - std / 2.
    upper_bound = mean + std / 2.
    lower_edge = torch.clamp(lower_edge, min=lower_bound, max=upper_bound)
    upper_edge = torch.clamp(upper_edge, min=lower_bound, max=upper_bound)
    return (upper_edge - lower_edge) / std

def dirac_loss(probs, bin_edges, gt, masked=False, reduction=True):
    with torch.no_grad():
        bin_ind = (gt>bin_edges[:, :-1, None, None]) & (gt<=bin_edges[:, 1:, None, None])
        bin_ind = torch.argmax(bin_ind.to(torch.float), dim=1)
    probs = torch.clamp(probs, 1e-3, 1-1e-3)
    probs = F.normalize(probs, p=1, dim=1)
    if reduction:
        loss = F.nll_loss(torch.log(probs), bin_ind)
    else:
        loss = F.nll_loss(torch.log(probs), bin_ind, reduction='none').unsqueeze(1)
    return loss

def bg_loss(probs, bin_edges, gt, masked=False, reduction=True):
    with torch.no_grad():
        bin_centers = 0.5 * (bin_edges[:, :-1, None, None] + bin_edges[:, 1:, None, None])
        bin_ind = (bin_centers<1).to(torch.float)
        prob0 = torch.clamp(probs*bin_ind, 1e-3, 1-1e-3)
        prob0 = F.normalize(prob0, p=1, dim=1)
    probs = torch.clamp(probs, 1e-3, 1-1e-3)
    probs = F.normalize(probs, p=1, dim=1)
    if reduction:
        loss = F.kl_div(torch.log(probs), prob0)
    else:
        loss = F.kl_div(torch.log(probs), prob0, reduction='none').sum(dim=1, keepdim=True)
    return loss

def gaussian_loss_std(probs, bin_edges, gt, masked=False, reduction=True, clamp=False):
    with torch.no_grad():
        bin_ind = (gt>bin_edges[:, :-1, None, None]) & (gt<=bin_edges[:, 1:, None, None])
        mode_prob = (probs*bin_ind).sum(dim=1, keepdim=True)
        bin_lower_edge = (bin_ind * bin_edges[:, :-1, None, None]).sum(dim=1, keepdim=True)
        bin_upper_edge = (bin_ind * bin_edges[:, 1:, None, None]).sum(dim=1, keepdim=True)
        std = (bin_upper_edge - bin_lower_edge) / 2. / math.sqrt(2) / torch.erfinv(mode_prob)
        if clamp:
            std = torch.clamp(std, min=0, max=clamp)
        cdf_probs = get_gaussian_cdf(std, gt, bin_edges[:, :-1, None, None], bin_edges[:, 1:, None, None], 0)
        cdf_probs = torch.clamp(cdf_probs, 1e-3, 1-1e-3)
        cdf_probs = F.normalize(cdf_probs, p=1, dim=1)
    probs_masks = (probs>0) if masked else torch.ones_like(probs)
    probs = torch.clamp(probs, 1e-3, 1-1e-3)
    probs = F.normalize(probs, p=1, dim=1)
    if reduction:
        loss = (F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).sum(dim=1, keepdim=True).mean()
    else:
        loss = (F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).sum(dim=1, keepdim=True)
    return loss, std

def uniform_loss_std(probs, bin_edges, gt, masked=False, reduction=True, clamp=False):
    with torch.no_grad():
        bin_ind = (gt>bin_edges[:, :-1, None, None]) & (gt<=bin_edges[:, 1:, None, None])
        mode_prob = (probs*bin_ind).sum(dim=1, keepdim=True)
        bin_lower_edge = (bin_ind * bin_edges[:, :-1, None, None]).sum(dim=1, keepdim=True)
        bin_upper_edge = (bin_ind * bin_edges[:, 1:, None, None]).sum(dim=1, keepdim=True)
        std = (bin_upper_edge - bin_lower_edge) / mode_prob
        if clamp:
            std = torch.clamp(std, min=0, max=clamp)
        cdf_probs = get_uniform_cdf(std, gt, bin_edges[:, :-1, None, None], bin_edges[:, 1:, None, None])
        cdf_probs = torch.clamp(cdf_probs, 1e-3, 1-1e-3)
        cdf_probs = F.normalize(cdf_probs, p=1, dim=1)
    probs_masks = (probs>0) if masked else torch.ones_like(probs)
    probs = torch.clamp(probs, 1e-3, 1-1e-3)
    probs = F.normalize(probs, p=1, dim=1)
    if reduction:
        loss = (F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).sum(dim=1, keepdim=True).mean()
    else:
        loss = (F.kl_div(torch.log(probs), cdf_probs, reduction='none') * probs_masks).sum(dim=1, keepdim=True)
    return loss, std