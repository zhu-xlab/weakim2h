import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.loss import chamfer_distance
from torch.nn.utils.rnn import pad_sequence

import os
from skimage import io
import wandb

from parts.miniViT import mViT, mViTGlobal
from basenets import BaseHeightPredictor
from unet import DoubleConv, Down

class UpSampleBN(nn.Module):
    def __init__(self, skip_input, output_features):
        super(UpSampleBN, self).__init__()

        self._net = nn.Sequential(nn.Conv2d(skip_input, output_features, kernel_size=3, stride=1, padding=1),
                                  nn.BatchNorm2d(output_features),
                                  nn.LeakyReLU(),
                                  nn.Conv2d(output_features, output_features, kernel_size=3, stride=1, padding=1),
                                  nn.BatchNorm2d(output_features),
                                  nn.LeakyReLU())

    def forward(self, x, concat_with):
        up_x = F.interpolate(x, size=[concat_with.size(2), concat_with.size(3)], mode='bilinear', align_corners=True)
        f = torch.cat([up_x, concat_with], dim=1)
        return self._net(f)


class DecoderBN(nn.Module):
    def __init__(self, num_features=2048, num_classes=1, ind=5):
        super(DecoderBN, self).__init__()
        bottleneck_features_list = [1280, 1280, 1408, 1536, 1792, 2048, 2304, 2560]
        up1_features_list = [112, 112, 120, 136, 160, 176, 200, 224]
        up2_features_list = [40, 40, 48, 48, 56, 64, 72, 80]
        up3_features_list = [24, 24, 24, 32, 32, 40, 40, 48]
        up4_features_list = [16, 16, 16, 24, 24, 24, 32, 32]
        features = int(num_features)

        self.conv2 = nn.Conv2d(bottleneck_features_list[ind], features, kernel_size=1, stride=1) # There should be no paddings here.

        self.up1 = UpSampleBN(skip_input=features // 1 + up1_features_list[ind], output_features=features // 2)
        self.up2 = UpSampleBN(skip_input=features // 2 + up2_features_list[ind], output_features=features // 4)
        self.up3 = UpSampleBN(skip_input=features // 4 + up3_features_list[ind], output_features=features // 8)
        self.up4 = UpSampleBN(skip_input=features // 8 + up4_features_list[ind], output_features=features // 16)
        #         self.up5 = UpSample(skip_input=features // 16 + 3, output_features=features//16)
        self.conv3 = nn.Conv2d(features // 16, num_classes, kernel_size=3, stride=1, padding=1)
        # self.act_out = nn.Softmax(dim=1) if output_activation == 'softmax' else nn.Identity()

    def forward(self, features):
        x_block0, x_block1, x_block2, x_block3, x_block4 = features[4], features[5], features[6], features[8], features[
            11]

        x_d0 = self.conv2(x_block4)

        x_d1 = self.up1(x_d0, x_block3)
        x_d2 = self.up2(x_d1, x_block2)
        x_d3 = self.up3(x_d2, x_block1)
        x_d4 = self.up4(x_d3, x_block0)
        out = self.conv3(x_d4)
        return out
    
class AdaBinsEncoder(nn.Module):
    def __init__(self, backend):
        super(AdaBinsEncoder, self).__init__()
        self.original_model = backend

    def forward(self, x):
        features = [x]
        for k, v in self.original_model._modules.items():
            if (k == 'blocks'):
                for ki, vi in v._modules.items():
                    features.append(vi(features[-1]))
            else:
                features.append(v(features[-1]))
        return features

class UnetAdaptiveBins(nn.Module):
    def __init__(self, n_bins=256, min_val=0.1, max_val=10, ind=5):
        super(UnetAdaptiveBins, self).__init__()
        self.n_bins = n_bins
        self.min_val = min_val
        self.max_val = max_val
        # self.encoder = Encoder(backend)

        patch_size = 8
        self.adaptive_bins_layer = mViT(128, n_query_channels=128, patch_size=patch_size,
                                        dim_out=n_bins, embedding_dim=128)
        self.decoder = DecoderBN(num_classes=128, ind=ind)
        self.conv_out = nn.Conv2d(128, n_bins, kernel_size=1, stride=1, padding=0)

    def forward(self, x, **kwargs):
        unet_out = self.decoder(x, **kwargs)
        bin_widths_normed, range_attention_maps = self.adaptive_bins_layer(unet_out)
        out = self.conv_out(range_attention_maps)
        bin_widths = (self.max_val - self.min_val) * bin_widths_normed  # .shape = N, dim_out
        bin_widths = nn.functional.pad(bin_widths, (1, 0), mode='constant', value=self.min_val)
        bin_edges = torch.cumsum(bin_widths, dim=1)

        centers = 0.5 * (bin_edges[:, :-1] + bin_edges[:, 1:])
        n, dout = centers.size()
        centers = centers.view(n, dout, 1, 1)

        pred = torch.sum(out * centers, dim=1, keepdim=True)

        return bin_edges, pred

class UnetAdaptiveBinsEnsemble(nn.Module):
    def __init__(self, n_bins=256, min_val=0.1, max_val=10, ind=5, num_ensembles=3):
        super(UnetAdaptiveBinsEnsemble, self).__init__()
        self.n_bins = n_bins
        self.min_val = min_val
        self.max_val = max_val
        self.num_ensembles = num_ensembles
        # self.encoder = Encoder(backend)

        patch_size = 8
        self.decoder = DecoderBN(num_classes=128, ind=ind)
        self.adaptive_bins_layer = mViT(128, n_query_channels=128, patch_size=patch_size,
                                        dim_out=n_bins, embedding_dim=128)
        self.conv_out = nn.ModuleList([
            nn.Conv2d(128, n_bins, kernel_size=1, stride=1, padding=0) for _ in range(num_ensembles)
        ])

    def forward(self, x, **kwargs):
        unet_out = self.decoder(x, **kwargs)
        bin_widths_normed, range_attention_maps = self.adaptive_bins_layer(unet_out)
        outs = [self.conv_out[i](range_attention_maps) for i in range(self.num_ensembles)]
        bin_widths = (self.max_val - self.min_val) * bin_widths_normed  # .shape = N, dim_out
        bin_widths = nn.functional.pad(bin_widths, (1, 0), mode='constant', value=self.min_val)
        bin_edges = torch.cumsum(bin_widths, dim=1)

        centers = 0.5 * (bin_edges[:, :-1] + bin_edges[:, 1:])
        n, dout = centers.size()
        centers = centers.view(n, dout, 1, 1)

        preds = [torch.sum(out * centers, dim=1, keepdim=True) for out in outs]

        return bin_edges, preds

class BinsChamferLoss(nn.Module):  # Bin centers regularizer used in AdaBins paper
    def __init__(self):
        super().__init__()
        self.name = "ChamferLoss"

    def forward(self, bins, target_depth_maps):
        bin_centers = 0.5 * (bins[:, 1:] + bins[:, :-1])
        n, p = bin_centers.shape
        input_points = bin_centers.view(n, p, 1)  # .shape = n, p, 1
        # n, c, h, w = target_depth_maps.shape
        bin_lengths = None
 
        target_points = target_depth_maps.flatten(1)  # n, hwc
        mask = target_points.ge(1e-3)  # only valid ground truth points
        target_points = [p[m] for p, m in zip(target_points, mask)]
        target_lengths = torch.Tensor([len(t) for t in target_points]).long().to(target_depth_maps.device)
        target_points = pad_sequence(target_points, batch_first=True).unsqueeze(2)  # .shape = n, T, 1

        loss, _ = chamfer_distance(x=input_points, y=target_points, x_lengths=bin_lengths, y_lengths=target_lengths)
            
        return loss

class UBins(BaseHeightPredictor):
    def __init__(self, cfgs):
        super(UBins, self).__init__(cfgs)
        self.num_bins = cfgs.get("num_classes", 256)
        self.chamfer_w = cfgs.get("chamfer_weight", 0.01)

        data_dir = cfgs.get("data_dir", "/data/gbh/")
        ndsm_stats_file = os.path.join(data_dir, "ndsm_stats.pickle")
        _, _, _, self.h_max, _ = torch.load(ndsm_stats_file)
        self.h_min = 1e-8

        kwargs = dict(n_bins=self.num_bins, min_val=1e-8, max_val=self.h_max)
        self.backbone_name = cfgs.get("backbone", "efficientnetb5")
        ind = self.backbone_name[-1]
        basemodel_name = 'tf_efficientnet_b'+ind+'_ap'
        if os.path.exists('/p/project1/hai_im2h/repos/weakly/rwightman_gen-efficientnet-pytorch_master'):
            basemodel = torch.hub.load('/p/project1/hai_im2h/repos/weakly/rwightman_gen-efficientnet-pytorch_master', basemodel_name, source='local', pretrained=True)
        else:
            basemodel = torch.hub.load('rwightman/gen-efficientnet-pytorch', basemodel_name, pretrained=True)
        basemodel.global_pool = nn.Identity()
        basemodel.classifier = nn.Identity()
        self.encoder = AdaBinsEncoder(backend=basemodel)
        self.model = UnetAdaptiveBins(**kwargs)
     
        self.binloss = BinsChamferLoss()

    def forward(self, x, gt):
        assert "ndsm" in gt, "GT must contain nDSMs."
        feat = self.encoder(x)
        bin_edges, pred = self.model(feat)
        out = F.interpolate(pred, scale_factor=2, mode='bilinear')
        pred = {"ndsm": out, "bin": bin_edges}        
        losses = self.get_losses(pred, gt)
        if self.training:
            return losses, pred
        else:
            metric_params = self.get_metric_params(pred, gt)
            return losses, pred, metric_params

    def get_losses(self, pred, gt):
        mask = gt["ndsm"] >= 0 if not self.dfc else gt["ndsm"] > 0
        losses = {"mae": (F.l1_loss(pred["ndsm"], gt["ndsm"], reduction="none") * mask).sum() / mask.sum()}
        losses.update({
            "bin_chamfer": self.binloss(pred["bin"], gt["ndsm"])
        })
        losses.update({
            "loss_total": losses.get("mae", 0) + self.chamfer_w * losses.get("bin_chamfer", 0)})
        return losses
