import torch
from torch import nn
import torch.nn.functional as F

import os

from unet import Down
from ensembleplus_unet import EnsemblePlus
from adabins import AdaBinsEncoder, UnetAdaptiveBinsEnsemble, BinsChamferLoss

class ImageStyleClassifierAdaBins(nn.Module):
    def __init__(self, num_output=3):
        super(ImageStyleClassifierAdaBins, self).__init__()
        self.bilinear = True

        self.down5 = Down(2048, 2048)
        self.down6 = Down(2048, 2048)
        self.down7 = Down(2048, 4096)
        self.fc1 = nn.Linear(4096, 512)
        self.fc2 = nn.Linear(512, num_output)

    def forward(self, x): # 2048, 8, 8
        x = self.down5(x) # 2048, 4, 4
        x = self.down6(x) # 2048, 2, 2
        x = self.down7(x) # 4096, 1, 1
        x = x.view(-1, 4096) # 512
        x = F.relu(self.fc1(x)) # num_output
        x = self.fc2(x)
        return x

class EnsemblePlusAdaBins(EnsemblePlus):
    def __init__(self, cfgs):
        super(EnsemblePlusAdaBins, self).__init__(cfgs)
        n_bins = int(cfgs.get("n_bins", 256))
        kwargs = dict(n_bins=n_bins, min_val=1e-8, max_val=self.ndsm_max, num_ensembles=self.num_ensembles)
        self.backbone_name = cfgs.get("backbone", "efficientnetb5")
        ind = self.backbone_name[-1]
        basemodel_name = 'tf_efficientnet_b'+ind+'_ap'
        if os.path.exists('/p/project1/hai_im2h/repos/weakly/rwightman_gen-efficientnet-pytorch_master'):
            basemodel = torch.hub.load('/p/project1/hai_im2h/repos/weakly/rwightman_gen-efficientnet-pytorch_master', basemodel_name, source='local', pretrained=True)
        else:
            basemodel = torch.hub.load('rwightman/gen-efficientnet-pytorch', basemodel_name, pretrained=True)
        basemodel.global_pool = nn.Identity()
        basemodel.classifier = nn.Identity()
        self.regression_branch = AdaBinsEncoder(backend=basemodel)
        self.regression_out = UnetAdaptiveBinsEnsemble(**kwargs)

        if self.style_classifier:
            self.classification_out = ImageStyleClassifierAdaBins(num_output=self.num_ensembles)

        self.binloss = BinsChamferLoss()
        self.chamfer_w = cfgs.get("chamfer_w", 0.01)

    def forward(self, x, gt):
        assert "ndsm" in gt, "nDSM must be contained in GT!"
        feat = self.regression_branch(x)
        bins, outs = self.regression_out(feat)

        out_ndsm = torch.cat([F.interpolate(o, scale_factor=2, mode='bilinear') for o in outs], dim=1)

        if self.training & self.noise_gt:
            gt = self.noising_gt(out_ndsm[:, :1, :, :].detach(), gt, self.dropout_p, self.acc_bound)
        
        if self.style_classifier:
            class_logits = self.classification_out(feat[-1])
            class_prob = F.softmax(class_logits, dim=1)

        B = x.shape[0]
        train_ndsm = out_ndsm[torch.arange(B), gt["label"], :, :].unsqueeze(1)
        if self.test_with == "prob":
            test_ndsm = (out_ndsm * class_prob[:, :, None, None]).sum(dim=1, keepdim=True)
        elif self.test_with == "one_hot":
            pred_label = torch.argmax(class_prob, dim=1).to(torch.int64)
            test_ndsm = out_ndsm[torch.arange(B), pred_label, :, :].unsqueeze(1)
        elif self.test_with == "zero":
            test_ndsm = out_ndsm[:, :1, :, :]
        else:
            raise NotImplementedError

        pred = {
            "ndsm_train": train_ndsm,
            "ndsm": test_ndsm,
            "bins": bins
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
        losses = super(EnsemblePlusAdaBins, self).get_losses(pred, gt)
        loss_total = losses.pop("loss_total")
        losses.update({
            "bin_chamfer": self.binloss(pred["bins"], gt["ndsm"])
        })
        loss_total += self.chamfer_w * losses.get("bin_chamfer", 0)
        losses.update({
            "loss_total": loss_total
        })
        return losses
