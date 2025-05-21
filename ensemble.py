import torch
from torch import nn
import torch.nn.functional as F
from basenets import BaseHeightPredictor
from unet import Down, Up, DoubleConv, OutConv

class UNetEncoder(nn.Module):
    def __init__(self):
        super(UNetEncoder, self).__init__()
        self.n_channels = 3
        self.bilinear = True
        self.inc = DoubleConv(self.n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if self.bilinear else 3
        self.down4 = Down(512, 1024 // factor)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        return x1, x2, x3, x4, x5
    
class UNetDecoder(nn.Module):
    def __init__(self):
        super(UNetDecoder, self).__init__()
        self.bilinear = True
        factor = 2 if self.bilinear else 3
        self.up1 = Up(1024, 512 // factor, self.bilinear)
        self.up2 = Up(512, 256 // factor, self.bilinear)
        self.up3 = Up(256, 128 // factor, self.bilinear)
        self.up4 = Up(128, 64, self.bilinear)
        self.out = OutConv(64, 1)

    def forward(self, x1, x2, x3, x4, x5):
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.out(x)
    
class ImageStyleClassifier(nn.Module):
    def __init__(self, num_output=3):
        super(ImageStyleClassifier, self).__init__()
        self.bilinear = True

        factor = 2 if self.bilinear else 3
        self.down5 = Down(1024 // factor, 1024)
        self.down6 = Down(1024, 2048)
        self.down7 = Down(2048, 4096)
        self.fc1 = nn.Linear(2*2*4096, 512)
        self.fc2 = nn.Linear(512, num_output)

    def forward(self, x):
        x = self.down5(x)
        x = self.down6(x)
        x = self.down7(x)
        x = x.view(-1, 2*2*4096)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        # x = torch.softmax(x, dim=1)
        return x

class Ensemble(BaseHeightPredictor):
    def __init__(self, cfgs):
        super(Ensemble, self).__init__(cfgs)
        self.num_ensembles = int(cfgs.get("num_ensembles", 3))

        self.regression_branch = UNetEncoder()
        self.regression_out = nn.ModuleList([UNetDecoder() for _ in range(self.num_ensembles)])
        self.classification_out = ImageStyleClassifier(num_output=self.num_ensembles)

        self.style_classifier = cfgs.get("style_classifier", True)

        self.noise_gt = bool(cfgs.get("noise_gt", False))
        self.dropout_p = float(cfgs.get("noise_dropout", 0.5))
        self.acc_bound = float(cfgs.get("noise_bound", 0.1))

        if self.noise_gt:
            self.lambda_noise = nn.parameter.Parameter(torch.tensor([1.]), requires_grad=False)
            self.alpha_noise = 0.99

    def forward(self, x, gt):
        assert "ndsm" in gt, "nDSM must be contained in GT!"
        feat = self.regression_branch(x)
        out = torch.cat([self.regression_out[i](*feat) for i in range(self.num_ensembles)], dim=1)

        if self.training & self.noise_gt:
            gt = self.noising_gt(out[:, :1, :, :].detach(), gt, self.dropout_p, self.acc_bound)

        class_logits = self.classification_out(feat[-1])
        class_prob = F.softmax(class_logits, dim=1)

        B = x.shape[0]

        train_ndsm = out[torch.arange(B), gt["label"], :, :].unsqueeze(1)
        test_ndsm = (out*class_prob[:, :, None, None]).sum(dim=1, keepdim=True)

        pred = {
            "logit": class_logits,
            "ndsm_train": train_ndsm,
            "ndsm": test_ndsm
        }
     
        losses = self.get_losses(pred, gt)

        if self.training:
            return losses, pred
        else:
            metric_params = self.get_metric_params(pred, gt)
            return losses, pred, metric_params

    def get_losses(self, pred, gt):
        B, _, H, W = pred["ndsm"].shape
        mask = gt["ndsm"] > 0
        losses = {
            "mae": (F.l1_loss(pred["ndsm_train"], gt["ndsm"], reduction="none") * mask).sum() / mask.sum(),
        }

        if self.style_classifier:
            losses.update({
                "cross_entropy": F.cross_entropy(pred["logit"], gt["label"])
            })
        losses.update({
            "loss_total": sum(losses.values())
        })
        return losses
    
    def evaluate(self, eval_dict):
        if self.noise_gt:
            self.lambda_noise.data = torch.clamp(self.lambda_noise.data * self.alpha_noise, min=0.5)
        return self._evaluate(self, eval_dict)  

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
