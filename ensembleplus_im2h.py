import torch
from torch import nn
import torch.nn.functional as F
import os

from ensembleplus_unet import EnsemblePlus
from unet import Down

class ImageStyleClassifierIm2H(nn.Module):
    def __init__(self, num_output=3):
        super(ImageStyleClassifierIm2H, self).__init__()
        self.bilinear = True

        self.down5 = Down(512, 1024) # 1024 8 8
        self.down6 = Down(1024, 2048) # 2048 4 4
        self.down7 = Down(2048, 4096) # 4096 2 2
        self.fc1 = nn.Linear(2*2*4096, 512)
        self.fc2 = nn.Linear(512, num_output)

    def forward(self, x):
        x = self.down5(x)
        x = self.down6(x)
        x = self.down7(x)
        x = x.view(-1, 2*2*4096)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, padding=padding)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=kernel_size, padding=padding)
        self.conv3 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)
    
    def forward(self, x):
        x0 = x
        x0 = self.conv3(x0)

        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = x + x0
        return self.relu(x)

class Im2heightEncoder(nn.Module):
    def __init__(self):
        super(Im2heightEncoder, self).__init__()
        self.block1 = ResidualBlock(3, 64) # 64 256 256
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True) # 64 128 128
        self.block2 = ResidualBlock(64, 128) # 128 128 128
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True) # 128 64 64 
        self.block3 = ResidualBlock(128, 256) # 256 64 64
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True) # 256 32 32
        self.block4 = ResidualBlock(256, 512) # 512 32 32 
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True) # 512 16 16

    def forward(self, x):
        x0 = self.block1(x)
        x, ind1 = self.pool1(x0)
        x = self.block2(x)
        x, ind2 = self.pool2(x)
        x = self.block3(x)
        x, ind3 = self.pool3(x)
        x = self.block4(x)
        x, ind4 = self.pool4(x)
        return ind1, ind2, ind3, ind4, x0, x
    
class Im2heightDecoder(nn.Module):
    def __init__(self):
        super(Im2heightDecoder, self).__init__()
        self.unpool5 = nn.MaxUnpool2d(kernel_size=2, stride=2)
        self.block5 = ResidualBlock(512, 256)
        self.unpool6 = nn.MaxUnpool2d(kernel_size=2, stride=2)
        self.block6 = ResidualBlock(256, 128)
        self.unpool7 = nn.MaxUnpool2d(kernel_size=2, stride=2)
        self.block7 = ResidualBlock(128, 64)
        self.unpool8 = nn.MaxUnpool2d(kernel_size=2, stride=2)
        self.block8 = nn.Conv2d(in_channels=128, out_channels=1, kernel_size=1)

    def forward(self, input):
        ind1, ind2, ind3, ind4, x0, x = input
        x = self.unpool5(x, ind4)
        x = self.block5(x)
        x = self.unpool6(x, ind3)
        x = self.block6(x)
        x = self.unpool7(x, ind2)
        x = self.block7(x)
        x = self.unpool8(x, ind1)
        x = torch.cat((x0, x), dim=1)
        return self.block8(x)

class EnsemblePlusIm2H(EnsemblePlus):
    def __init__(self, cfgs):
        super(EnsemblePlusIm2H, self).__init__(cfgs)
        self.regression_branch = Im2heightEncoder()
        self.regression_out = nn.ModuleList([Im2heightDecoder() for _ in range(self.num_ensembles)])
        if self.style_classifier:
            self.classification_out = ImageStyleClassifierIm2H(num_output = self.num_ensembles)
        print(self.noise_gt, self.style_classifier)

    def forward(self, x, gt):
        assert "ndsm" in gt, "nDSM must be contained in GT!"
        feat = self.regression_branch(x)
        outs = [self.regression_out[i](feat) for i in range(self.num_ensembles)]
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
