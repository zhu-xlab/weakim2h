from cv2 import norm
from matplotlib import scale
import torch
from torch import bilinear, nn, Tensor
import torch.nn.functional as F
from torchvision.ops import DeformConv2d
from torchvision.models.resnet import BasicBlock, Bottleneck, ResNet, conv1x1
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.ops import misc as misc_nn_ops
from typing import Optional, Callable,Type, Union, List, Any

class DeformConv2dBlock(nn.Module):
    def __init__(self,
                 in_planes: int,
                 out_planes: int,
                 stride: int = 1,
                 groups: int = 1,
                 dilation: int = 1):
        super(DeformConv2dBlock, self).__init__()
        self.modulation_channel = in_planes * 9
        self.offset_conv = nn.Conv2d(in_planes, self.modulation_channel * 3, kernel_size=3, stride=stride, padding=dilation,
                                     groups=groups, bias=False, dilation=dilation)
        self.deform_conv = DeformConv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=dilation,
                                     groups=groups, bias=False, dilation=dilation)
        nn.init.constant_(self.offset_conv.weight, 0)
    
    def forward(self, x: Tensor) -> Tensor:
        offset_modulation = self.offset_conv(x)
        offset, modulation = torch.split(offset_modulation, [2*self.modulation_channel, self.modulation_channel], dim=1)
        mask = torch.sigmoid(modulation)
        return self.deform_conv(x, offset, mask)

class DBasicBlock(BasicBlock):
    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(DBasicBlock, self).__init__(inplanes=inplanes, planes=planes, stride=stride, downsample=downsample,
                                          groups=groups, base_width=base_width, dilation=dilation, norm_layer=norm_layer)
        self.conv1 = DeformConv2dBlock(inplanes, planes, stride)
        self.conv2 = DeformConv2dBlock(planes, planes)

class DBottleneck(Bottleneck):
    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(DBottleneck, self).__init__(inplanes=inplanes, planes=planes, stride=stride, downsample=downsample,
                                          groups=groups, base_width=base_width, dilation=dilation, norm_layer=norm_layer)
        width = int(planes * (base_width / 64.)) * groups
        self.conv2 = DeformConv2dBlock(width, width, stride, groups, dilation)

class DResNet(ResNet):
    def __init__(
        self,
        block: Type[Union[DBasicBlock, DBottleneck]],
        layers: List[int],
        num_classes: int = 1000,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation: Optional[List[bool]] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        if block is DBasicBlock:
            base_block = BasicBlock
        elif block is DBottleneck:
            base_block = Bottleneck
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(base_block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)  # type: ignore[arg-type]
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)  # type: ignore[arg-type]

class ResNetEachStage(ResNet):
    def __init__(
        self,
        block: Type[Union[DBasicBlock, DBottleneck]],
        layers: List[int],
        num_classes: int = 1000,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation: Optional[List[bool]] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        super(ResNet, self).__init__()

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)  # type: ignore[arg-type]
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)  # type: ignore[arg-type]    

    def _forward_impl(self, x: Tensor) -> Tensor:
        # See note [TorchScript super()]
        x = self.conv1(x)
        x = self.bn1(x)
        x1 = self.relu(x)
        x = self.maxpool(x1)

        x2 = self.layer1(x)
        x3 = self.layer2(x2)
        x4 = self.layer3(x3)
        x5 = self.layer4(x4)

        return [x1, x2, x3, x4, x5]

class DResNetEachStage(ResNetEachStage):
    def __init__(
        self,
        block: Type[Union[DBasicBlock, DBottleneck]],
        layers: List[int],
        num_classes: int = 1000,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
        replace_stride_with_dilation: Optional[List[bool]] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None
    ) -> None:
        if block is DBasicBlock:
            base_block = BasicBlock
        elif block is DBottleneck:
            base_block = Bottleneck
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None "
                             "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(base_block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)  # type: ignore[arg-type]
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)  # type: ignore[arg-type]

def dresnet_backbone(index, fpn=False, **kwargs: Any):
    if index == 18:
        dresnet = DResNet(DBasicBlock, [2, 2, 2, 2], **kwargs)
    elif index == 34:
        dresnet = DResNet(DBasicBlock, [3, 4, 6, 3], **kwargs)
    elif index == 50:
        dresnet = DResNet(DBottleneck, [3, 4, 6, 3], **kwargs)
    elif index == 101:
        dresnet = DResNet(DBottleneck, [3, 4, 23, 3], **kwargs)
    elif index == 152:
        dresnet = DResNet(DBottleneck, [3, 8, 36, 3], **kwargs)
    else:
        NotImplementedError
    if fpn:
        return dresnet
    else:
        modules = list(dresnet.children())[:-2]
        backbone = nn.Sequential(*modules)
        return backbone

def dresnet_fpn_backbone(
    num_layer,
    norm_layer=misc_nn_ops.FrozenBatchNorm2d,
    trainable_layers=3,
    returned_layers=None,
    extra_blocks=None
):
    backbone = dresnet_backbone(num_layer, True)

    # select layers that wont be frozen
    assert 0 <= trainable_layers <= 5
    layers_to_train = ['layer4', 'layer3', 'layer2', 'layer1', 'conv1'][:trainable_layers]
    if trainable_layers == 5:
        layers_to_train.append('bn1')
    for name, parameter in backbone.named_parameters():
        if all([not name.startswith(layer) for layer in layers_to_train]):
            parameter.requires_grad_(False)

    if extra_blocks is None:
        extra_blocks = LastLevelMaxPool()

    if returned_layers is None:
        returned_layers = [1, 2, 3, 4]
    assert min(returned_layers) > 0 and max(returned_layers) < 5
    return_layers = {f'layer{k}': str(v) for v, k in enumerate(returned_layers)}

    in_channels_stage2 = backbone.inplanes // 8
    in_channels_list = [in_channels_stage2 * 2 ** (i - 1) for i in returned_layers]
    out_channels = 256
    return BackboneWithFPN(backbone, return_layers, in_channels_list, out_channels, extra_blocks=extra_blocks)

def resnet_backbone(index, **kwargs):
    if index == 18:
        resnet = ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)
    elif index == 34:
        resnet = ResNet(BasicBlock, [3, 4, 6, 3], **kwargs)
    elif index == 50:
        resnet = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    elif index == 101:
        resnet = ResNet(Bottleneck, [3, 4, 23, 3], **kwargs)
    elif index == 152:
        resnet = ResNet(Bottleneck, [3, 8, 36, 3], **kwargs)
    else:
        NotImplementedError
    modules = list(resnet.children())[:-2]
    backbone = nn.Sequential(*modules)
    return backbone

def resnet_backbone_each_stage(index, **kwargs):
    if index == 18:
        resnet = ResNetEachStage(BasicBlock, [2, 2, 2, 2], **kwargs)
    elif index == 34:
        resnet = ResNetEachStage(BasicBlock, [3, 4, 6, 3], **kwargs)
    elif index == 50:
        resnet = ResNetEachStage(Bottleneck, [3, 4, 6, 3], **kwargs)
    elif index == 101:
        resnet = ResNetEachStage(Bottleneck, [3, 4, 23, 3], **kwargs)
    elif index == 152:
        resnet = ResNetEachStage(Bottleneck, [3, 8, 36, 3], **kwargs)
    else:
        NotImplementedError
    return resnet

def dresnet_backbone_each_stage(index, **kwargs: Any):
    if index == 18:
        dresnet = DResNetEachStage(DBasicBlock, [2, 2, 2, 2], **kwargs)
    elif index == 34:
        dresnet = DResNetEachStage(DBasicBlock, [3, 4, 6, 3], **kwargs)
    elif index == 50:
        dresnet = DResNetEachStage(DBottleneck, [3, 4, 6, 3], **kwargs)
    elif index == 101:
        dresnet = DResNetEachStage(DBottleneck, [3, 4, 23, 3], **kwargs)
    elif index == 152:
        dresnet = DResNetEachStage(DBottleneck, [3, 8, 36, 3], **kwargs)
    else:
        NotImplementedError
    return dresnet