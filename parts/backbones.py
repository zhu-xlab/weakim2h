from torch import nn
from .resnet import dresnet_backbone, dresnet_backbone_each_stage, dresnet_fpn_backbone, resnet_backbone, resnet_backbone_each_stage
from .swintransformer import swintransformer_backbone
from torch.hub import load_state_dict_from_url

model_urls = {
            'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
                'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
                    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
                        'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
                            'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth'}
def build_backbone(cfgs, fpn=False):
    backbone_name = cfgs.get("backbone", None)
    fpn = cfgs.get("fpn", False)
    kwargs = {}
    dilation = cfgs.get("dilation", False)
    pretrained = cfgs.get("pretrained", False)
    return_each_stage = cfgs.get("return_each_stage", False)
    if dilation:
        kwargs.update({"replace_stride_with_dilation": [False, True, True]})
    if fpn:
        if backbone_name.startswith('resnet'):
            from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
            backbone = resnet_fpn_backbone(backbone_name, pretrained=pretrained, **kwargs)
        elif backbone_name.startswith('dresnet'):
            backbone = dresnet_fpn_backbone(int(backbone_name[7:]), **kwargs)
        else:
            NotImplementedError
    elif return_each_stage:
        if backbone_name.startswith('resnet'):
            backbone = resnet_backbone_each_stage(int(backbone_name[6:]), **kwargs)
            if pretrained:
               state_dict = load_state_dict_from_url(model_urls[backbone_name], progress=True)
               backbone.load_state_dict(state_dict)#, strict=False)
        elif backbone_name.startswith('dresnet'):
            backbone = dresnet_backbone_each_stage(int(backbone_name[7:]), **kwargs)
        else:
            NotImplementedError
    else:
        if backbone_name.startswith('resnet'):
            backbone = resnet_backbone(int(backbone_name[6:]), **kwargs)
            if pretrained:
               state_dict = load_state_dict_from_url(model_urls[backbone_name], progress=True)
               print(state_dict.keys())
               backbone.load_state_dict(state_dict)#, strict=False)
        elif backbone_name.startswith('dresnet'):
            backbone = dresnet_backbone(int(backbone_name[7:]), **kwargs)
        elif backbone_name.startswith('densenet'):
            backbone = densenet_backbone(int(backbone_name[8:]), **kwargs)
        elif backbone_name == "swintransformer":
            backbone = swintransformer_backbone(cfgs)
        else:
            NotImplementedError
    return backbone

def densenet_backbone(index, **kwargs):
    if index == 121:
        from torchvision.models.densenet import densenet121
        densenet = densenet121(True)
    elif index == 161:
        from torchvision.models.densenet import densenet161
        densenet = densenet161(True)
    elif index == 169:
        from torchvision.models.densenet import densenet169
        densenet = densenet169(True)
    elif index == 201:
        from torchvision.models.densenet import densenet201
        densenet = densenet201(True)
    else:
        NotImplementedError
    return densenet.features
