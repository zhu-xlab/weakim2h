import torch

def get_model_and_optimizer(cfgs, test=False):
    if cfgs["model"] == "ensemble+unet":
        from ensembleplus_unet import EnsemblePlus
        model = EnsemblePlus(cfgs)
    elif cfgs["model"] == "ensemble+adabins":
        from ensembleplus_adabins import EnsemblePlusAdaBins
        model = EnsemblePlusAdaBins(cfgs)
    elif cfgs["model"] == "ensemble+im2h":
        from ensembleplus_im2h import EnsemblePlusIm2H
        model = EnsemblePlusIm2H(cfgs)

    else:
        raise NotImplementedError
    if test:
        return model
        
    if cfgs["optimizer"] == "Adam":
        from torch.optim import Adam
        optim = Adam
    elif cfgs["optimizer"] == "AdamW":
        from torch.optim import AdamW
        optim = AdamW
    else:
        raise NotImplementedError

    optimizer = optim(filter(lambda x: x.requires_grad, model.parameters()), lr=cfgs["lr"])
    return model, optimizer
