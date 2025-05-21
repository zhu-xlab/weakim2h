import torch
import argparse
import wandb
import os
from datetime import datetime
import time
from tqdm import tqdm

from utils.commons import AverageMeter, UpdatableDict, convert_from_string, data_to_device, load_yaml, \
    fix_seed_for_reproducability, save_config
from utils.build import get_model_and_optimizer
from dataloaders import get_train_val_dataloaders


def parse_arguments():
    parser = argparse.ArgumentParser(description='Training configuration')
    parser.add_argument('--config', default=None, help='Specify a config file path')
    parser.add_argument('--exp_config', default=None, help='Specify an experiment config file path')
    parser.add_argument('--restore', action='store_true', help='Restore the run')
    parser.add_argument('--overfit', action='store_true', help='Overfit on small batches for debugging')
    args, unknown_raw = parser.parse_known_args()
    unknown = []
    for ur in unknown_raw:
        unknown.extend(ur.split("="))
    return args, unknown

def train(cfgs, logger, train_dataloader, val_dataloader, model, optimizer, checkpoint_name=None):
    patience = int(cfgs.get("patience", cfgs["max_epochs"]))
    curr_patience = 0
    metric_names = cfgs.get("early_stopping", None)
    metric_modes = cfgs.get("early_stopping_mode", ['max'])
    
    early_stopping = False
    if metric_names is not None:
        early_stopping = True
        best_metric_init = {}
        for metric_name, metric_mode in zip(metric_names, metric_modes):
            if metric_mode == "max":
                best_metric_init[metric_name] = -999
            else:
                best_metric_init[metric_name] = 999
    
    if cfgs["restore"]:
        chkpt_name = checkpoint_name if checkpoint_name is not None else 'checkpoint_last.pth.tar'
        chkpt_file = os.path.join(cfgs["experiment_dir"], chkpt_name)
        if os.path.exists(chkpt_file):
            chkpt = torch.load(chkpt_file)
            global_step = chkpt["step"]
            start_epoch = chkpt["epoch"]+1

            model.load_state_dict(chkpt["state_dict"])
            optimizer.load_state_dict(chkpt["optimizer"])
            if cfgs["early_stopping"] is not None:
                curr_patience = chkpt.get("patience", 0)
                best_metric = chkpt.get("best_metric", best_metric_init)
        else:
            global_step = 0
            start_epoch = 1
            if cfgs["early_stopping"] is not None:
                best_metric = best_metric_init
                curr_patience = 0
    else:
        global_step = 0
        start_epoch = 1
        if cfgs["early_stopping"] is not None:
            best_metric = best_metric_init
            curr_patience = 0
    
    if curr_patience == patience:
        return

    for epoch in range(start_epoch, int(cfgs["max_epochs"])):
        model.train()
        loss_train = AverageMeter()
        for image_idx, image, gt in tqdm(train_dataloader, desc=f"Epoch {epoch}: training ..."):
            global_step += 1
            log_flag = (global_step % int(cfgs["log_interval"]) == 0)

            image = data_to_device(image, device=cfgs["device"])
            gt = data_to_device(gt, device=cfgs["device"])
            losses, pred = model(image, gt)
            loss_total = losses["loss_total"]
            loss_train.update(loss_total.item(), len(image))

            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()
            
            if log_flag:
                log_dict = {
                    'step': global_step,
                    'epoch': epoch
                }
                
                log_dict.update({'train/'+key: loss for key, loss in losses.items()})
                log_dict.update(model.vis(image, pred, gt, image_idx=image_idx))
                logger.log(log_dict)
        logger.log({
            'epoch': epoch,
            'train/loss_avg': loss_train.avg
        })

        model.eval()
        loss_val = AverageMeter()
        eval_dict = UpdatableDict()
        with torch.no_grad():
            for image_idx, image, gt in tqdm(val_dataloader, desc=f"Epoch {epoch}: validating ..."):
                image = data_to_device(image, device=cfgs["device"])
                gt = data_to_device(gt, device=cfgs["device"])
                losses, pred, eval_params = model(image, gt)
                loss_val.update(losses["loss_total"].item(), len(image))
                eval_dict.update(eval_params)

        save_dict = {
            'step': global_step,
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
        }

        log_dict = {'epoch': epoch}
        log_dict.update({'val/loss_total': loss_val.avg})
        log_dict.update(model.vis(image, pred, gt, True, image_idx=image_idx))

        if early_stopping:
            eval_res = model.evaluate(eval_dict())
            log_dict.update(eval_res)
            no_stop_flag = []
            for metric_name, metric_mode in zip(metric_names, metric_modes):
                print(f"=================={metric_name}: {log_dict[metric_name]}=======================")
                if ((metric_mode == 'max') & (log_dict[metric_name] > best_metric[metric_name])) | \
                ((metric_mode == 'min') & (log_dict[metric_name] < best_metric[metric_name])):
                    best_metric[metric_name] = log_dict[metric_name]
                    no_stop_flag.append(True)
                    curr_patience = 0
                    print("=======================New Best Model!=========================")
                else:
                    no_stop_flag.append(False)

            if not any(no_stop_flag):
                curr_patience += 1
            else:
                save_dict.update({
                    'best_metric': best_metric,
                })
                for metric_name, no_stop in zip(metric_names, no_stop_flag):
                    if no_stop:
                        if '/' in metric_name:
                            metric_name = metric_name.split('/')[-1]
                        torch.save(save_dict, os.path.join(cfgs["experiment_dir"], 'checkpoint_best_{:s}.pth.tar'.format(metric_name)))
        save_dict.update({
            "patience": curr_patience
        })
        logger.log(log_dict)
        
        if (epoch % cfgs["checkpoint_interval"]) == 0:
            torch.save(save_dict, os.path.join(cfgs["experiment_dir"], 'checkpoint_{:03d}.pth.tar'.format(epoch))) 
        
        torch.save(save_dict, os.path.join(cfgs["experiment_dir"], 'checkpoint_last.pth.tar'))

        if early_stopping & (curr_patience == patience):
            print(f"Epoch {epoch}: maximum patience reached, early stopping ...")
            break

def main():
    args, unknown = parse_arguments()
    cfgs = {}

    if not args.restore:
        assert (args.config is not None) \
            & (args.exp_config is not None) \
            & os.path.isfile(args.config) \
            & os.path.isfile(args.exp_config), "Config files should be specified and exist"

        cfgs = load_yaml(args.config)
        cfgs.update(load_yaml(args.exp_config))
        cfgs["restore"] = False
        cfgs["overfit"] = args.overfit
        cfgs["checkpoint_dir"] = os.path.join(cfgs["checkpoint_dir"], cfgs["model"])
        cfgs["experiment_dir"] = os.path.join(cfgs["checkpoint_dir"], datetime.now().strftime('%y%m%d_%H%M%S'))
        if cfgs["overfit"]:
            cfgs["log_interval"] = 1
            #cfgs["early_stopping"] = None
            cfgs["checkpoint_interval"] = cfgs["max_epochs"]
            cfgs["batch_size"] = 1#2 if cfgs["model"] != "adabins_global" else 1
            cfgs["patience"] = cfgs["max_epochs"]
        
        print(f"Starting from {args.exp_config}...")

    else:
        assert (args.exp_config is not None) \
            & os.path.isfile(args.exp_config), "Experiment config file should be specified and exist"
        cfgs = load_yaml(args.exp_config)

        print(f"Restoring from {args.exp_config}...")
        cfgs['restore'] = True

    run_id = cfgs.get("wandb_run_id", None)

    if unknown:
        assert (len(unknown)%2==0), "Misc variables should be in pairs, key and value"
        for key, value in zip(unknown[0::2], unknown[1::2]):
            cfgs[key] = convert_from_string(value)
    
    
    project = cfgs.get("project", 'weakly')
    runname = cfgs.get("name", None)
    logger = wandb.init(project=project, entity='chen_sn', id=run_id, resume='allow', name=runname)
    cfgs["wandb_run_id"] = logger.id

    # print(cfgs)
    save_config(cfgs, os.path.join(cfgs["experiment_dir"], 'config.yaml'))
    logger.config.update(cfgs, allow_val_change=True)
    seed = int(cfgs.get("seed", 42))
    fix_seed_for_reproducability(seed)
 
    train_loader, val_loader = get_train_val_dataloaders(cfgs)
    model, optimizer = get_model_and_optimizer(cfgs)
    model.to(cfgs["device"])
    logger.watch(model)
        
    train(cfgs, logger, train_loader, val_loader, model, optimizer)

def main_callable(gpuId, dataconfig, modelconfig, restore):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpuId
    
    if not restore:
        assert (dataconfig is not None) \
            & (modelconfig is not None) \
            & os.path.isfile(dataconfig) \
            & os.path.isfile(modelconfig), "Config files should be specified and exist"

        cfgs = load_yaml(dataconfig)
        cfgs.update(load_yaml(modelconfig))
        cfgs["restore"] = False
        cfgs["checkpoint_dir"] = os.path.join(cfgs["checkpoint_dir"], cfgs["model"])
        cfgs["experiment_dir"] = os.path.join(cfgs["checkpoint_dir"], datetime.now().strftime('%y%m%d_%H%M%S'))        
        print(f"Starting from {modelconfig}...")

    else:
        assert (modelconfig is not None) \
            & os.path.isfile(modelconfig), "Experiment config file should be specified and exist"
        cfgs = load_yaml(modelconfig)

        print(f"Restoring from {modelconfig}...")
        cfgs['restore'] = True

    run_id = cfgs.get("wandb_run_id", None)  
    project = cfgs.get("project", 'weakly')
    runname = cfgs.get("name", None)
    logger = wandb.init(project=project, entity='chen_sn', id=run_id, resume='allow', name=runname)
    cfgs["wandb_run_id"] = logger.id

    save_config(cfgs, os.path.join(cfgs["experiment_dir"], 'config.yaml'))
    logger.config.update(cfgs, allow_val_change=True)
    seed = int(cfgs.get("seed", 42))
    fix_seed_for_reproducability(seed)
 
    train_loader, val_loader = get_train_val_dataloaders(cfgs)
    model, optimizer = get_model_and_optimizer(cfgs)
    model.to(cfgs["device"])
    logger.watch(model)
    
    torch.autograd.set_detect_anomaly(True)
    train(cfgs, logger, train_loader, val_loader, model, optimizer)
    return os.path.join(cfgs["experiment_dir"], "config.yaml")

if __name__ == "__main__":
    main()
