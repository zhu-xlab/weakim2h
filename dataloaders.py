import os
import numpy as np
from tqdm import tqdm
import torch
from skimage import io
import torchvision.transforms as tfs

def get_train_val_dataloaders(cfgs):
    batch_size = int(cfgs.get('batch_size', 8))
    num_workers = int(cfgs.get('num_workers', 4))
    image_size = int(cfgs.get('image_size', 256))
    crop = cfgs.get('crop', None)

    normalize = bool(cfgs.get('normalize', True))
    num_classes = int(cfgs.get("num_classes", 1000))

    data_dir = cfgs.get('data_dir', 'data/gbh/')
    data_train = cfgs.get("data_train", 'data/gbh/train.txt')
    data_val = cfgs.get("data_val", 'data/gbh/val.txt')
    data_noise = cfgs.get("data_noise", None)

    if isinstance(data_train, str):
        data_train = [data_train]
    if isinstance(data_val, str):
        data_val = [data_val]

    if not os.path.exists(os.path.join(data_dir, 'image_stats.pickle')):
        image_paths = get_image_list(data_dir, data_train+data_val, False)
        online_get_image_stats(data_dir, image_paths)

    if not os.path.exists(os.path.join(data_dir, 'ndsm_stats.pickle')):
        ndsm_paths = get_image_list(data_dir, data_train+data_val, True)
        online_get_ndsm_stats(data_dir, ndsm_paths)
    
    overfit = bool(cfgs.get('overfit', False))
    train_loader = val_loader = None
    
    get_loader = lambda **kargs: get_tri_image_loader(**kargs, data_dir=data_dir, image_size=image_size, \
        crop=crop, num_workers=num_workers, normalize=normalize, overfit=overfit,
        num_classes=num_classes)

    assert os.path.isdir(data_dir), "Data directory does not exist: %s" %data_dir
    print(f"Loading training data from {data_train}")
    train_loader = get_loader(data_split=data_train, data_noise=data_noise, is_validation=False, batch_size=batch_size)
    print(f"Loading validation data from {data_val}")
    if overfit:
        val_loader = train_loader
    else:
        val_loader = get_loader(data_split=data_val, is_validation=True, batch_size=batch_size)

    return train_loader, val_loader

def get_test_dataloaders(cfgs):
    num_workers = int(cfgs.get('num_workers', 4))
    image_size = int(cfgs.get('image_size', 256))
    crop = cfgs.get('crop', None)
    normalize = bool(cfgs.get('normalize', True))

    data_dir = cfgs.get('data_dir', 'data/gbh/')
    data_test = cfgs.get("data_test", None)

    if data_test is None:
        if "gbh" in data_dir:
            data_test = {
                "SAO+": "splits/gbh/SAO+/test.txt", 
                "GUA+": "splits/gbh/GUA+/test.txt", 
                "split1+": "splits/gbh/split1+/test.txt", 
                "split2+": "splits/gbh/split2+/test.txt",
                "LOS+": "splits/gbh/LOS+/test.txt",
                "MDN+": "splits/gbh/MDN+/test.txt"
                }
        elif "dfc" in data_dir:
            data_test = {
                "id": "splits/dfc23_by_domain/test_id.txt",
                "Brasilia": "splits/dfc23_by_domain/test_Brasilia.txt",
                "NewDelhi": "splits/dfc23_by_domain/test_NewDelhi.txt",
                "SaoLuis": "splits/dfc23_by_domain/test_SaoLuis.txt",
                "Rio": "splits/dfc23_by_domain/test_Rio.txt"
                    }

    test_loader = {}
    get_loader = lambda **kargs: get_tri_image_loader(**kargs, data_dir=data_dir, image_size=image_size, \
        crop=crop, normalize=normalize, num_workers=num_workers, batch_size=1)

    assert os.path.isdir(data_dir), "Data directory does not exist: %s" %data_dir
    print(f"Loading testing data from {data_test}")
    for name, data in data_test.items():
        test_loader.update({name: get_loader(data_split=[data], is_validation=True)})
    return test_loader

def online_get_image_stats(data_dir, image_paths):
    sum_x = np.zeros(3)
    sum_x2 = np.zeros(3)
    sum_size = 0
    for image_path in tqdm(image_paths, desc="Computing image stats ..."):
        img = io.imread(image_path).astype(int).reshape(-1,3)
        sum_x += img.sum(axis=0)
        sum_x2 += (img*img).sum(axis=0)
        sum_size += img[:, 0].size
    mean = sum_x / sum_size
    std = list(np.sqrt(sum_x2/sum_size - mean*mean))
    mean = list(mean)
    torch.save([mean, std], os.path.join(data_dir, 'image_stats.pickle'))
    return mean, std

def online_get_ndsm_stats(data_dir, image_paths):
    sum_x = 0
    sum_x2 = 0
    sum_size = 0
    minh = 0
    maxh = 0
    for image_path in tqdm(image_paths, desc="Computing ndsm stats ..."):
        img = io.imread(image_path).flatten()
        img = np.nan_to_num(img)
        sum_x += img.sum()
        sum_x2 += (img**2).sum()
        sum_size += img.size
        minh = img.min() if img.min()<minh else minh
        maxh = img.max() if img.max()>maxh else maxh
    minh = 0 if minh < 0 else minh
    mean = sum_x / sum_size
    std = np.sqrt(sum_x2/sum_size - mean**2)
    
    count = np.zeros(int(np.ceil(maxh)))
    for image_path in image_paths:
        img = io.imread(image_path).flatten()
        img = np.nan_to_num(img)
        img = np.clip(np.floor(img), a_min=0, a_max=None).astype(np.int64)
        res = np.bincount(img)
        count[:res.size] += res
        
    torch.save([mean, std, minh, maxh, count], os.path.join(data_dir, 'ndsm_stats.pickle'))
    return mean, std, minh, maxh, count


class GBHDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, data_mode, data_noise, image_size=256, crop=None, normalize=True, is_validation=False,\
        overfit=False):
        super(GBHDataset, self).__init__()
        self.root = data_dir
        self.data_noise = data_noise
        self.paths = make_gbh_dataset(data_dir, data_mode, data_noise=data_noise, overfit=overfit)
        self.size = len(self.paths)
        self.image_size = image_size
        self.crop = crop
        self.normalize = normalize

        image_stats_file = os.path.join(data_dir, 'image_stats.pickle')
        self.mean, self.std = torch.load(image_stats_file)

    def transform_ndsm(self, img):
        img_shifted = np.log(img - self.ndsm_min + 1)
        cls = np.floor(img_shifted / self.slope * self.num_classes)
        return cls

    def transform(self, img):
        if img.shape[0]>3:
            img = img[:3]
        if self.crop:
            if isinstance(self.crop, int):
                img = tfs.CenterCrop(self.crop, antialias=None)(img)
            else:
                assert len(self.crop) == 4, 'Crop size must be an integer for center crop, or a list of 4 integers (y0,x0,h,w)'
                img = tfs.functional.crop(img, *self.crop, antialias=None)
        if self.normalize:
            img = tfs.functional.normalize(img, self.mean, self.std)
        return img

    def __getitem__(self, index):
        image_path, ndsm_path, mask_path = self.paths[index]
        file_idx = os.path.basename(image_path).split('_IMG')[0]
        image = torch.tensor(io.imread(image_path).astype(np.float32).transpose(2, 0, 1))

        if os.path.exists(ndsm_path):
            ndsm = np.nan_to_num(np.float32(io.imread(ndsm_path))).clip(0)
        gt_dict = {"ndsm": torch.tensor(ndsm)[None, :, :]}

        if file_idx[:3] in LABELS:
            data_label = LABELS[file_idx[:3]]
        else:
            if self.data_noise:
                data_label = 1
            else:
                data_label = 0

        gt_dict.update({
            "label": data_label
        })
            
        if os.path.exists(mask_path):
            mask = np.float32(io.imread(mask_path))
        else:
            mask = np.zeros_like(ndsm)
        gt_dict.update({"mask": torch.tensor(mask)[None, :, :]})

        return file_idx, self.transform(image), gt_dict

    def __len__(self):
        return self.size

    def name(self):
        return 'GBHDataset'

## multiple image dataset with every subfolder in the data_dir ##
def make_gbh_dataset(dir, mode, data_noise=False, overfit=False):
    if data_noise:
        folder_name = ['image', 'noisy_ndsm', 'mask']
        file_suffix = ['_IMG.tif', '_AGL.tif', '_BLG.tif']
    else:
        folder_name = ['image', 'ndsm', 'mask']
        file_suffix = ['_IMG.tif', '_AGL.tif', '_BLG.tif']

    images = []
    with open(mode, 'r') as f:
        lines = f.readlines()
        if overfit:
            lines = lines[:2]
        for line in lines:
            image = []
            line = line.rstrip()
            for folder, suffix in zip(folder_name, file_suffix):
                image.append(os.path.join(dir, folder, line+suffix))
            images.append(image)
    return images

def get_image_list(dir, mode, ndsm=False):
    images = []
    for m in mode:
        with open(m, 'r') as f:
            lines = f.readlines()
            for line in lines:
                line = line.rstrip()
                if ndsm:
                    images.append(os.path.join(dir, 'ndsm', line+'_AGL.tif'))
                else:
                    images.append(os.path.join(dir, 'image', line+'_IMG.tif'))
    return images


def get_tri_image_loader(data_dir, data_split, data_noise=None, is_validation=False, batch_size=8, num_workers=4, \
    image_size=256, crop=None, normalize=True, overfit=False, ordinal=False, num_classes=1000, drop_last=False):
    datasets = []
    if data_noise is None:
        data_noise = [False for _ in data_split]
    for ds, dn in zip(data_split, data_noise):
        datasets.append(GBHDataset(data_dir, ds, dn, image_size=image_size, crop=crop, normalize=normalize, \
        is_validation=is_validation, overfit=overfit))
    dataset = torch.utils.data.ConcatDataset(datasets)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=not is_validation,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last
    )
    return loader

if __name__ == "__main__":
    data_dir = 'data/gbh_old'
    data_mode = '/repos/data/split1/train.txt'
    image_list = make_gbh_dataset(data_dir, data_mode)
    print(len(image_list), image_list[0])
