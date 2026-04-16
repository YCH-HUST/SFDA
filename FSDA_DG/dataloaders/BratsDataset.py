# Dataloader for brain tumor images
import glob
import numpy as np
import dataloaders.niftiio as nio
import dataloaders.transform_utils as trans
import torch
import os
import platform
import torch.utils.data as torch_data
import math
import itertools
from .location_scale_augmentation import LocationScaleAugmentation

hostname = platform.node()
# folder for datasets
BASEDIR = '/home/slam/qzx/dataset/Brats_2018/LGG'
print(f'Running on machine {hostname}, using dataset from {BASEDIR}')
LABEL_NAME = ["bg", "tumor"]

from dataloaders.niftiio import read_nii_bysitk

class mean_std_norm(object):
    def __init__(self, mean=None, std=None):
        self.mean = mean
        self.std = std

    def __call__(self, x_in):
        if self.mean is None:
            return (x_in - x_in.mean()) / x_in.std()
        else:
            return (x_in - self.mean) / self.std

def get_normalize_op(fids, domain=False):
    def get_statistics(scan_fids):
        total_val = 0
        n_pix = 0
        for fid in scan_fids:
            in_img = read_nii_bysitk(fid)
            total_val += in_img.sum()
            n_pix += np.prod(in_img.shape)
            del in_img
        meanval = total_val / n_pix

        total_var = 0
        for fid in scan_fids:
            in_img = read_nii_bysitk(fid)
            total_var += np.sum((in_img - meanval) ** 2)
            del in_img
        var_all = total_var / n_pix

        global_std = var_all ** 0.5

        return meanval, global_std
    
    if not domain:
        return mean_std_norm()
    else:
        _mean, _std = get_statistics(fids)
        return mean_std_norm(_mean, _std)

class BratsDataset(torch_data.Dataset):
    def __init__(self, mode, transforms, base_dir, domains: list, idx_pct=[0.7, 0.1, 0.2], tile_z_dim=3, extern_norm_fn=None, location_scale=False):
        """
        Args:
            mode:               'train', 'val', 'test', 'test_all'
            transforms:         data augmentations
            base_dir:           base directory for dataset
            domains:            list of modalities ['t2', 'flair']
            idx_pct:            train-val-test split
            tile_z_dim:         z dimension for tiling
            extern_norm_fn:     external normalization function
            location_scale:     whether to use location scale augmentation
        """
        super(BratsDataset, self).__init__()
        self.transforms = transforms
        self.is_train = True if mode == 'train' else False
        self.phase = mode
        self.domains = domains
        self.all_label_names = LABEL_NAME
        self.nclass = len(LABEL_NAME)
        self.tile_z_dim = tile_z_dim
        self._base_dir = base_dir
        self.idx_pct = idx_pct

        # Get all patient folders
        self.patient_folders = {}
        for _domain in self.domains:
            # Get all patient folders from train, val, test subdirectories
            train_folders = glob.glob(os.path.join(self._base_dir, 'train', 'Brats18_*'))
            val_folders = glob.glob(os.path.join(self._base_dir, 'val', 'Brats18_*'))
            test_folders = glob.glob(os.path.join(self._base_dir, 'test', 'Brats18_*'))
            
            all_folders = train_folders + val_folders + test_folders
            # Extract patient IDs from folder paths
            self.patient_folders[_domain] = sorted([os.path.basename(folder) for folder in all_folders])

        self.scan_ids = self.__get_scanids(mode, idx_pct)
        self.sample_list = self.__search_samples(self.scan_ids)
        
        if self.is_train:
            self.pid_curr_load = self.scan_ids
        elif mode == 'val':
            self.pid_curr_load = self.scan_ids
        elif mode == 'test':
            self.pid_curr_load = self.scan_ids
        elif mode == 'test_all':
            self.pid_curr_load = self.scan_ids

        # Get normalization function
        img_fids = []
        for _domain, domain_samples in self.sample_list.items():
            for patient_id, sample_info in domain_samples.items():
                img_fids.append(sample_info["img_fid"])
        
        if img_fids:
            self.normalize_op = extern_norm_fn(img_fids)
        else:
            self.normalize_op = mean_std_norm()

        print(f'For {self.phase} on {[_dm for _dm in self.domains]} using {len(self.pid_curr_load[self.domains[0]])} patients')

        # Load to memory
        self.actual_dataset = self.__read_dataset()
        self.size = len(self.actual_dataset)
        
        if location_scale:
            print(f'Applying Location Scale Augmentation on {mode} split')
            self.location_scale = LocationScaleAugmentation(vrange=(0., 1.), background_threshold=0.01)
        else:
            self.location_scale = None

    def __get_scanids(self, mode, idx_pct):
        """
        Split patients into train/val/test
        """
        tr_ids = {}
        val_ids = {}
        te_ids = {}
        te_all_ids = {}

        for _domain in self.domains:
            patient_list = self.patient_folders[_domain]
            dset_size = len(patient_list)
            tr_size = round(dset_size * idx_pct[0])
            val_size = math.floor(dset_size * idx_pct[1])
            te_size = dset_size - tr_size - val_size

            te_ids[_domain] = patient_list[:te_size]
            val_ids[_domain] = patient_list[te_size:te_size + val_size]
            tr_ids[_domain] = patient_list[te_size + val_size:]
            te_all_ids[_domain] = list(itertools.chain(tr_ids[_domain], te_ids[_domain], val_ids[_domain]))

        if self.phase == 'train':
            return tr_ids
        elif self.phase == 'val':
            return val_ids
        elif self.phase == 'test':
            return te_ids
        elif self.phase == 'test_all':
            return te_all_ids

    def __search_samples(self, scan_ids):
        """Search for image and label files for each patient"""
        out_list = {}
        
        for _domain, id_list in scan_ids.items():
            out_list[_domain] = {}
            for patient_id in id_list:
                curr_dict = {}
                
                # Search for the patient folder in train, val, test subdirectories
                patient_path = None
                for split in ['train', 'val', 'test']:
                    potential_path = os.path.join(self._base_dir, split, patient_id)
                    if os.path.exists(potential_path):
                        patient_path = potential_path
                        break
                
                if patient_path is None:
                    print(f"Warning: Patient {patient_id} not found in any split")
                    continue
                
                # Find image file with the specified modality
                img_pattern = os.path.join(patient_path, f"*{_domain}.nii.gz")
                img_files = glob.glob(img_pattern)
                
                if not img_files:
                    print(f"Warning: No {_domain} image found for patient {patient_id}")
                    continue
                
                img_file = img_files[0]
                
                # Find label file
                label_pattern = os.path.join(patient_path, "*seg.nii.gz")
                label_files = glob.glob(label_pattern)
                
                if not label_files:
                    print(f"Warning: No label file found for patient {patient_id}")
                    continue
                
                label_file = label_files[0]
                
                curr_dict["img_fid"] = img_file
                curr_dict["lbs_fid"] = label_file
                curr_dict["patient_path"] = patient_path
                
                out_list[_domain][patient_id] = curr_dict
        
        return out_list

    def __read_dataset(self):
        """Read the dataset into memory, taking middle 10 slices from each volume"""
        out_list = []
        self.info_by_scan = {}
        
        for _domain, _sample_list in self.sample_list.items():
            for patient_id, itm in _sample_list.items():
                if patient_id not in self.pid_curr_load[_domain]:
                    continue

                try:
                    # Read image
                    img, _info = nio.read_nii_bysitk(itm["img_fid"], peel_info=True)
                    img = np.float32(img)
                    
                    # Read label
                    lb = nio.read_nii_bysitk(itm["lbs_fid"])
                    lb = np.float32(lb)
                    
                    # Convert multi-class labels to binary (0 vs non-0)
                    lb = (lb > 0).astype(np.float32)
                    
                    # Store volume info for normalization
                    if self.normalize_op.mean is not None:
                        vol_info = {
                            'vol_vmin': img.min(),
                            'vol_vmax': img.max(),
                            'vol_mean': self.normalize_op.mean,
                            'vol_std': self.normalize_op.std
                        }
                    else:
                        vol_info = {
                            'vol_vmin': img.min(),
                            'vol_vmax': img.max(),
                            'vol_mean': img.mean(),
                            'vol_std': img.std()
                        }
                    
                    # Normalize image
                    img = self.normalize_op(img)
                    
                    # Transpose to (H, W, D) format
                    img = np.transpose(img, (1, 2, 0))
                    lb = np.transpose(lb, (1, 2, 0))
                    
                    assert img.shape[-1] == lb.shape[-1], f"Image and label depth mismatch: {img.shape[-1]} vs {lb.shape[-1]}"
                    
                    total_slices = img.shape[-1]
                    
                    # Take middle 10 slices
                    start_slice = max(0, (total_slices - 10) // 2)
                    end_slice = min(total_slices, start_slice + 10)
                    
                    if end_slice <= start_slice:
                        print(f"Warning: Not enough slices for patient {patient_id}, using all available")
                        start_slice = 0
                        end_slice = total_slices
                    
                    selected_slices = list(range(start_slice, end_slice))
                    
                    if not selected_slices:
                        print(f"Warning: No slices selected for patient {patient_id}")
                        continue
                    
                    # Add selected slices to dataset
                    for i, slice_idx in enumerate(selected_slices):
                        is_start = (i == 0)
                        is_end = (i == len(selected_slices) - 1)
                        
                        out_list.append({
                            "img": img[..., slice_idx:slice_idx + 1],
                            "lb": lb[..., slice_idx:slice_idx + 1],
                            "is_start": is_start,
                            "is_end": is_end,
                            "domain": _domain,
                            "nframe": len(selected_slices),
                            "scan_id": _domain + "_" + patient_id,
                            "z_id": slice_idx,
                            "vol_info": vol_info
                        })
                        
                    self.info_by_scan[_domain + '_' + patient_id] = _info
                    
                except Exception as e:
                    print(f"Error loading patient {patient_id}: {e}")
                    continue
        
        print(f"Loaded {len(out_list)} slices from {len(self.sample_list[self.domains[0]])} patients")
        return out_list

    def __getitem__(self, index):
        index = index % len(self.actual_dataset)
        curr_dict = self.actual_dataset[index]
        
        if self.is_train:
            if self.location_scale is not None:
                img = curr_dict["img"].copy()
                lb = curr_dict["lb"].copy()
                img = self.denorm_(img, curr_dict['vol_info'])

                GLA = self.location_scale.Global_Location_Scale_Augmentation(img.copy())
                GLA = self.renorm_(GLA, curr_dict['vol_info'])

                LLA = self.location_scale.Local_Location_Scale_Augmentation(img.copy(), lb.astype(np.int32))
                LLA = self.renorm_(LLA, curr_dict['vol_info'])
                
                comp = np.concatenate([GLA, LLA, curr_dict["lb"]], -1)
                if self.transforms:
                    timg, lb = self.transforms(comp, c_img=2, c_label=1, nclass=self.nclass, 
                                             is_train=self.is_train, use_onehot=False)
                    GLA, LLA = np.split(timg, 2, -1)
                img = GLA
                aug_img = LLA
                aug_img = np.float32(aug_img)
                aug_img = np.transpose(aug_img, (2, 0, 1))
                aug_img = torch.from_numpy(aug_img)
            else:
                comp = np.concatenate([curr_dict["img"], curr_dict["lb"]], axis=-1)
                if self.transforms:
                    img, lb = self.transforms(comp, c_img=1, c_label=1, nclass=self.nclass, 
                                            is_train=self.is_train, use_onehot=False)
                aug_img = 1
        else:
            img = curr_dict['img']
            lb = curr_dict['lb']
            aug_img = 1

        img = np.float32(img)
        lb = np.float32(lb)

        img = np.transpose(img, (2, 0, 1))
        lb = np.transpose(lb, (2, 0, 1))

        img = torch.from_numpy(img)
        lb = torch.from_numpy(lb)

        if self.tile_z_dim > 1:
            img = img.repeat([self.tile_z_dim, 1, 1])
            assert img.ndimension() == 3

        is_start = curr_dict["is_start"]
        is_end = curr_dict["is_end"]
        nframe = np.int32(curr_dict["nframe"])
        scan_id = curr_dict["scan_id"]
        z_id = curr_dict["z_id"]

        sample = {
            "images": img,
            "labels": lb[0].long(),
            "is_start": is_start,
            "is_end": is_end,
            "nframe": nframe,
            "scan_id": scan_id,
            "z_id": z_id,
            "aug_images": aug_img,
        }
        return sample

    def denorm_(self, img, vol_info):
        """Denormalize image to [0, 1] range"""
        vmin, vmax, vmean, vstd = vol_info['vol_vmin'], vol_info['vol_vmax'], vol_info['vol_mean'], vol_info['vol_std']
        return ((img * vstd + vmean) - vmin) / (vmax - vmin)

    def renorm_(self, img, vol_info):
        """Renormalize image from [0, 1] range back to original distribution"""
        vmin, vmax, vmean, vstd = vol_info['vol_vmin'], vol_info['vol_vmax'], vol_info['vol_mean'], vol_info['vol_std']
        return ((img * (vmax - vmin) + vmin) - vmean) / vstd

    def __len__(self):
        return len(self.actual_dataset)

tr_func = trans.transform_with_label(trans.tr_aug)
from functools import partial

def get_training(modality, location_scale, idx_pct=[0.7, 0.1, 0.2], tile_z_dim=3):
    return BratsDataset(
        idx_pct=idx_pct,
        mode='train',
        domains=modality,
        transforms=tr_func,
        base_dir=BASEDIR,
        extern_norm_fn=partial(get_normalize_op, domain=True),
        tile_z_dim=tile_z_dim,
        location_scale=location_scale
    )

def get_validation(modality, idx_pct=[0.7, 0.1, 0.2], tile_z_dim=3):
    return BratsDataset(
        idx_pct=idx_pct,
        mode='val',
        transforms=None,
        domains=modality,
        base_dir=BASEDIR,
        extern_norm_fn=partial(get_normalize_op, domain=False),
        tile_z_dim=tile_z_dim
    )

def get_test(modality, tile_z_dim=3, idx_pct=[0.7, 0.1, 0.2]):
    return BratsDataset(
        idx_pct=idx_pct,
        mode='test',
        transforms=None,
        domains=modality,
        extern_norm_fn=partial(get_normalize_op, domain=False),
        base_dir=BASEDIR,
        tile_z_dim=tile_z_dim
    )

def get_test_all(modality, tile_z_dim=3, idx_pct=[0.7, 0.1, 0.2]):
    return BratsDataset(
        idx_pct=idx_pct,
        mode='test_all',
        transforms=None,
        domains=modality,
        extern_norm_fn=partial(get_normalize_op, domain=False),
        base_dir=BASEDIR,
        tile_z_dim=tile_z_dim
    )