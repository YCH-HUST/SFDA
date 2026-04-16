import torch.utils.data as data
import os
import glob
import torch
import numpy as np
import random, math
import nibabel as nib
from .transformations import get_transform, get_transform_strong_Weak

class Brats_MyDataset(data.Dataset):
    def __init__(self, rootdir, sites, phase='train', split_train=False, weak_strong_aug=False):

        self.rootdir = rootdir
        self.sites = sites
        self.phase = phase
        self.weak_strong_aug = weak_strong_aug
        self.all_data_path = []  # 存储每个切片的文件路径
        self.name_list = []      # 存储每个切片的名称
        self.site_list = []      # 存储每个切片的站点信息

        if self.weak_strong_aug:
            self.augmenter_w, self.augmenter_s = get_transform_strong_Weak(self.phase, New_size=(256, 256))
        else:
            self.augmenter = get_transform(self.phase, New_size=(256, 256))
        
        # 确定数据目录
        for site in sites:
            if split_train:
                data_dir = os.path.join(self.rootdir, 'train')
            else:
                data_dir = os.path.join(self.rootdir, 'test')
            
            # 获取所有患者文件夹
            patient_folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]
            
            for patient_folder in patient_folders:
                patient_path = os.path.join(data_dir, patient_folder)
                
                # 构建文件路径
                if site == 't2':
                    image_file = os.path.join(patient_path, f'{patient_folder}_t2.nii.gz')
                elif site == 'flair':
                    image_file = os.path.join(patient_path, f'{patient_folder}_flair.nii.gz')
                else:
                    continue
                
                seg_file = os.path.join(patient_path, f'{patient_folder}_seg.nii.gz')
                
                # 检查文件是否存在
                if not os.path.exists(image_file) or not os.path.exists(seg_file):
                    continue
                
                # 加载图像和标签数据
                try:
                    image_data = nib.load(image_file).get_fdata().astype(np.float32)
                    seg_data = nib.load(seg_file).get_fdata().astype(np.int32)
                    
                    # 遍历所有切片
                    num_slices = image_data.shape[2]
                    for slice_idx in range(num_slices):
                        seg_slice = seg_data[:, :, slice_idx]
                        
                        # 跳过全0的标签切片
                        if np.sum(seg_slice) == 0:
                            continue
                        
                        # 将标签中的非0值转为1（二值化）
                        seg_slice_binary = (seg_slice > 0).astype(np.int32)
                        
                        # 存储切片信息
                        slice_name = f"{patient_folder}_slice_{slice_idx:03d}"
                        self.name_list.append(slice_name)
                        self.all_data_path.append({
                            'image_file': image_file,
                            'seg_file': seg_file,
                            'slice_idx': slice_idx,
                            'image_slice': image_data[:, :, slice_idx],
                            'seg_slice': seg_slice_binary
                        })
                        self.site_list.append(site)
                        
                except Exception as e:
                    print(f"Error loading data for {patient_folder}: {e}")
                    continue

    def __getitem__(self, index):
        data_info = self.all_data_path[index]
        name = self.name_list[index]
        
        # 直接从存储中获取切片数据
        img = data_info['image_slice'].astype(np.float32)
        seg = data_info['seg_slice']
        
        # 确保图像是2D的，如果不是则取第一个通道
        if len(img.shape) > 2:
            img = img[:, :, 0]
        
        # 数据归一化
        if np.max(img) > 0:
            img = (img - np.min(img)) / (np.max(img) - np.min(img))
        
        # 将单通道图像复制为3通道以适配预训练模型
        img_3ch = np.stack([img, img, img], axis=0)  # 形状: (3, H, W)
        
        if self.weak_strong_aug:
            # 转换为 (H, W, C) 格式用于数据增强
            img_transposed = img_3ch.transpose(1, 2, 0)
            transformed_w = self.augmenter_w(image=img_transposed, mask=seg)
            img_w = transformed_w['image']  # 形状: (C, H, W)
            seg = transformed_w['mask']
            
            # 强增强
            transformed_s = self.augmenter_s(image=img_w.numpy().transpose(1, 2, 0))
            img_s = transformed_s['image']
            return img_w, img_s, seg, name
        else:
            # 转换为 (H, W, C) 格式用于数据增强
            img_transposed = img_3ch.transpose(1, 2, 0)
            transformed = self.augmenter(image=img_transposed, mask=seg)
            img = transformed['image']
            img = img.to(torch.float32)
            seg = transformed['mask']
            seg = seg.to(torch.long)
            return img, seg, name
    
    def __len__(self):
        return len(self.all_data_path)

class Brats_PatientDataset(data.Dataset):
    def __init__(self, rootdir, sites, phase='train', split_train=False, weak_strong_aug=False):

        self.rootdir = rootdir
        self.sites = sites
        self.phase = phase
        self.weak_strong_aug = weak_strong_aug
        
        self.augmenter = get_transform(self.phase, New_size=(256, 256))
        self.patients = []
        self.patients_slices = {}
        self.all_data_path = []  # 存储每个切片的完整信息
        self.name_list = []
        start, end = 0, 0
        
        # 确定数据目录
        for site in sites:
            if split_train:
                data_dir = os.path.join(self.rootdir, 'train')
            else:
                data_dir = os.path.join(self.rootdir, 'test')
            
            # 获取所有患者文件夹并排序
            patient_folders = sorted([f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))])
            patients_to_idxs = {patient: idx + len(self.patients) for idx, patient in enumerate(patient_folders)}
            
            for patient in patient_folders:
                patient_path = os.path.join(data_dir, patient)
                
                # 构建文件路径
                if site == 't2':
                    image_file = os.path.join(patient_path, f'{patient}_t2.nii.gz')
                elif site == 'flair':
                    image_file = os.path.join(patient_path, f'{patient}_flair.nii.gz')
                else:
                    continue
                
                seg_file = os.path.join(patient_path, f'{patient}_seg.nii.gz')
                
                # 检查文件是否存在
                if not os.path.exists(image_file) or not os.path.exists(seg_file):
                    continue
                
                # 加载图像和标签数据
                try:
                    image_data = nib.load(image_file).get_fdata().astype(np.float32)
                    seg_data = nib.load(seg_file).get_fdata().astype(np.int32)
                    
                    patient_slices = []
                    # 遍历所有切片
                    num_slices = image_data.shape[2]
                    for slice_idx in range(num_slices):
                        seg_slice = seg_data[:, :, slice_idx]
                        
                        # 跳过全0的标签切片
                        if np.sum(seg_slice) == 0:
                            continue
                        
                        # 将标签中的非0值转为1（二值化）
                        seg_slice_binary = (seg_slice > 0).astype(np.int32)
                        
                        # 存储切片信息
                        slice_name = f"{patient}_slice_{slice_idx:03d}"
                        self.name_list.append(slice_name)
                        slice_info = {
                            'image_file': image_file,
                            'seg_file': seg_file,
                            'slice_idx': slice_idx,
                            'image_slice': image_data[:, :, slice_idx],
                            'seg_slice': seg_slice_binary
                        }
                        self.all_data_path.append(slice_info)
                        patient_slices.append(len(self.all_data_path) - 1)
                    
                    # 记录该患者的切片范围
                    if patient_slices:
                        start = end
                        end = len(self.all_data_path)
                        self.patients_slices[patient] = [start, end]
                        self.patients.append(patient)
                        
                except Exception as e:
                    print(f"Error loading data for {patient}: {e}")
                    continue

    def __getitem__(self, index):
        data_info = self.all_data_path[index]
        name = self.name_list[index]
        
        # 直接从存储中获取切片数据
        img = data_info['image_slice'].astype(np.float32)
        seg = data_info['seg_slice']
        
        # 确保图像是2D的，如果不是则取第一个通道
        if len(img.shape) > 2:
            img = img[:, :, 0]
        
        # 数据归一化
        if np.max(img) > 0:
            img = (img - np.min(img)) / (np.max(img) - np.min(img))
        
        # 将单通道图像复制为3通道以适配预训练模型
        img_3ch = np.stack([img, img, img], axis=0)  # 形状: (3, H, W)
        
        if self.weak_strong_aug:
            # 转换为 (H, W, C) 格式用于数据增强
            img_transposed = img_3ch.transpose(1, 2, 0)
            transformed_w = self.augmenter_w(image=img_transposed, mask=seg)
            img_w = transformed_w['image']  # 形状: (C, H, W)
            seg = transformed_w['mask']
            
            # 强增强
            transformed_s = self.augmenter_s(image=img_w.numpy().transpose(1, 2, 0))
            img_s = transformed_s['image']
            return img_w, img_s, seg, name
        else:
            # 转换为 (H, W, C) 格式用于数据增强
            img_transposed = img_3ch.transpose(1, 2, 0)
            transformed = self.augmenter(image=img_transposed, mask=seg)
            img = transformed['image']
            img = img.to(torch.float32)
            seg = transformed['mask']
            seg = seg.to(torch.long)
            return img, seg, name

    def __len__(self):
        return len(self.all_data_path)

class Brats_MyBatchSampler(data.Sampler):
    
    def __init__(self, data_source, batch_size, random=True):
        super(Brats_MyBatchSampler, self).__init__(data_source)
        self.data_source = data_source
        self.batch_size = batch_size
        self.random = random
        self.patients = data_source.patients

    def __iter__(self):
        print('======= start __iter__ =======')
        
        if self.random:
            i = 0
            while i < len(self):
                for patient in self.patients:
                    start, end = self.data_source.patients_slices[patient]
                    # 确保有足够的切片进行采样
                    available_slices = end - start
                    if available_slices >= self.batch_size:
                        batch = random.sample(range(start, end), self.batch_size)
                    else:
                        # 如果切片数量不足，重复采样
                        batch = random.choices(range(start, end), k=self.batch_size)
                    
                    assert len(batch) == self.batch_size
                    yield batch
                    i += 1
        else:
            for patient in self.patients:
                start, end = self.data_source.patients_slices[patient]
                k = start
                while k + self.batch_size < end:
                    batch = list(range(k, k + self.batch_size))
                    yield batch
                    k = k + self.batch_size
                if k < end:
                    # 处理剩余切片
                    remaining = end - k
                    if remaining > 0:
                        batch = list(range(k, end))
                        yield batch

    def __len__(self):
        if self.random:
            return len(self.patients)
        else:
            length = 0
            for patient in self.patients:
                start, end = self.data_source.patients_slices[patient]
                length += math.ceil((end - start) / self.batch_size)
            return int(length)


if __name__ == '__main__':
    data_root = '/mnt/sda2/qzx_dataset/dataset/Brats_2018/LGG/'
    sites = ['t2']  # 或 ['flair'] 或 ['t2', 'flair']
    
    # 测试普通数据集
    dataset = Brats_MyDataset(data_root, sites, phase='train', split_train=True, weak_strong_aug=True)
    dataloader = data.DataLoader(dataset, batch_size=8, num_workers=4)
    
    for image_w, image_s, segs, names in dataloader:
        print(image_w.shape, image_s.shape, segs.shape, names)
        break
    
    # 测试病人分组数据集
    # dataset = Brats_PatientDataset(data_root, sites, phase='train', split_train=True)
    # patient_sampler = Brats_MyBatchSampler(dataset, 16, False)
    # dataloader = data.DataLoader(dataset, batch_size=1, batch_sampler=patient_sampler, num_workers=8)