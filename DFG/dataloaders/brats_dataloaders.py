import torch.utils.data as data
import os
import glob
import torch
import numpy as np
import nibabel as nib
import random, math
from .transformations import get_transform, get_transform_strong_Weak

class BratsDataset(data.Dataset):
    def __init__(self, rootdir, sites, phase, split_train=False, weak_strong_aug=False, num_slices=10):
        '''
        sites : t2 / flair
        num_slices: 每个volume取的切片数量
        '''
        self.rootdir = rootdir
        self.sites = sites
        self.phase = phase
        self.weak_strong_aug = weak_strong_aug
        self.num_slices = num_slices
        self.all_data_path = []  # 存储图像路径
        self.all_label_path = []  # 存储标签路径
        self.name_list = []  # 存储样本名称
        self.site_list = []  # 存储模态信息
        self.slice_indices = []  # 存储每个样本的切片索引范围

        # 数据增强设置
        if self.weak_strong_aug:
            self.augmenter_w, self.augmenter_s = get_transform_strong_Weak(self.phase, New_size=(256, 256))
        else:
            self.augmenter = get_transform(self.phase, New_size=(256, 256))
        
        # 构建数据路径
        self._build_dataset_paths(split_train)

    def _build_dataset_paths(self, split_train: bool):
        """构建数据集路径"""
        data_dir = os.path.join(self.rootdir, self.phase)
        
        # 遍历患者文件夹
        for patient_folder in os.listdir(data_dir):
            patient_path = os.path.join(data_dir, patient_folder)
            if not os.path.isdir(patient_path):
                continue
                
            # 查找对应模态的图像文件和标签文件
            image_file, label_file = self._find_patient_files(patient_path)
            
            if image_file and label_file:
                # 加载数据获取切片数量
                img_data = self._load_nifti_file(image_file)
                num_slices_total = img_data.shape[2]  # 假设第三个维度是切片
                
                # 计算中间切片范围
                middle_slice = num_slices_total // 2
                start_slice = max(0, middle_slice - self.num_slices // 2)
                end_slice = min(num_slices_total, middle_slice + self.num_slices // 2)
                
                # 为每个切片创建条目
                for slice_idx in range(start_slice, end_slice):
                    self.all_data_path.append(image_file)
                    self.all_label_path.append(label_file)
                    self.name_list.append(f"{patient_folder}_slice{slice_idx:03d}")
                    self.site_list.append(self.sites[0])
                    self.slice_indices.append(slice_idx)

    def _find_patient_files(self, patient_path: str) -> tuple:
        """在患者文件夹中查找图像文件和标签文件"""
        image_file = None
        label_file = None
        
        # 查找图像文件（支持多种模态）
        for modality in self.sites:
            potential_files = [
                f for f in os.listdir(patient_path) 
                if f.endswith(f'_{modality}.nii.gz') or modality in f
            ]
            if potential_files:
                image_file = os.path.join(patient_path, potential_files[0])
                break
        
        # 查找标签文件
        seg_files = [f for f in os.listdir(patient_path) if f.endswith('_seg.nii.gz') or 'seg' in f]
        if seg_files:
            label_file = os.path.join(patient_path, seg_files[0])
        
        return image_file, label_file

    def _load_nifti_file(self, file_path: str) -> np.ndarray:
        """加载nifti文件并返回numpy数组"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        img = nib.load(file_path)
        data = img.get_fdata()
        data = data.astype(np.float32)
        
        return data

    def _preprocess_slice(self, volume: np.ndarray, slice_idx: int) -> np.ndarray:
        """预处理单个切片"""
        if len(volume.shape) == 3:
            slice_data = volume[:, :, slice_idx]
        elif len(volume.shape) == 4:
            slice_data = volume[:, :, slice_idx, 0]  # 取第一个模态
        else:
            slice_data = volume
        
        # 标准化到0-1范围
        if slice_data.max() > 0:
            slice_data = (slice_data - slice_data.min()) / (slice_data.max() - slice_data.min())
        
        return slice_data

    def _preprocess_segmentation_label(self, seg_slice: np.ndarray) -> np.ndarray:
        """预处理分割标签，将所有非0值设置为1"""
        # 创建二值标签：0=背景，1=肿瘤
        binary_seg = np.zeros_like(seg_slice, dtype=np.uint8)
        
        # 将所有非0值（1, 2, 4）设置为1
        tumor_mask = (seg_slice > 0)
        binary_seg[tumor_mask] = 1
        
        # 可选：打印标签统计信息（用于调试）
        unique_vals, counts = np.unique(seg_slice, return_counts=True)
        binary_unique, binary_counts = np.unique(binary_seg, return_counts=True)
        
        
        return binary_seg

    def _create_three_channel(self, slice_data: np.ndarray) -> np.ndarray:
        """将单通道切片转换为三通道"""
        if len(slice_data.shape) == 2:
            # 单通道 -> 三通道 (H, W) -> (3, H, W)
            three_channel = np.stack([slice_data] * 3, axis=0)
        elif len(slice_data.shape) == 3 and slice_data.shape[0] == 1:
            # (1, H, W) -> (3, H, W)
            three_channel = np.concatenate([slice_data] * 3, axis=0)
        elif len(slice_data.shape) == 3 and slice_data.shape[2] == 1:
            # (H, W, 1) -> (3, H, W)
            slice_data = np.squeeze(slice_data)
            three_channel = np.stack([slice_data] * 3, axis=0)
        else:
            # 已经是多通道，确保是(3, H, W)
            if slice_data.shape[0] != 3:
                three_channel = np.stack([slice_data[0]] * 3, axis=0)
            else:
                three_channel = slice_data
        
        return three_channel

    def __getitem__(self, index: int):
        """获取数据样本"""
        try:
            # 获取切片索引
            slice_idx = self.slice_indices[index]
            
            # 加载图像和标签
            img_data = self._load_nifti_file(self.all_data_path[index])
            seg_data = self._load_nifti_file(self.all_label_path[index])
            
            # 预处理为2D切片
            img_slice = self._preprocess_slice(img_data, slice_idx)
            seg_slice = self._preprocess_slice(seg_data, slice_idx)
            
            # 将多类别标签合并为二分类（所有非0值设置为1）
            seg_binary = self._preprocess_segmentation_label(seg_slice)
            
            # 转换为三通道
            img_three_channel = self._create_three_channel(img_slice)
            
            name = self.name_list[index]
            
            # 确保数据增强的输入格式正确
            if self.weak_strong_aug:
                # 强弱数据增强 - 输入需要是 (H, W, C)
                img_input = img_three_channel.transpose(1, 2, 0)  # (3, H, W) -> (H, W, 3)
                
                transformed_w = self.augmenter_w(image=img_input, mask=seg_binary)  # 使用二值标签
                img_w = transformed_w['image']  # 应该是 (3, H, W)
                seg = transformed_w['mask']
                
                # 强增强输入需要是 (H, W, C)
                img_w_for_s = img_w.numpy().transpose(1, 2, 0) if torch.is_tensor(img_w) else img_w.transpose(1, 2, 0)
                transformed_s = self.augmenter_s(image=img_w_for_s)
                img_s = transformed_s['image']
                
                return img_w, img_s, seg, name
            else:
                # 普通数据增强 - 输入需要是 (H, W, C)
                img_input = img_three_channel.transpose(1, 2, 0)  # (3, H, W) -> (H, W, 3)
                
                transformed = self.augmenter(image=img_input, mask=seg_binary)  # 使用二值标签
                img = transformed['image']
                seg = transformed['mask']
                
                # 确保数据类型正确
                img = img.to(torch.float32)
                seg = seg.to(torch.long)
                
                return img, seg, name
                
        except Exception as e:
            print(f"处理样本 {self.name_list[index]} 时出错: {e}")
            # 返回一个空的样本作为fallback
            empty_img = torch.zeros((3, 256, 256), dtype=torch.float32)
            empty_seg = torch.zeros((256, 256), dtype=torch.long)
            if self.weak_strong_aug:
                return empty_img, empty_img, empty_seg, "error_sample"
            else:
                return empty_img, empty_seg, "error_sample"

    def __len__(self) -> int:
        return len(self.all_data_path)


class BratsDatasetRefine(data.Dataset):
    """Brats数据集的精炼版本,用于伪标签训练"""
    
    def __init__(self, datadir: str, phase: str = 'train', weak_strong_aug: bool = False, num_slices: int = 10):
        self.datadir = datadir
        self.phase = phase
        self.weak_strong_aug = weak_strong_aug
        self.num_slices = num_slices
        self.all_data_path = []
        self.name_list = []
        self.slice_info = []  # 存储切片信息

        if self.weak_strong_aug:
            self.augmenter_w, self.augmenter_s = get_transform_strong_Weak(self.phase, New_size=(256, 256))
        else:
            self.augmenter = get_transform(self.phase, New_size=(256, 256))
        
        self._build_refine_dataset_paths()

    def _build_refine_dataset_paths(self):
        """构建精炼数据集路径"""
        for data_name in os.listdir(self.datadir):
            if data_name.endswith('.npz'):
                # 假设npz文件已经包含了多个切片
                data_path = os.path.join(self.datadir, data_name)
                data_content = np.load(data_path)
                
                # 检查数据形状
                if 'image' in data_content:
                    images = data_content['image']
                    # 如果是3D数据，为每个切片创建条目
                    if len(images.shape) == 4:  # (num_slices, C, H, W) 或 (num_slices, H, W, C)
                        num_slices_in_file = images.shape[0]
                        # 取中间切片
                        middle = num_slices_in_file // 2
                        start = max(0, middle - self.num_slices // 2)
                        end = min(num_slices_in_file, middle + self.num_slices // 2)
                        
                        for slice_idx in range(start, end):
                            self.all_data_path.append(data_path)
                            self.name_list.append(f"{data_name[:-4]}_slice{slice_idx:03d}")
                            self.slice_info.append(slice_idx)
                    else:
                        # 单个切片
                        self.all_data_path.append(data_path)
                        self.name_list.append(data_name[:-4])
                        self.slice_info.append(0)

    def _preprocess_segmentation_label(self, seg_slice: np.ndarray) -> np.ndarray:
        """预处理分割标签，将所有非0值设置为1"""
        # 创建二值标签：0=背景，1=肿瘤
        binary_seg = np.zeros_like(seg_slice, dtype=np.uint8)
        
        # 将所有非0值设置为1
        tumor_mask = (seg_slice > 0)
        binary_seg[tumor_mask] = 1
        
        return binary_seg

    def __getitem__(self, index: int):
        """获取精炼数据样本"""
        try:
            data = np.load(self.all_data_path[index])
            name = self.name_list[index]
            slice_idx = self.slice_info[index]
            
            if 'image' in data:
                images = data['image']
                if len(images.shape) == 4:
                    img = images[slice_idx].astype(np.float32)
                else:
                    img = images.astype(np.float32)
            else:
                raise KeyError("NPZ文件中没有'image'键")
            
            if 'label' in data:
                labels = data['label']
                if len(labels.shape) == 3:
                    seg = labels[slice_idx]
                else:
                    seg = labels
            else:
                seg = np.zeros(img.shape[1:]) if len(img.shape) == 3 else np.zeros(img.shape[:2])
            
            if 'pl' in data:
                pls = data['pl']
                if len(pls.shape) == 3:
                    pl = pls[slice_idx]
                else:
                    pl = pls
            else:
                pl = seg
            
            # 将标签二值化（所有非0值设置为1）
            seg_binary = self._preprocess_segmentation_label(seg)
            pl_binary = self._preprocess_segmentation_label(pl)
            
            # 确保图像有3个通道
            if len(img.shape) == 2:
                img = np.stack([img] * 3, axis=0)  # (3, H, W)
            elif len(img.shape) == 3 and img.shape[0] == 1:
                img = np.concatenate([img] * 3, axis=0)  # (1, H, W) -> (3, H, W)
            elif len(img.shape) == 3 and img.shape[2] == 3:
                img = img.transpose(2, 0, 1)  # (H, W, 3) -> (3, H, W)
            
            if self.weak_strong_aug:
                img_input = img.transpose(1, 2, 0)  # (3, H, W) -> (H, W, 3)
                transformed_w = self.augmenter_w(image=img_input, mask=seg_binary)  # 使用二值标签
                img_w = transformed_w['image']
                seg = transformed_w['mask']
                img_w_for_s = img_w.numpy().transpose(1, 2, 0) if torch.is_tensor(img_w) else img_w.transpose(1, 2, 0)
                transformed_s = self.augmenter_s(image=img_w_for_s)
                img_s = transformed_s['image']
                return img_w, img_s, seg, name
            else:
                img_input = img.transpose(1, 2, 0)  # (3, H, W) -> (H, W, 3)
                transformed = self.augmenter(image=img_input, mask=pl_binary)  # 使用二值伪标签
                img = transformed['image']
                img = img.to(torch.float32)
                seg = transformed['mask']
                seg = seg.to(torch.long)
                return img, seg, name
                
        except Exception as e:
            print(f"处理精炼样本 {self.name_list[index]} 时出错: {e}")
            empty_img = torch.zeros((3, 256, 256), dtype=torch.float32)
            empty_seg = torch.zeros((256, 256), dtype=torch.long)
            if self.weak_strong_aug:
                return empty_img, empty_img, empty_seg, "error_sample"
            else:
                return empty_img, empty_seg, "error_sample"

    def __len__(self) -> int:
        return len(self.all_data_path)


class bratsPatientDataset(data.Dataset):
    """基于患者的BraTS数据集，按患者组织数据"""
    
    def __init__(self, rootdir, sites, phase='train', split_train=False, weak_strong_aug=False, num_slices=10):
        self.rootdir = rootdir
        self.sites = sites
        self.phase = phase
        self.weak_strong_aug = weak_strong_aug
        self.num_slices = num_slices
        
        # 数据增强设置
        if self.weak_strong_aug:
            self.augmenter_w, self.augmenter_s = get_transform_strong_Weak(self.phase, New_size=(256, 256))
        else:
            self.augmenter = get_transform(self.phase, New_size=(256, 256))
        
        self.patients = []
        self.patients_slices = {}  # 存储每个患者的切片范围
        self.all_data_path = []    # 存储所有图像路径
        self.all_label_path = []   # 存储所有标签路径
        self.name_list = []        # 存储样本名称
        self.slice_indices = []    # 存储切片索引
        
        self._build_patient_dataset(split_train)

    def _build_patient_dataset(self, split_train: bool):
        """构建基于患者的数据集"""
        data_dir = os.path.join(self.rootdir, self.phase)
        start_idx = 0
        
        # 获取所有患者文件夹
        patient_folders = sorted([f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))])
        
        for patient_folder in patient_folders:
            patient_path = os.path.join(data_dir, patient_folder)
            
            # 查找图像和标签文件
            image_file, label_file = self._find_patient_files(patient_path)
            
            if image_file and label_file:
                # 加载数据获取切片数量
                img_data = self._load_nifti_file(image_file)
                num_slices_total = img_data.shape[2]
                
                # 计算中间切片范围
                middle_slice = num_slices_total // 2
                start_slice = max(0, middle_slice - self.num_slices // 2)
                end_slice = min(num_slices_total, middle_slice + self.num_slices // 2)
                
                # 为每个切片创建条目
                slice_count = 0
                for slice_idx in range(start_slice, end_slice):
                    self.all_data_path.append(image_file)
                    self.all_label_path.append(label_file)
                    self.name_list.append(f"{patient_folder}_slice{slice_idx:03d}")
                    self.slice_indices.append(slice_idx)
                    slice_count += 1
                
                # 记录患者的切片范围
                end_idx = start_idx + slice_count
                self.patients_slices[patient_folder] = (start_idx, end_idx)
                self.patients.append(patient_folder)
                start_idx = end_idx

    def _find_patient_files(self, patient_path: str) -> tuple:
        """在患者文件夹中查找图像文件和标签文件"""
        image_file = None
        label_file = None
        
        # 查找图像文件（支持多种模态）
        for modality in self.sites:
            potential_files = [
                f for f in os.listdir(patient_path) 
                if f.endswith(f'_{modality}.nii.gz') or modality in f
            ]
            if potential_files:
                image_file = os.path.join(patient_path, potential_files[0])
                break
        
        # 查找标签文件
        seg_files = [f for f in os.listdir(patient_path) if f.endswith('_seg.nii.gz') or 'seg' in f]
        if seg_files:
            label_file = os.path.join(patient_path, seg_files[0])
        
        return image_file, label_file

    def _load_nifti_file(self, file_path: str) -> np.ndarray:
        """加载nifti文件并返回numpy数组"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        img = nib.load(file_path)
        data = img.get_fdata()
        data = data.astype(np.float32)
        
        return data

    def _preprocess_slice(self, volume: np.ndarray, slice_idx: int) -> np.ndarray:
        """预处理单个切片"""
        if len(volume.shape) == 3:
            slice_data = volume[:, :, slice_idx]
        elif len(volume.shape) == 4:
            slice_data = volume[:, :, slice_idx, 0]  # 取第一个模态
        else:
            slice_data = volume
        
        # 标准化到0-1范围
        if slice_data.max() > 0:
            slice_data = (slice_data - slice_data.min()) / (slice_data.max() - slice_data.min())
        
        return slice_data

    def _preprocess_segmentation_label(self, seg_slice: np.ndarray) -> np.ndarray:
        """预处理分割标签，将所有非0值设置为1"""
        binary_seg = np.zeros_like(seg_slice, dtype=np.uint8)
        tumor_mask = (seg_slice > 0)
        binary_seg[tumor_mask] = 1
        return binary_seg

    def _create_three_channel(self, slice_data: np.ndarray) -> np.ndarray:
        """将单通道切片转换为三通道"""
        if len(slice_data.shape) == 2:
            three_channel = np.stack([slice_data] * 3, axis=0)
        elif len(slice_data.shape) == 3 and slice_data.shape[0] == 1:
            three_channel = np.concatenate([slice_data] * 3, axis=0)
        elif len(slice_data.shape) == 3 and slice_data.shape[2] == 1:
            slice_data = np.squeeze(slice_data)
            three_channel = np.stack([slice_data] * 3, axis=0)
        else:
            if slice_data.shape[0] != 3:
                three_channel = np.stack([slice_data[0]] * 3, axis=0)
            else:
                three_channel = slice_data
        return three_channel

    def __getitem__(self, index: int):
        """获取数据样本"""
        try:
            # 获取切片索引
            slice_idx = self.slice_indices[index]
            
            # 加载图像和标签
            img_data = self._load_nifti_file(self.all_data_path[index])
            seg_data = self._load_nifti_file(self.all_label_path[index])
            
            # 预处理为2D切片
            img_slice = self._preprocess_slice(img_data, slice_idx)
            seg_slice = self._preprocess_slice(seg_data, slice_idx)
            
            # 将多类别标签合并为二分类
            seg_binary = self._preprocess_segmentation_label(seg_slice)
            
            # 转换为三通道
            img_three_channel = self._create_three_channel(img_slice)
            
            name = self.name_list[index]
            
            # 数据增强
            if self.weak_strong_aug:
                img_input = img_three_channel.transpose(1, 2, 0)
                transformed_w = self.augmenter_w(image=img_input, mask=seg_binary)
                img_w = transformed_w['image']
                seg = transformed_w['mask']
                img_w_for_s = img_w.numpy().transpose(1, 2, 0) if torch.is_tensor(img_w) else img_w.transpose(1, 2, 0)
                transformed_s = self.augmenter_s(image=img_w_for_s)
                img_s = transformed_s['image']
                return img_w, img_s, seg, name
            else:
                img_input = img_three_channel.transpose(1, 2, 0)
                transformed = self.augmenter(image=img_input, mask=seg_binary)
                img = transformed['image']
                seg = transformed['mask']
                img = img.to(torch.float32)
                seg = seg.to(torch.long)
                return img, seg, name
                
        except Exception as e:
            print(f"处理样本 {self.name_list[index]} 时出错: {e}")
            empty_img = torch.zeros((3, 256, 256), dtype=torch.float32)
            empty_seg = torch.zeros((256, 256), dtype=torch.long)
            if self.weak_strong_aug:
                return empty_img, empty_img, empty_seg, "error_sample"
            else:
                return empty_img, empty_seg, "error_sample"

    def __len__(self) -> int:
        return len(self.all_data_path)


class bratsMyBatchSampler(data.Sampler):
    """自定义批次采样器，按患者组织批次"""
    
    def __init__(self, data_source, batch_size, random=True):
        super(bratsMyBatchSampler, self).__init__(data_source)
        self.data_source = data_source
        self.batch_size = batch_size
        self.random = random
        self.patients = data_source.patients

    def __iter__(self):
        """迭代器实现"""
        if self.random:
            # 随机模式：每个患者随机采样batch_size个切片
            random.shuffle(self.patients)
            for patient in self.patients:
                start, end = self.data_source.patients_slices[patient]
                num_slices = end - start
                
                if num_slices >= self.batch_size:
                    # 如果患者切片数足够，随机采样
                    batch = random.sample(range(start, end), self.batch_size)
                else:
                    # 如果切片数不足，重复采样
                    batch = list(range(start, end))
                    while len(batch) < self.batch_size:
                        batch.extend(random.sample(range(start, end), min(self.batch_size - len(batch), num_slices)))
                
                yield batch
        else:
            # 顺序模式：按顺序为每个患者生成批次
            for patient in self.patients:
                start, end = self.data_source.patients_slices[patient]
                num_slices = end - start
                
                # 生成完整批次
                for i in range(0, num_slices - self.batch_size + 1, self.batch_size):
                    batch = list(range(start + i, start + i + self.batch_size))
                    yield batch
                
                # 处理剩余切片
                remainder = num_slices % self.batch_size
                if remainder > 0:
                    batch = list(range(end - remainder, end))
                    yield batch

    def __len__(self):
        """返回批次数量"""
        if self.random:
            return len(self.patients)
        else:
            total_batches = 0
            for patient in self.patients:
                start, end = self.data_source.patients_slices[patient]
                num_slices = end - start
                total_batches += math.ceil(num_slices / self.batch_size)
            return total_batches


# 使用示例
if __name__ == "__main__":
    # 示例用法
    dataset = BratsDataset(
        rootdir='/home/slam/qzx/dataset/Brats_2018',
        sites=['t2'],  # 使用t2模态
        phase='train',
        split_train=False,
        weak_strong_aug=False,
        num_slices=10  # 每个volume取10个切片
    )
    
    # 测试bratsPatientDataset
    patient_dataset = bratsPatientDataset(
        rootdir='/home/slam/qzx/dataset/Brats_2018',
        sites=['t2'],
        phase='train',
        split_train=False,
        weak_strong_aug=False,
        num_slices=10
    )
    
    # 测试批次采样器
    batch_sampler = bratsMyBatchSampler(patient_dataset, batch_size=8, random=True)
    dataloader = data.DataLoader(patient_dataset, batch_sampler=batch_sampler, num_workers=4)
    
    # 测试第一个批次
    for batch in dataloader:
        if len(batch) == 4:  # 强弱增强
            img_w, img_s, seg, name = batch
            print(f"弱增强图像形状: {img_w.shape}")
            print(f"强增强图像形状: {img_s.shape}")
            print(f"标签形状: {seg.shape}")
            print(f"批次大小: {len(name)}")
        else:  # 普通增强
            img, seg, name = batch
            print(f"图像形状: {img.shape}")
            print(f"标签形状: {seg.shape}")
            print(f"批次大小: {len(name)}")
        break