import os
import numpy as np
import nibabel as nib
from pathlib import Path

def convert_npz_to_nii(input_dir, output_dir):
    """
    将NPZ格式的医学图像数据转换为NIfTI格式
    
    参数:
        input_dir: 包含NPZ文件的输入目录
        output_dir: 输出NIfTI文件的目录
    """
    # 确保输出目录存在
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    current_id = 0 
    # 遍历输入目录中的所有NPZ文件
    for npz_file in Path(input_dir).glob('*.npz'):
        
        try:
            # 加载NPZ文件
            data = np.load(npz_file)
            image_data = data['image']  # 原始256×256×3格式
            label_data = data['label']  # 原始256*256格式
            print(f'原始数据形状: image: {image_data.shape} label: {label_data.shape}')
            
            # 图像数据不做处理 保持256*256*3
            # 处理标签数据：复制单通道为三通道
            if label_data.ndim == 2:
                label_data = np.stack([label_data]*3, axis=-1)  # (256,256) -> (256,256,3)
            
            # 将RGB图像转换为灰度图像(单通道)
            #if image_data.ndim == 3 and image_data.shape[2] == 3:
            #    image_data = np.mean(image_data, axis=2, keepdims=True)  # (256,256,3) -> (256,256,1)

            # 确保标签数据为单通道
            #if label_data.ndim == 2:
            #    label_data = np.expand_dims(label_data, axis=-1)  # (256,256) -> (256,256,1)
            
            print(f'处理后数据形状: image: {image_data.shape} label: {label_data.shape}')

            # 创建NIfTI图像对象
            image_nii = nib.Nifti1Image(image_data, affine=np.eye(4))
            label_nii = nib.Nifti1Image(label_data, affine=np.eye(4))
            
            print(f'nii数据形状: image: {image_nii.shape} label: {label_nii.shape}')
            
            # 生成输出文件名
            base_name = npz_file.stem

            image_out = Path(output_dir) / f"image_{current_id}.nii.gz"
            label_out = Path(output_dir) / f"label_{current_id}.nii.gz"
            
            # 保存NIfTI文件
            nib.save(image_nii, image_out)
            nib.save(label_nii, label_out)
            print(f'保存后的nii数据形状: image: {nib.load(image_out).get_fdata().shape} label: {nib.load(label_out).get_fdata().shape}')
            print(f"成功转换: {npz_file} -> {image_out} 和 {label_out}")
            current_id += 1
        except Exception as e:
            print(f"处理文件 {npz_file} 时出错: {str(e)}")

if __name__ == "__main__":
    # 基础路径
    base_path = "/home/slam/qzx/dataset/CHAOS&BTCV"
    
    # 处理CT数据
    ct_train_in = f"{base_path}/CT/train"
    ct_test_in = f"{base_path}/CT/test"
    ct_all_in = f"{base_path}/CT/all_npz"
    ct_out = f"{base_path}/CT/processed"
    
    print("开始处理CT数据...")
    convert_npz_to_nii(ct_all_in, ct_out)
    
    # 处理MRI数据
    mri_train_in = f"{base_path}/MRI/train"
    mri_test_in = f"{base_path}/MRI/test"
    mri_all_in = f"{base_path}/MRI/all_npz"
    mri_out = f"{base_path}/MRI/processed"
    
    print("开始处理MRI数据...")
    convert_npz_to_nii(mri_all_in, mri_out)
    
    print("所有数据转换完成!")
