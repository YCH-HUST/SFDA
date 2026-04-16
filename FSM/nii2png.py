import os
import numpy as np
from pathlib import Path
from PIL import Image

def convert_npz_to_png(input_dir, output_base_dir):
    """
    将NPZ格式的医学图像数据转换为PNG格式
    
    参数:
        input_dir: 包含NPZ文件的输入目录
        output_base_dir: 输出目录的基础路径
    """
    # 创建images和labels子目录
    images_dir = Path(output_base_dir) / "images"
    labels_dir = Path(output_base_dir) / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # 遍历输入目录中的所有NPZ文件
    for npz_file in Path(input_dir).glob('*.npz'):
        try:
            # 加载NPZ文件
            data = np.load(npz_file)
            image_data = data['image']  # RGB图像 (256,256,3)
            label_data = data['label']  # 灰度图像 (256,256)
            
            # 确保图像数据在0-255范围内
            image_data = (image_data * 255).astype(np.uint8)
            label_data = (label_data * 255).astype(np.uint8)
            
            # 获取原始文件名(不带扩展名)
            base_name = npz_file.stem
            
            # 创建并保存RGB图像到images目录
            image_pil = Image.fromarray(image_data)
            image_out = images_dir / f"{base_name}.png"
            image_pil.save(image_out)
            
            # 创建并保存灰度图像到labels目录
            label_pil = Image.fromarray(label_data)
            label_out = labels_dir / f"{base_name}.png"
            label_pil.save(label_out)
            
            print(f"成功转换: {npz_file} -> {image_out} 和 {label_out}")
        except Exception as e:
            print(f"处理文件 {npz_file} 时出错: {str(e)}")

if __name__ == "__main__":
    # 基础路径
    base_path = "/home/slam/qzx/dataset/CHAOS&BTCV"
    
    # 处理CT数据
    ct_all_in = f"{base_path}/CT/all"
    ct_out = f"{base_path}/CT"
    
    print("开始处理CT数据...")
    convert_npz_to_png(ct_all_in, ct_out)
    
    # 处理MRI数据
    mri_all_in = f"{base_path}/MRI/all"
    mri_out = f"{base_path}/MRI"
    
    print("开始处理MRI数据...")
    convert_npz_to_png(mri_all_in, mri_out)
    
    print("所有数据转换完成!")