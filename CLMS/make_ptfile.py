import os
import torch
from pathlib import Path

def generate_pt_file(input_dir, output_path):
    """
    将目录下的npz文件路径保存为PyTorch .pt格式
    
    参数:
        input_dir: 包含npz文件的目录路径
        output_path: 输出的.pt文件路径
    """
    # 获取目录下所有npz文件
    npz_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith('.npz'):
                full_path = os.path.join(root, file)
                npz_files.append(full_path)
    
    # 创建字典结构并保存
    data_dict = {'slide': npz_files}
    torch.save(data_dict, output_path)
    print(f"成功生成.pt文件: {output_path}")
    print(f"包含 {len(npz_files)} 个npz文件路径")

if __name__ == "__main__":
    # 配置路径
    input_directory = "/home/slam/qzx/dataset/CHAOS&BTCV/CT/train"
    output_file = "/home/slam/qzx/dataset/CHAOS&BTCV/targetDomain_CT_train.pt"
    
    # 执行转换
    generate_pt_file(input_directory, output_file)