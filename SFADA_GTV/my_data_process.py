import os
import shutil
import glob
import random

def create_directory_structure(base_dir, hospital_name):
    """创建标准目录结构"""
    dirs = [
        os.path.join(base_dir, hospital_name),
        os.path.join(base_dir, hospital_name, 'imagesTr'),
        os.path.join(base_dir, hospital_name, 'labelsTr'),
        os.path.join(base_dir, hospital_name, 'training_set'),
        os.path.join(base_dir, hospital_name, 'val_set'),
        os.path.join(base_dir, hospital_name, 'test_set')
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return dirs[0]  # 返回主目录路径

def split_dataset(files, train_ratio=0.7, val_ratio=0.2):
    """划分训练集、验证集和测试集"""
    random.shuffle(files)
    total = len(files)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    return {
        'train': files[:train_end],
        'val': files[train_end:val_end],
        'test': files[val_end:]
    }

def write_list_to_file(file_list, output_file):
    """将文件列表写入文本文件"""
    with open(output_file, 'w') as f:
        for item in file_list:
            f.write(f"{item}\n")

def organize_dataset(source_dir, target_dir, hospital_name):
    """整理数据集到标准结构"""
    # 1. 创建目录结构
    main_dir = create_directory_structure(target_dir, hospital_name)
    
    # 2. 获取所有图像文件并配对
    image_files = sorted(glob.glob(os.path.join(source_dir, 'image_*.nii.gz')))
    paired_files = []
    
    for img_file in image_files:
        base_name = os.path.basename(img_file)
        label_name = base_name.replace('image_', 'label_')
        label_file = os.path.join(source_dir, label_name)
        
        if os.path.exists(label_file):
            paired_files.append((img_file, label_file, base_name))
    
    # 3. 划分数据集
    split = split_dataset(paired_files)
    
    # 4. 复制文件到对应目录并生成列表文件
    for dataset_type in ['train', 'val', 'test']:
        file_list = []
        
        for img_src, label_src, base_name in split[dataset_type]:
            # 复制图像文件
            img_dst = os.path.join(main_dir, 'imagesTr', base_name)
            shutil.copy2(img_src, img_dst)
            
            # 复制标签文件（添加_segmentation后缀）
            label_dst = os.path.join(main_dir, 'labelsTr', 
                                   base_name.replace('.nii.gz', '_segmentation.nii.gz'))
            shutil.copy2(label_src, label_dst)
            
            file_list.append(base_name)
        
        # 写入列表文件
        list_file = os.path.join(main_dir, f'{dataset_type}.txt')
        write_list_to_file(file_list, list_file)
    
    print(f"数据集整理完成，保存在: {main_dir}")

if __name__ == '__main__':
    # 配置参数
    source_directory = '/home/slam/qzx/dataset/CHAOS&BTCV/MRI/processed'
    target_directory = '/home/slam/qzx/dataset/CHAOS&BTCV/MRI/organized'
    hospital_name = 'MRI'  # 可根据需要修改
    
    # 执行整理
    organize_dataset(source_directory, target_directory, hospital_name)