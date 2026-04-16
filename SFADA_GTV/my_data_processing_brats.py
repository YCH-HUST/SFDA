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

def organize_brats_dataset(source_dirs, target_dir, hospital_name, modality='t2'):
    """整理BraTS数据集到标准结构"""
    # 1. 创建目录结构
    main_dir = create_directory_structure(target_dir, hospital_name)
    
    # 2. 获取所有图像文件并配对
    paired_files = []
    
    for source_dir in source_dirs:
        # 查找所有包含患者数据的文件夹
        patient_dirs = glob.glob(os.path.join(source_dir, '*'))
        
        for patient_dir in patient_dirs:
            if os.path.isdir(patient_dir):
                # 查找该患者文件夹中的t2图像和分割标签
                t2_file = glob.glob(os.path.join(patient_dir, f'*{modality}.nii.gz'))
                seg_file = glob.glob(os.path.join(patient_dir, f'*seg.nii.gz'))
                
                if t2_file and seg_file:
                    # 取第一个匹配的文件（通常每个患者只有一个t2和seg文件）
                    t2_path = t2_file[0]
                    seg_path = seg_file[0]
                    
                    # 生成新的文件名（使用患者ID作为基础）
                    patient_id = os.path.basename(patient_dir)
                    new_filename = f"{patient_id}_{modality}.nii.gz"
                    
                    paired_files.append((t2_path, seg_path, new_filename))
    
    print(f"找到 {len(paired_files)} 个配对的文件")
    
    # 3. 划分数据集
    split = split_dataset(paired_files)
    
    # 4. 复制文件到对应目录并生成列表文件
    for dataset_type in ['train', 'val', 'test']:
        file_list = []
        
        for img_src, label_src, base_name in split[dataset_type]:
            # 复制图像文件到imagesTr
            img_dst = os.path.join(main_dir, 'imagesTr', base_name)
            shutil.copy2(img_src, img_dst)
            
            # 复制标签文件到labelsTr（添加_segmentation后缀）
            label_base_name = base_name.replace(f'_{modality}.nii.gz', f'_{modality}_segmentation.nii.gz')
            label_dst = os.path.join(main_dir, 'labelsTr', label_base_name)
            shutil.copy2(label_src, label_dst)
            
            file_list.append(base_name.replace('.nii.gz', ''))
        
        # 写入列表文件
        list_file = os.path.join(main_dir, f'{dataset_type}.txt')
        write_list_to_file(file_list, list_file)
        
        print(f"{dataset_type}集: {len(split[dataset_type])} 个样本")
    
    print(f"数据集整理完成，保存在: {main_dir}")

def organize_brats_by_existing_split(source_base_dir, target_dir, hospital_name, modality='t2'):
    """根据BraTS已有的train/val/test划分来整理数据集"""
    # 1. 创建目录结构
    main_dir = create_directory_structure(target_dir, hospital_name)
    
    # 定义源数据子目录
    split_dirs = {
        'train': os.path.join(source_base_dir, 'train'),
        'val': os.path.join(source_base_dir, 'val'), 
        'test': os.path.join(source_base_dir, 'test')
    }
    
    # 2. 为每个划分处理数据
    for dataset_type, source_dir in split_dirs.items():
        if not os.path.exists(source_dir):
            print(f"警告: 目录 {source_dir} 不存在，跳过")
            continue
            
        file_list = []
        paired_files = []
        
        # 查找所有包含患者数据的文件夹
        patient_dirs = glob.glob(os.path.join(source_dir, '*'))
        
        for patient_dir in patient_dirs:
            if os.path.isdir(patient_dir):
                # 查找该患者文件夹中的t2图像和分割标签
                t2_file = glob.glob(os.path.join(patient_dir, f'*{modality}.nii.gz'))
                seg_file = glob.glob(os.path.join(patient_dir, f'*seg.nii.gz'))
                
                if t2_file and seg_file:
                    # 取第一个匹配的文件
                    t2_path = t2_file[0]
                    seg_path = seg_file[0]
                    
                    # 生成新的文件名
                    patient_id = os.path.basename(patient_dir)
                    new_filename = f"{patient_id}_{modality}.nii.gz"
                    
                    paired_files.append((t2_path, seg_path, new_filename))
        
        print(f"{dataset_type}集: 找到 {len(paired_files)} 个配对的文件")
        
        # 复制文件
        for img_src, label_src, base_name in paired_files:
            # 复制图像文件到imagesTr
            img_dst = os.path.join(main_dir, 'imagesTr', base_name)
            shutil.copy2(img_src, img_dst)
            
            # 复制标签文件到labelsTr
            label_base_name = base_name.replace(f'_{modality}.nii.gz', f'_{modality}_segmentation.nii.gz')
            label_dst = os.path.join(main_dir, 'labelsTr', label_base_name)
            shutil.copy2(label_src, label_dst)
            
            file_list.append(base_name.replace('.nii.gz', ''))
        
        # 写入列表文件
        list_file = os.path.join(main_dir, f'{dataset_type}.txt')
        write_list_to_file(file_list, list_file)

if __name__ == '__main__':
    # 配置参数
    source_base_directory = '/mnt/sda2/qzx_dataset/dataset/Brats_2018/LGG'
    target_directory = '/mnt/sda2/qzx_dataset/dataset/Brats_2018/organized_GTV'
    hospital_name = 'flair'
    modality = 'flair'  # 可以改为其他模态如 't1', 't1ce', 'flair'
    
    # 方法1: 如果您的数据已经按照train/val/test划分好了
    print("方法1: 按已有划分整理数据...")
    organize_brats_by_existing_split(source_base_directory, target_directory, hospital_name, modality)
    
    # 方法2: 如果需要重新划分数据集，取消下面的注释
    # print("方法2: 重新划分数据集...")
    # source_directories = [
    #     os.path.join(source_base_directory, 'train'),
    #     os.path.join(source_base_directory, 'val'), 
    #     os.path.join(source_base_directory, 'test')
    # ]
    # organize_brats_dataset(source_directories, target_directory, hospital_name, modality)