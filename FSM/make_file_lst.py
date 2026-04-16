import os
import random
from pathlib import Path

def generate_train_test_lists(image_dir, label_dir, output_dir, train_ratio=0.7, seed=42):
    """
    随机分割图像和标签数据集为训练集和测试集
    
    参数:
        image_dir: 图像文件目录
        label_dir: 标签文件目录
        output_dir: 输出目录
        train_ratio: 训练集比例(默认0.7)
        seed: 随机种子(默认42)
    """
    # 设置随机种子保证可重复性
    random.seed(seed)
    
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 将输入路径转换为Path对象
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    
    # 获取所有匹配的图像-标签对
    image_files = sorted(image_dir.glob('*.png'))
    pairs = []
    
    for img_path in image_files:
        label_path = label_dir / img_path.name
        if label_path.exists():
            pairs.append((img_path, label_path))
    
    # 随机打乱顺序
    random.shuffle(pairs)
    
    # 计算分割点
    split_idx = int(len(pairs) * train_ratio)
    train_pairs = pairs[:split_idx]
    test_pairs = pairs[split_idx:]
    
    # 写入训练集列表
    with open(output_dir/'train.lst', 'w') as f:
        for img_path, label_path in train_pairs:
            f.write(f"{img_path.relative_to(image_dir.parent)} {label_path.relative_to(label_dir.parent)}\n")
    
    # 写入测试集列表
    with open(output_dir/'test.lst', 'w') as f:
        for img_path, label_path in test_pairs:
            f.write(f"{img_path.relative_to(image_dir.parent)} {label_path.relative_to(label_dir.parent)}\n")
    
    print(f"数据集分割完成: 训练集 {len(train_pairs)} 对, 测试集 {len(test_pairs)} 对")
    print(f"列表文件已保存至: {output_dir}")

if __name__ == "__main__":
    # 配置路径
    base_dir = "/home/slam/qzx/dataset/CHAOS&BTCV/MRI"
    image_dir = f"{base_dir}/images"
    label_dir = f"{base_dir}/labels"
    output_dir = f"{base_dir}/splits"
    
    # 执行分割
    generate_train_test_lists(image_dir, label_dir, output_dir)