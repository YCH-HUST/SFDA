# ProtoContra_SFDA 运行指南 —— CHAOS_BTCV 数据集

本指南旨在指导如何使用 CHAOS_BTCV 腹部数据集（MRI -> CT）在 Apple Silicon (MPS) 环境下运行 **ProtoContra_SFDA** 项目。

## 0. 准备工作

在开始前，请务必激活虚拟环境，并设置 MPS 的 fallback 变量以防止 Metal 不支持某些算子导致报错：

```bash
cd /Users/yangchenghao/PycharmProjects/SFDA/ProtoContra_SFDA
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

---

## 阶段一：训练源域模型 (Source Domain Training)

首先在有标签的源域数据（MRI）上训练一个基础的分割模型。

### 1. 修改配置文件 `configs/train_source_seg.yaml`

使用文本编辑器打开该文件，根据 CHAOS_BTCV 腹部数据集的特征修改以下字段：

```yaml
# 1. 设置实验名称和保存路径
experiment_name: 'UNet_CHAOS_MRI_to_CT_Source'  
data_root: '/Users/yangchenghao/PycharmProjects/SFDA/dataset/CHAOS_BTCV'  # 指向数据集根目录
save_root: '/Users/yangchenghao/PycharmProjects/SFDA/ProtoContra_SFDA/result/source_seg_chaos'  # 模型输出目录

# 2. 设置域和类别列表
source_sites:
- 'MRI'          # 源域改为 MRI

organ_list:      # 注释掉脑瘤('LGG')，打开腹部器官
#- 'LGG'
- 'Spleen'
- 'R.Kidney'
- 'L.Kidney'
- 'Liver'

# 3. 设置模型结构参数
input_dim: 1     # 腹部 npz 切片通常是单通道。如果报错张量维度不匹配，则改回3
num_classes: 5   # 分类数：背景(1) + 脾脏(1) + 左右肾(2) + 肝脏(1) = 5
```

### 2. 检查 Trainer 中的 Dataloader 调用

由于项目内可能混用了脑部(BraTS)和腹部的数据集加载类，检查 `trainers/source_seg_trainer.py`：
- 搜索词：`Brats_MyDataset` 或 `Brats_PatientDataset`。
- 如果代码中存在 `Brats_` 前缀，**请将其删除**，直接使用 `MyDataset` 或 `PatientDataset`（这些类定义在 `dataloaders.py` 中，专用于腹部数据）。

### 3. 开始训练

确认无误后，在终端执行以下命令开始源域训练：

```bash
python main_trainer_source.py --config configs/train_source_seg.yaml
```
> [!NOTE]
> 观察 Activity Monitor 中的 GPU (Metal) 面板，确认显卡正在被调用。训练完成后，你会在 `save_root` 目录下得到 `best_model_epoch_xxx_dice_xxx.pth` 的权重文件。

---

## 阶段二：领域适配 (Target Domain Adaptation)

拿到了在 MRI 上训练好的源域模型后，我们在无标签的目标域数据（CT）上进行自适应训练（以 PFA 策略为例）。

### 1. 修改配置文件 `configs/train_target_adapt_PFA.yaml`

做与阶段一相对应的修改，并指定模型权重的加载路径：

```yaml
# 1. 实验名称和路径
experiment_name: 'UNet_CHAOS_MRI_to_CT_Adapt_PFA'
data_root: '/Users/yangchenghao/PycharmProjects/SFDA/dataset/CHAOS_BTCV'
save_root: '/Users/yangchenghao/PycharmProjects/SFDA/ProtoContra_SFDA/result/target_adapt_PFA_chaos'

# 2. 指定源域模型权重 (非常关键)
# 务必修改为你实际在阶段一生成的那个 .pth 文件路径
source_model_path: '/Users/yangchenghao/PycharmProjects/SFDA/ProtoContra_SFDA/result/source_seg_chaos/UNet_CHAOS_MRI_to_CT_Source/exp_.../saved_models/best_model_epoch_xx_dice_xx.pth'

# 3. 设置目标域
target_sites:
- 'CT'           # 目标域改为 CT

# 4. 设置类别列表
organ_list:
#- 'LGG'
- 'Spleen'
- 'R.Kidney'
- 'L.Kidney'
- 'Liver'

# 5. 模型参数（必须与阶段一保持完全一致）
input_dim: 1
num_classes: 5
```

### 2. 检查适配 Trainer 中的 Dataloader

同样地，打开 `trainers/target_adapt_PFA_trainer.py`，搜索 `Brats_`：
- 把 `Brats_PatientDataset`, `Brats_MyBatchSampler`, `Brats_MyDataset` 前面的 `Brats_` 去掉。
- 确保文件顶部的 `from dataloaders import ...` 包含了对应的去掉 `Brats_` 的类库。

### 3. 开始适配

在终端中执行以下命令，启动领域适配：

```bash
python main_trainer_sfda.py --config configs/train_target_adapt_PFA.yaml
```

> [!TIP]
> 如果在配置过程中遇到了输入通道报错（如 `RuntimeError: Given groups=1, weight of size [32, 1, 3, 3], expected input[16, 3, 256, 256]`），请将配置中的 `input_dim: 1` 改为 `input_dim: 3`，反之亦然。这取决于所使用数据的预处理形状。
