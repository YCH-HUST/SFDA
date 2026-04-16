import torch
import os, random
from models import get_model
from dataloaders import BratsDataset 
from torch.utils.data import DataLoader
from losses import MultiClassDiceLoss, PixelPrototypeCELoss
import numpy as np
from utils import IterationCounter, Visualizer, mean_dice, mean_dice_new, mean_asd, get_device
from tqdm import tqdm
import pdb


class Brats_SourceDomainTrainer():
    def __init__(self, opt):
        self.opt = opt
    
    def initialize(self):
        ### initialize dataloaders
        self.train_dataloader = DataLoader(
            BratsDataset(self.opt['data_root'], self.opt['source_sites'], phase='train', split_train=True),
            batch_size=self.opt['batch_size'],
            shuffle=True,
            drop_last=True,
            num_workers=self.opt['num_workers']
        )

        print('Length of training dataset: ', len(self.train_dataloader))

        self.val_dataloader = DataLoader(
            BratsDataset(self.opt['data_root'], self.opt['source_sites'], phase='val', split_train=False),
            batch_size=self.opt['batch_size'],
            shuffle=False,
            drop_last=False,
            num_workers=4
        )

        print('Length of validation dataset: ', len(self.val_dataloader))

        ## initialize the models
        self.model = get_model(self.opt)
        self.device = get_device(self.opt['gpu_id'])
        self.model = self.model.to(self.device)
        self.total_epochs = self.opt['total_epochs']

        ## optimizers, schedulars
        self.optimizer, self.schedular = self.get_optimizers()
        self.grad_scaler = torch.amp.GradScaler(device=self.device.type, enabled=True)

        ## losses
        self.criterian_pce = PixelPrototypeCELoss(self.opt)
        self.criterian_dc  = MultiClassDiceLoss(self.opt)

        ## metrics
        self.best_avg_dice = 0

        # visualizations
        self.iter_counter = IterationCounter(self.opt)
        self.visualizer = Visualizer(self.opt)
        self.set_seed(self.opt['random_seed'])
        self.model_resume()
    
    def set_seed(self, seed):
        torch.manual_seed(seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        print('Random seed for this experiment is {} !'.format(seed))

    def save_models(self, epoch, dice):
        if epoch != 0:
            checkpoint_dir = self.opt['checkpoint_dir']
            state = {
                'model': self.model.state_dict(), 
                'optimizer': self.optimizer.state_dict(), 
                'epoch': epoch
            }
            torch.save(state, os.path.join(
                checkpoint_dir, 'saved_models', 
                'model_epoch_{}_dice_{:.4f}.pth'.format(epoch, dice)
            ))
    
    def save_best_models(self, epoch, dice):
        checkpoint_dir = self.opt['checkpoint_dir']
        saved_models_dir = os.path.join(checkpoint_dir, 'saved_models')
        
        # 删除旧的最佳模型
        if os.path.exists(saved_models_dir):
            for file in os.listdir(saved_models_dir):
                if 'best_model' in file:
                    os.remove(os.path.join(saved_models_dir, file))
        
        state = {
            'model': self.model.state_dict(), 
            'optimizer': self.optimizer.state_dict(), 
            'epoch': epoch
        }
        torch.save(state, os.path.join(
            saved_models_dir, 
            'best_model_epoch_{}_dice_{:.4f}.pth'.format(epoch, dice)
        ))

    def get_optimizers(self):
        params = list(self.model.parameters())
        optimizer = torch.optim.Adam(
            params, lr=self.opt['lr'], 
            betas=(0.9, 0.999), 
            weight_decay=0.0005
        )

        # 根据Brats数据集特点调整学习率调度器
        if 'lr_scheduler' in self.opt and self.opt['lr_scheduler'] == 'plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, 'max', patience=10, factor=0.1, min_lr=1e-7
            )
        elif 'lr_scheduler' in self.opt and self.opt['lr_scheduler'] == 'step':
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=self.opt.get('step_size', 2), 
                gamma=self.opt.get('gamma', 0.95)
            )
        else:
            # 默认使用StepLR，适合医学图像训练
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.95)
        
        return optimizer, scheduler
    
    def model_resume(self):
        if self.opt.get('continue_train', False):
            resume_path = self.opt.get('resume', '')
            if resume_path and os.path.isfile(resume_path):
                print("=> Loading checkpoint '{}'".format(resume_path))
                state = torch.load(resume_path, map_location=self.device)
                self.model.load_state_dict(state['model'])
                self.optimizer.load_state_dict(state['optimizer'])
                self.start_epoch = state['epoch']
                print("=> Loaded checkpoint '{}' (epoch {})".format(resume_path, self.start_epoch))
            else:
                self.start_epoch = 0
                print("=> No checkpoint found at '{}', train from scratch!".format(resume_path))
        else:
            self.start_epoch = 0
            print("=> Train from scratch!")

    ###################### training logic ################################
    def train_one_step(self, data):
        """训练一个batch"""
        # zero out previous grads
        self.optimizer.zero_grad()
        
        # get data
        imgs = data[0]
        segs = data[1]

        # backward pass with gradient scaling
        with torch.amp.autocast(device_type=self.device.type, enabled=True):
            _, predict = self.model(imgs)
            loss_pce = self.criterian_pce(predict, segs)
            loss_dc  = self.criterian_dc(predict, segs)
            loss = loss_pce + loss_dc

        self.grad_scaler.scale(loss).backward()
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()

        # record losses
        seg_losses = {
            'train_dc': loss_dc.detach(),
            'train_ce': loss_pce.detach(),
            'train_total': loss.detach()
        }

        return predict, seg_losses
    
    @torch.no_grad()
    def validate_one_step(self, data):
        """验证一个batch"""
        self.model.eval()

        imgs = data[0]
        segs = data[1]

        # forward pass
        _, predict = self.model(imgs)
        
        # calculate validation losses
        losses = {
            'val_ce': self.criterian_pce(predict, segs).detach(),
            'val_dc': self.criterian_dc(predict, segs).detach()
        }

        self.model.train()
        return predict, losses

    def launch(self):
        """启动训练"""
        self.initialize()
        self.train()
        
    def train(self):
        """主训练循环"""
        for epoch in range(self.start_epoch, self.total_epochs):
            # 训练阶段
            self.model.train()
            train_iterator = tqdm(self.train_dataloader, total=len(self.train_dataloader))
            train_losses = {}
            
            for it, (images, segs, names) in enumerate(train_iterator):
                images = images.to(self.device)
                segs = segs.to(self.device)
                
                with self.iter_counter.time_measurement("train"):
                    print(f'images.shape : {images.shape}')
                    predicts, losses = self.train_one_step([images, segs])
                    
                    # 累积损失
                    for k, v in losses.items():
                        train_losses[k] = v + train_losses.get(k, 0) 
                    
                    # 更新进度条
                    train_iterator.set_description(f'Train Epoch [{epoch}/{self.total_epochs}]')
                    train_iterator.set_postfix(
                        ce_loss=train_losses.get('train_ce', 0).item()/(it+1), 
                        dc_loss=train_losses.get('train_dc', 0).item()/(it+1), 
                        total_loss=train_losses.get('train_total', 0).item()/(it+1)
                    )
                
                # 可视化
                with self.iter_counter.time_measurement("maintenance"):
                    if self.iter_counter.needs_displaying():
                        if isinstance(predicts, dict):
                            predicts = predicts['seg']
                        
                        # Brats数据可视化（选择第一个通道）
                        img_channel = 0 if images.shape[1] == 1 else 1  # 适应单通道或多通道
                        visuals = {
                            'images': images[:, img_channel].detach().cpu().numpy(),
                            'preds': torch.argmax(predicts, dim=1).detach().cpu().numpy(),
                            'gt_segs': segs.detach().cpu().numpy()
                        }
                        self.visualizer.display_current_results(self.iter_counter.steps_so_far, visuals)
                        self.visualizer.plot_current_losses(self.iter_counter.steps_so_far, losses)
                
                self.iter_counter.record_one_iteration()
            
            self.iter_counter.record_one_epoch()

            # 验证阶段
            if self.iter_counter.needs_evaluation():
                self.model.eval()
                val_losses = None
                val_metrics = {}
                sample_dict = {}
                sample_list = []
                
                val_iterator = tqdm(self.val_dataloader, total=len(self.val_dataloader))
                for it, (val_imgs, val_segs, val_names) in enumerate(val_iterator):
                    val_imgs = val_imgs.to(self.device)
                    val_segs = val_segs.to(self.device)

                    predict, losses = self.validate_one_step([val_imgs, val_segs])
                    
                    # 累积验证损失
                    if val_losses is None:
                        val_losses = losses
                    else:
                        for k, v in losses.items():
                            val_losses[k] = val_losses.get(k, 0) + v
                    
                    val_iterator.set_description(f'Eval Epoch [{epoch}/{self.total_epochs}]')
                    val_iterator.set_postfix(
                        ce_loss=val_losses.get('val_ce', 0).item()/(it+1), 
                        dc_loss=val_losses.get('val_dc', 0).item()/(it+1)
                    )

                    # 组织样本用于3D评估（Brats是3D数据）
                    for i, name in enumerate(val_names):
                        # Brats的患者名称格式如：Brats18_TCIA09_141_1
                        patient_name = name  # 直接使用患者文件夹名
                        sample_dict[patient_name] = sample_dict.get(patient_name, []) + [
                            (predict[i].detach().cpu().argmax(dim=0), val_segs[i].detach().cpu())
                        ]

                # 计算平均验证损失
                for k in val_losses.keys():
                    val_losses[k] = val_losses[k] / len(self.val_dataloader)
                
                # 计算3D Dice和ASD指标
                pred_results_list = []
                gt_segs_list = []
                
                for patient_name, samples in sample_dict.items():
                    # 对于每个患者，将所有切片堆叠成3D体积
                    preds = torch.stack([s[0] for s in samples], dim=-1)  # (H, W, D)
                    targets = torch.stack([s[1] for s in samples], dim=-1)  # (H, W, D)
                    
                    # 只评估有标签的切片
                    if targets.sum() > 0:
                        pred_results_list.append(preds)
                        gt_segs_list.append(targets)

                # 计算指标
                val_metrics['dice'] = mean_dice_new(
                    pred_results_list, gt_segs_list, 
                    self.opt['num_classes'], self.opt.get('organ_list', [])
                )
                val_metrics['asd'] = mean_asd(
                    pred_results_list, gt_segs_list, 
                    self.opt['num_classes'], self.opt.get('organ_list', [])
                )    

                # 保存最佳模型
                current_avg_dice = val_metrics['dice'].get('dice_avg', 0)
                if current_avg_dice > self.best_avg_dice:
                    self.best_avg_dice = current_avg_dice
                    self.save_best_models(self.iter_counter.epochs_so_far, current_avg_dice)
                    print(f'New best model saved with dice: {current_avg_dice:.4f}')
                else:
                    if self.iter_counter.needs_saving():
                        self.save_models(self.iter_counter.epochs_so_far, current_avg_dice)

                # 学习率调度
                if isinstance(self.schedular, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.schedular.step(current_avg_dice)
                else:
                    self.schedular.step()

                # 可视化验证结果
                self.visualizer.plot_current_losses(self.iter_counter.epochs_so_far, val_losses)
                self.visualizer.plot_current_metrics(self.iter_counter.epochs_so_far, val_metrics['dice'], 'Dice_metrics')
                self.visualizer.plot_current_metrics(self.iter_counter.epochs_so_far, val_metrics['asd'], 'Asd_metrics')
                
                print(f'Epoch {epoch}: Dice_avg = {current_avg_dice:.4f}, Best_Dice = {self.best_avg_dice:.4f}')
                
                self.model.train()  # 切换回训练模式


# Brats专用的配置示例
def get_brats_config():
    """返回Brats数据集的默认配置"""
    config = {
        'data_root': '/home/slam/qzx/dataset/Brats_2018/LGG',
        'source_sites': ['t2'],  # t2模态
        'batch_size': 4,
        'num_workers': 4,
        'total_epochs': 100,
        'lr': 0.001,
        'gpu_id': 0,
        'random_seed': 42,
        'num_classes': 2,  
        'organ_list': ['background', 'LGG'],
        'checkpoint_dir': './checkpoints_brats',
        'continue_train': False,
        'resume': '',
        'lr_scheduler': 'step',  # 适合Brats的调度器
    }
    return config


if __name__ == "__main__":
    # 使用示例
    opt = get_brats_config()
    trainer = Brats_SourceDomainTrainer(opt)
    trainer.launch()