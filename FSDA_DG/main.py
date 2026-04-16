import argparse, os, sys, datetime, importlib

from tqdm import tqdm

os.environ['KMP_DUPLICATE_LIB_OK']='true'
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import torch.optim
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from engine import train_warm_up,evaluate,train_one_epoch_SBF,train_one_epoch,prediction_wrapper
from util.misc import get_device
from losses import SetCriterion
import numpy as np
import random
from torch.optim import lr_scheduler
from dataloaders.TwoStreamBatchSampler import TwoStreamBatchSampler1
import math
from networks.net_factory import net_factory

# ASD计算相关的导入
from scipy import ndimage
from scipy.ndimage import distance_transform_edt

def compute_asd(pred, target, spacing=(1.0, 1.0), connectivity=1):
    """
    修复版的ASD计算 - 正确计算表面距离
    """
    try:
        pred_binary = (pred > 0).astype(np.uint8)
        target_binary = (target > 0).astype(np.uint8)
        
        # 检查空掩码
        if np.sum(pred_binary) == 0 and np.sum(target_binary) == 0:
            return 0.0
        elif np.sum(pred_binary) == 0 or np.sum(target_binary) == 0:
            h, w = pred_binary.shape
            diagonal_distance = np.sqrt((h * spacing[0])**2 + (w * spacing[1])**2)
            return float(diagonal_distance)
        
        # 表面检测
        def get_boundary(mask):
            structure = ndimage.generate_binary_structure(2, connectivity)
            eroded = ndimage.binary_erosion(mask, structure=structure)
            boundary = mask & (~eroded)
            return boundary
        
        pred_boundary = get_boundary(pred_binary)
        target_boundary = get_boundary(target_binary)
        
        if np.sum(pred_boundary) == 0 or np.sum(target_boundary) == 0:
            h, w = pred_binary.shape
            diagonal_distance = np.sqrt((h * spacing[0])**2 + (w * spacing[1])**2)
            return float(diagonal_distance)
        
        # 关键修复：计算到对方边界的距离
        # 方法1：使用更直接的距离计算
        pred_boundary_coords = np.argwhere(pred_boundary > 0)
        target_boundary_coords = np.argwhere(target_boundary > 0)
        
        if len(pred_boundary_coords) == 0 or len(target_boundary_coords) == 0:
            h, w = pred_binary.shape
            diagonal_distance = np.sqrt((h * spacing[0])**2 + (w * spacing[1])**2)
            return float(diagonal_distance)
        
        # 计算pred边界点到target边界的最小距离
        pred_to_target_dists = []
        for pred_coord in pred_boundary_coords:
            # 计算到所有target边界点的欧氏距离（考虑spacing）
            distances = np.sqrt(
                ((pred_coord[0] - target_boundary_coords[:, 0]) * spacing[0])**2 +
                ((pred_coord[1] - target_boundary_coords[:, 1]) * spacing[1])**2
            )
            min_dist = np.min(distances)
            pred_to_target_dists.append(min_dist)
        
        # 计算target边界点到pred边界的最小距离
        target_to_pred_dists = []
        for target_coord in target_boundary_coords:
            distances = np.sqrt(
                ((target_coord[0] - pred_boundary_coords[:, 0]) * spacing[0])**2 +
                ((target_coord[1] - pred_boundary_coords[:, 1]) * spacing[1])**2
            )
            min_dist = np.min(distances)
            target_to_pred_dists.append(min_dist)
        
        # 计算平均表面距离
        if len(pred_to_target_dists) == 0 or len(target_to_pred_dists) == 0:
            h, w = pred_binary.shape
            diagonal_distance = np.sqrt((h * spacing[0])**2 + (w * spacing[1])**2)
            return float(diagonal_distance)
        
        mean_pred_to_target = np.mean(pred_to_target_dists)
        mean_target_to_pred = np.mean(target_to_pred_dists)
        asd_value = (mean_pred_to_target + mean_target_to_pred) / 2.0
        
        
        return float(asd_value)
        
    except Exception as e:
        print(f"Error computing ASD: {e}")
        import traceback
        traceback.print_exc()
        h, w = pred.shape
        diagonal_distance = np.sqrt((h * spacing[0])**2 + (w * spacing[1])**2)
        return float(diagonal_distance)

def evaluate_asd(model, data_loader, device, num_classes=5):
    """
    使用正确spacing的ASD评估
    """
    model.eval()
    asd_scores = [[] for _ in range(num_classes)]
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            images = batch["images"].to(device)
            labels = batch["labels"].to(device)
            
            # 获取spacing信息
            if 'spacing' in batch:
                spacing_info = batch['spacing']
            else:
                # 如果没有spacing信息，使用默认值并警告
                #print("Warning: No spacing information found, using default (1.0, 1.0)")
                spacing_info = [(1.0, 1.0)] * images.shape[0]
            
            outputs = model(images)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            
            preds = torch.argmax(outputs, dim=1)
            
            for i in range(preds.shape[0]):
                pred_np = preds[i].cpu().numpy().astype(np.uint8)
                label_np = labels[i].cpu().numpy().astype(np.uint8)
                
                # 获取当前样本的spacing
                if isinstance(spacing_info, (list, tuple)) and len(spacing_info) > i:
                    spacing = spacing_info[i]
                    if isinstance(spacing, torch.Tensor):
                        spacing = spacing.cpu().numpy()
                    # 确保spacing是2D的
                    if len(spacing) > 2:
                        spacing = spacing[:2]  # 取前两个维度
                else:
                    spacing = (1.0, 1.0)
                
                for class_id in range(1, num_classes):
                    pred_class = (pred_np == class_id).astype(np.uint8)
                    label_class = (label_np == class_id).astype(np.uint8)
                    
                    if np.sum(label_class) > 0:
                        asd_value = compute_asd(pred_class, label_class, spacing=spacing)
                        asd_scores[class_id].append(asd_value)
    
    # 计算统计信息
    mean_asd_per_class = [0.0]  # 背景类为0
    for class_id in range(1, num_classes):
        if len(asd_scores[class_id]) > 0:
            class_mean_asd = np.mean(asd_scores[class_id])
        else:
            class_mean_asd = np.inf
        mean_asd_per_class.append(class_mean_asd)
    
    foreground_asd = [asd for asd in mean_asd_per_class[1:] if asd != np.inf]
    mean_asd = np.mean(foreground_asd) if len(foreground_asd) > 0 else np.inf
    
    model.train()
    return mean_asd_per_class, mean_asd

def worker_init_fn(worker_id):
    np.random.seed(np.random.get_state()[1][0] + worker_id)

def seed_everything(seed=None):
    max_seed_value = np.iinfo(np.uint32).max
    min_seed_value = np.iinfo(np.uint32).min
    try:
        if seed is None:
            seed = os.environ.get("PL_GLOBAL_SEED", random.randint(min_seed_value, max_seed_value))
        seed = int(seed)
    except (TypeError, ValueError):
        seed = random.randint(min_seed_value, max_seed_value)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f'training seed is {seed}')
    return seed

def get_parser(**parser_kwargs):
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(**parser_kwargs)
    parser.add_argument(
        "-r",
        "--resume",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="resume from logdir or checkpoint in logdir",
    )


    #revise the yaml file
    # list=["configs\efficientUnet_LEG_to_BSSFP.yaml"]



    parser.add_argument(
        "-b",
        "--base",
        nargs="*",
        metavar="base_config.yaml",
        help="paths to base configs. Loaded from left-to-right. "
        "Parameters can be overwritten or added with command-line options of the form `--key value`.",
        default=list()

    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=22,
        help="seed for seed_everything",
    )
    parser.add_argument(
        "-f",
        "--postfix",
        type=str,
        default="",
        help="post-postfix for default name",
    )

    parser.add_argument('--labeled_bs', type=float, default=0.5, help='labeled_batch_size per gpu')
    parser.add_argument('--labelnum', type=float, default=0.5
                        , help='labeled data')
    parser.add_argument('--data', type=str, default="Abdiminal", help='data type')

    return parser
def patients_to_slices(dataset, patiens_num, data_number):
    ref_dict = None
    if "Adbominal" in dataset:
        label_size = data_number *  patiens_num
    elif "Cardiac":
        label_size = data_number * patiens_num
    else:
        print("Error")
    return int((label_size // 8) * 8)
def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)

def instantiate_from_config(config):
    if not "target" in config:
        raise KeyError("Expected key `target` to instantiate.")
    return get_obj_from_str(config["target"])(**config.get("params", dict()))#获得target的值

class DataModuleFromConfig(torch.nn.Module):
    def __init__(self, batch_size, train=None, validation=None, test=None,
                 num_workers=None):
        super().__init__()
        self.batch_size = batch_size
        self.dataset_configs = dict()
        self.num_workers = num_workers if num_workers is not None else batch_size*2
        if train is not None:
            self.dataset_configs["train"] = train
            self.train_dataloader = self._train_dataloader
        if validation is not None:
            self.dataset_configs["validation"] = validation
            self.val_dataloader = self._val_dataloader
        if test is not None:
            self.dataset_configs["test"] = test
            self.test_dataloader = self._test_dataloader

    def prepare_data(self):
        for data_cfg in self.dataset_configs.values():
            instantiate_from_config(data_cfg)

    def setup(self):
        self.datasets = dict(
            (k, instantiate_from_config(self.dataset_configs[k]))
            for k in self.dataset_configs)

    def _train_dataloader(self):
        return DataLoader(self.datasets["train"], batch_size=self.batch_size,
                          num_workers=self.num_workers, shuffle=True)

    def _val_dataloader(self):
        return DataLoader(self.datasets["validation"],
                          batch_size=self.batch_size,
                          num_workers=self.num_workers)

    def _test_dataloader(self):
        return DataLoader(self.datasets["test"], batch_size=self.batch_size,
                          num_workers=self.num_workers)

torch.backends.cudnn.benchmark = True

if __name__ == "__main__":
    now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    sys.path.append(os.getcwd())
    parser = get_parser()
    opt, unknown = parser.parse_known_args() #输出知道的参数和不知道的参数
    seed=seed_everything(opt.seed)
    if opt.resume:
        if not os.path.exists(opt.resume):
            raise ValueError("Cannot find {}".format(opt.resume))
    if opt.base:
        cfg_fname = os.path.split(opt.base[0])[-1]
        cfg_name = os.path.splitext(cfg_fname)[0]
        name = "_" + cfg_name
    else:
        name=None
        raise ValueError('no config')

    nowname = now +f'_seed{seed}'+ name + opt.postfix
    logdir = os.path.join("logs", nowname)
    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    visdir= os.path.join(logdir, "visuals")
    testvisdir= os.path.join(logdir, "testvisuals")
    for d in [logdir, cfgdir, ckptdir,visdir ]:
        os.makedirs(d, exist_ok=True)

#封装yaml
    configs = [OmegaConf.load(cfg) for cfg in opt.base]
    cli = OmegaConf.from_dotlist(unknown)
    config = OmegaConf.merge(*configs, cli)
    OmegaConf.save(config,os.path.join(cfgdir, "{}-project.yaml".format(now)))

    model_config = config.pop("model", OmegaConf.create())
    optimizer_config = config.pop('optimizer', OmegaConf.create())
    data_config = config.pop("data", OmegaConf.create())
    SBF_config = config.pop('saliency_balancing_fusion',OmegaConf.create())#是否启用saliency_balancing_fusion

    model = net_factory(net_type="mcnet2d_v1", in_chns=1, class_num=5)

    device = get_device()
    model = model.to(device)
#改掉了


    # if getattr(model_config.params, 'base_learning_rate') :
    #     bs, base_lr = config.data.params.batch_size, optimizer_config.base_learning_rate
    #     lr = bs * base_lr
    # else:

    bs, lr =data_config.params.batch_size, optimizer_config.learning_rate

    # # if getattr(model_config.params, 'pretrain') :
    # #     param_dicts = model.optim_parameters()
    # else:
    param_dicts = [{"params": [p for n, p in model.named_parameters() if p.requires_grad], "lr_scale": 1}]

    opt_params = {'lr': lr}
    for k in ['momentum', 'weight_decay']:
        if k in optimizer_config:
            opt_params[k] = optimizer_config[k]

    criterion = SetCriterion()

    print('optimization parameters: ', opt_params)
    opt2 = eval(optimizer_config['target'])(param_dicts, **opt_params)

    if optimizer_config.lr_scheduler =='lambda':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + 1 + 0 - 50) / float(optimizer_config.max_epoch-50 + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(opt2, lr_lambda=lambda_rule)
    else:
        scheduler=None
        print('We follow the SSDG learning rate schedule by default, you can add your own schedule by yourself')
        raise NotImplementedError









#数据读入

    data = instantiate_from_config(data_config)
    data.prepare_data()
    data.setup()
    print(len(data.datasets["train"]))#datasets 构建完成 返回的sample
    ###
    # #sample = {"images": img,
    #             "labels":lb[0].long(),
    #             "is_start": is_start,
    #             "is_end": is_end,
    #             "nframe": nframe,
    #             "scan_id": scan_id,
    #             "z_id": z_id,
    #             "aug_images": aug_img,
    #             }
    total_slices = len(data.datasets["train"])
    labeled_slice = patients_to_slices(opt.data, opt.labelnum, total_slices)#返回需要标签的样本数量
    print("Total silices is: {}, labeled slices is: {}".format(total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    labeled_each_batch = data_config.params.batch_size - opt.labeled_bs * data_config.params.batch_size
    batch_sampler = TwoStreamBatchSampler1(labeled_idxs, unlabeled_idxs, data_config.params.batch_size,
                                          data_config.params.batch_size - opt.labeled_bs * data_config.params.batch_size)
    def worker_init_fn(worker_id):
        random.seed(22 + worker_id)
    train_loader=DataLoader(data.datasets["train"], batch_sampler=batch_sampler,
                          num_workers=4,  persistent_workers=True,  pin_memory = True, worker_init_fn=worker_init_fn)

    val_loader=DataLoader(data.datasets["validation"], batch_size=data.batch_size,  num_workers=1)

    if data.datasets.get('test') is not None:
        test_loader=DataLoader(data.datasets["test"], batch_size=1, num_workers=1)
        best_test_dice = 0
        test_phase=True
    else:
        test_phase=False
    from torch.nn.modules.loss import CrossEntropyLoss

    if getattr(optimizer_config, 'warmup_iter'):
        if optimizer_config.warmup_iter>0:
            train_warm_up(model, criterion, train_loader, opt, device, lr, optimizer_config.warmup_iter)
    cur_iter=0
    best_dice=0
    best_asd = np.inf  # 初始化最佳ASD
    label_name=data.datasets["train"].all_label_names
#修改###
    assert optimizer_config.max_epoch > 0 or optimizer_config.max_iter > 0
    if optimizer_config.max_iter > 0:
        max_epoch= optimizer_config.max_iter // len(train_loader) + 1
        print('detect identified max iteration, set max_epoch to 999')
    else:
        max_epoch= optimizer_config.max_epoch
    iterator = tqdm(range(max_epoch), ncols=70)
########



    for cur_epoch in iterator:
        if SBF_config.usage:
            cur_iter = train_one_epoch_SBF(model, criterion,train_loader,opt2,device,cur_epoch,cur_iter, optimizer_config.max_iter, SBF_config, visdir, int(opt.labeled_bs *data_config.params.batch_size))
        else:
            cur_iter = train_one_epoch(model, criterion, train_loader, opt2, device, cur_epoch, cur_iter, optimizer_config.max_iter)
        if scheduler is not None:
            scheduler.step()

        # Save Bset model on val
        if (cur_epoch+1)%2==0:
            cur_dice = evaluate(model, val_loader, device)
            cur_asd_per_class, cur_mean_asd = evaluate_asd(model, val_loader, device)
            
            # 更新最佳DICE
            if np.mean(cur_dice) > best_dice:
                best_dice = np.mean(cur_dice)
                for f in os.listdir(ckptdir):
                    if 'val' in f:
                        os.remove(os.path.join(ckptdir,f))
                torch.save({'model': model.state_dict()}, os.path.join(ckptdir,f'val_best_epoch_{cur_epoch}.pth'))

            # 更新最佳ASD
            if cur_mean_asd < best_asd and cur_mean_asd != np.inf:
                best_asd = cur_mean_asd

            # 输出DICE和ASD结果
            dice_str = f'Epoch [{cur_epoch}]   '
            for i,d in enumerate(cur_dice):
                dice_str += f'Class {i}: {d:.4f}, '
            dice_str += f'Validation DICE {np.mean(cur_dice):.4f}/{best_dice:.4f}'
            print(dice_str)

            asd_str = f'Epoch [{cur_epoch}]   '
            for i,asd in enumerate(cur_asd_per_class):
                if i == 0:  # 跳过背景类
                    continue
                asd_value = f'{asd:.4f}' if asd != np.inf else 'inf'
                asd_str += f'Class {i}: {asd_value}, '
            asd_mean = f'{cur_mean_asd:.4f}' if cur_mean_asd != np.inf else 'inf'
            asd_best = f'{best_asd:.4f}' if best_asd != np.inf else 'inf'
            asd_str += f'Validation ASD {asd_mean}/{asd_best}'
            print(asd_str)

        # Save latest model
        if (cur_epoch+1)%50==0:
            torch.save({'model': model.state_dict()}, os.path.join(ckptdir,'latest{}.pth'.format(cur_epoch+1)))


        if cur_iter >= optimizer_config.max_iter and optimizer_config.max_iter>0:
            torch.save({'model': model.state_dict()}, os.path.join(ckptdir, 'latest.pth'))
            print(f'End training with iteration {cur_iter}')
            break