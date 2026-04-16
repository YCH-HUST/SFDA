import torch
from .iter_counter import IterationCounter
from .visualizer import Visualizer
from .metric_tracker import MetricTracker
from .metrics import mean_dice, mean_dice_new, mean_asd, keepmaxregion
###from .distribution_estimation import kmeans, pairwise_cosine
from .masking import FixedThresholding,SoftMatchWeighting
from .dist_align import DistAlignEMA

from .affinity import get_indices_of_pairs
from .contour import KeepMaxContour

def get_device(gpu_id=None):
    if torch.cuda.is_available():
        if gpu_id is not None:
            return torch.device(f'cuda:{gpu_id}')
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')