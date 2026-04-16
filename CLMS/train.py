import time
from options.train_options import TrainOptions
from data import create_dataset 
from models import create_model
from util.visualizer import Visualizer
from util import util

import torch
import numpy as np
import random

def setup_seed(seed):
    torch.manual_seed(seed)
    device = util.get_device()
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == 'cuda':
        torch.backends.cudnn.deterministic = True


if __name__ == '__main__':
    setup_seed(102)

    opt = TrainOptions().parse()   # get training options
    dataset = create_dataset(opt)  # create a dataset given opt.dataset_mode and other options
    dataset_size = len(dataset)    # get the number of images in the dataset.
    print('The number of training images = %d' % dataset_size)

    model = create_model(opt)      # create a model given opt.model and other options
    model.setup(opt)
    model.eval()               # regular setup: load and print networks; create schedulers
    visualizer = Visualizer(opt)   # create a visualizer that display/save images and plots
    total_iters = 0                # the total number of training iterations
    print('visualizer')

    for epoch in range(opt.epoch_count, opt.n_epochs + opt.n_epochs_decay + 1):    # outer loop for different epochs; we save the model by <epoch_count>, <epoch_count>+<save_latest_freq>
        epoch_start_time = time.time()  # timer for entire epoch
        iter_data_time = time.time()    # timer for data loading per iteration
        epoch_iter = 0                  # the number of training iterations in current epoch, reset to 0 every epoch
        visualizer.reset()
        for i, data in enumerate(dataset):  # inner loop within one epoch
        # reset the visualizer: make sure it saves the results to HTML at least once every epoch
        #     try:
                iter_start_time = time.time()  # timer for computation per iteration
                if total_iters % opt.print_freq == 0:
                    t_data = iter_start_time - iter_data_time

                total_iters += opt.batch_size
                epoch_iter += opt.batch_size
                epoch_iter_len = len(dataset)
                model.set_input(data)         # unpack data from dataset and apply preprocessing
                # if epoch+1 < 5:
                #     model.optimize_parameters(need_seg=False)   # calculate loss functions, get gradients, update network weights
                # else:
                #     model.optimize_parameters(need_seg=True)
                #
                # if epoch == 300:
                #     model.change_optimizer_seg(isChange=True)

                model.optimize_parameters(need_seg=True)

                if total_iters % opt.display_freq == 0:   # display images on visdom and save images to a HTML file
                    # print('total_iters', total_iters)
                    # print('opt.display_freq', opt.display_freq)
                    save_result = total_iters % opt.update_html_freq == 0
                    model.compute_visuals()
                    visualizer.display_current_results(model.get_current_visuals(), epoch, save_result)

                if total_iters % opt.print_freq == 0:    # print training losses and save logging information to the disk
                    losses = model.get_current_losses()
                    # print(losses)
                    t_comp = (time.time() - iter_start_time) / opt.batch_size
                    # visualizer.print_current_losses(epoch, epoch_iter, losses, t_comp, t_data)
                    temp_learning_rate = model.get_current_learing_rate()
                    visualizer.print_current_losses(epoch, epoch_iter, epoch_iter_len,losses, t_comp, t_data, temp_learning_rate)

                if total_iters % opt.save_latest_freq == 0:   # cache our latest model every <save_latest_freq> iterations
                    print('saving the latest model (epoch %d, total_iters %d)' % (epoch, total_iters))
                    save_suffix = 'iter_%d' % total_iters if opt.save_by_iter else 'latest'
                    model.save_networks(save_suffix)

                iter_data_time = time.time()
            # except:
            #     continue
        if epoch % opt.save_epoch_freq == 0:              # cache our model every <save_epoch_freq> epochs
            print('saving the model at the end of epoch %d, iters %d' % (epoch, total_iters))
            model.save_networks('latest')
            model.save_networks(epoch)

        print('End of epoch %d / %d \t Time Taken: %d sec' % (epoch, opt.n_epochs + opt.n_epochs_decay, time.time() - epoch_start_time))
        model.update_learning_rate()                     # update learning rates at the end of every epoch.
