import torch
from torch.utils.data import DataLoader
from Dataloader import Dataloader_3D_cl
from utils.metrics import iou_score,binary_iou,branch_score
from Dice_loss3D_binary_CE import Dice_BCE_CL_3D, Central_line_loss, Attention, JCAM_loss, Dice
from HR_Fuzzy_fuzzyencoder_4 import Fuzzy_3DUNet
import torch.optim as optim
from functools import partial
from utils.utils import MetricList, chk_mkdir, Logger
from torch.autograd import Variable
import os
import numpy as np
import math
from resolution_metrics import ssim_metric_train
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

def visualize_in_batches(mu_history, mu_or_sigma, batch_size=5, cols=5):

    n = len(mu_history)
    if n ==30:
        for e in range(n):
            mu_e = mu_history[e]  # shape: (fuzzynum, channels)
            df_e = pd.DataFrame(mu_e)
            
            csv_name = f"{mu_or_sigma}_epoch{e}.csv"
            df_e.to_csv(os.path.join(results_folder, csv_name), index=False)
            print(f"Saved {n} CSV files, from {mu_or_sigma}_epoch0.csv to {mu_or_sigma}_epoch{n-1}.csv")
        
    idx = 0
    pic_num= 0
    fuzzynum = mu_history[0].shape[0]
    while idx < n:
        sub_data = mu_history[idx : idx + batch_size]
        sub_count = len(sub_data)
        if sub_count == 0:
            break

        rows = fuzzynum
        cols = sub_count
        
        fig, axs = plt.subplots(rows, cols, figsize=(5* cols, 3.5 * rows), sharey=True)

        if rows == 1 and cols == 1:
            axs = [[axs]]
        elif rows == 1:
            axs = [axs]
        elif cols == 1:
            axs = [[ax] for ax in axs]

        for col_i, mu_final in enumerate(sub_data):
            
            channels = mu_final.shape[1]
            
            for row_i in range(rows):
                ax = axs[row_i][col_i]
                bar_data = mu_final[row_i]
                ax.bar(range(channels), bar_data, width=0.5)
                ax.set_title(f"epoch idx={idx+ col_i}, fuzzy={row_i}")
                ax.set_xlabel("Channel index")

        plt.tight_layout()
        saved_filename = f"{mu_or_sigma}_{pic_num}.png"
        fig.savefig(os.path.join(results_folder, saved_filename), dpi=300, bbox_inches='tight')
        plt.close(fig)
        #plt.show()

        idx += sub_count
        pic_num += 1

log_str = '/media/ssd/wsy/Fuzzy/LR_Fuzzy_UNet/'
tr_log = '/media/ssd/wsy/Fuzzy/LR_Fuzzy_UNet/'
def add_to_log(st):
    global log_str
    print (st)
    log_str = log_str+'\n'+st
    with open(os.path.join("./checkpoint/FuzzySR/tt_cross_1", 'tr_log_01jcam_0001att_72.txt'), 'w') as f:
        f.write(log_str)
    return log_str


os.environ['CUDA_VISIBLE_DEVICES'] = '3'
device_num = 0
device = torch.device('cuda:{}'.format(device_num))
net =Fuzzy_3DUNet().to(device)

n_epochs = 30
n_batch = 1
print("Use", torch.cuda.device_count(), 'gpus')


train_data = Dataloader_3D_cl(r"/media/RAIDARRAY/wsy/ALL/Train/", data_augmentation=True,cl_flag=None) #"/media/RAIDARRAY/wsy/ALL/Train/" #/media/RAIDARRAY/wsy/vessel/Train/
valid_data = Dataloader_3D_cl(r"/media/RAIDARRAY/wsy/ALL/Valid/", data_augmentation=False,cl_flag=None) #/media/RAIDARRAY/wsy/ALL/BAS_72/Valid/
'''
net=Fuzzy_3DUNet()
checkpoint_path = "/media/ssd/wsy/Fuzzy/checkpoint/LR_Fuzzy_fuzzyencoder4_triang_loss_tdis_nocross/best_fuzzy_model_2att5_2data_moreloss.pt"
checkpoint = torch.load(checkpoint_path, map_location=device)
net.load_state_dict(checkpoint['model_state_dict'])
net = net.to(device)
'''
loss_r = torch.nn.MSELoss()
loss_seg = Dice_BCE_CL_3D()
att_loss = Attention()
loss_jcam = JCAM_loss()
dice = Dice()  


optimizer = optim.Adam(net.parameters(), lr=5e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.7, verbose=1, min_lr=1e-7, patience=3)

metric_list = MetricList({'branch_score': partial(branch_score)})
results_folder = os.path.join("./checkpoint", "FuzzySR/tt_cross_1")  ##############Attention gauss_triang gauss_tdis and gauss_triang_tdis use FuzzyAttention_Layer(32, 32, 32, 1) is 1 !!!!!!!!!!!!!!!!!!!
verbose = True

if not os.path.exists(results_folder):
    os.makedirs(results_folder)

min_loss = np.inf
min_iou = 0
max_metric = 0
epsilon = 1e-6
#logger = Logger(verbose=verbose)
mu_history = []     # list of numpy arrays, each is shape [C]
sigma_history = []
for epoch_idx in range(1, n_epochs + 1):
    net.train(True)
    epoch_running_loss = 0
    #epoch_cl_loss = 0
    for batch_idx, (X_batch, y_batch,  hr_img_batch, *rest) in enumerate(DataLoader(train_data, batch_size=n_batch, shuffle=True)):
        X_batch = Variable(X_batch.to(device=device))
        y_batch = Variable(y_batch.to(device=device))
        hr_img_batch = Variable(hr_img_batch.to(device=device))
        

        optimizer.zero_grad()
        pred_hr, attention_map, y_out = net(X_batch)
        


        if torch.isnan(y_out).any():
            print("Y_out contains NaN values")

        jcam_loss = loss_jcam(y_out, y_batch)
        #print("Shape of y_batch:", y_out.shape)
        training_loss_seg = loss_seg(y_out, y_batch, y_batch)*0.9 + jcam_loss*0.1
     
        
        training_loss_r_ = loss_r(pred_hr, hr_img_batch)
        att_loss_r = att_loss(pred_hr, hr_img_batch, attention_map)
        training_loss_r = att_loss_r*0.001 + training_loss_r_*100 #################
        
        ##########training_loss_r = loss_r(pred_hr, hr_img_batch) ################
        
        
        training_loss = training_loss_seg + training_loss_r
        epoch_running_loss = training_loss.item() + epoch_running_loss
        
        training_loss.backward()
        optimizer.step()
        '''
        current_mu = net.att3.fuzzyattention.mu
        current_mu = current_mu.cpu().detach().numpy()
        current_mu = current_mu.squeeze()
        mu_history.append(current_mu)
        visualize_in_batches(mu_history, "mu", batch_size=5, cols=5)
        '''
        print("Epoch %d, Batch %d/%d, Train Loss%0.6f, Seg loss%0.6f, HR loss%0.6f, SR loss%0.6f"%(epoch_idx, batch_idx+1, len(train_data), training_loss,training_loss_seg,training_loss_r,training_loss_r_))
        
    current_train_loss = epoch_running_loss / (batch_idx + 1)
    net.train(False)
    del X_batch, y_batch, hr_img_batch, pred_hr, y_out, attention_map 
    log_str=add_to_log("Epoch %d, Batch %d/%d"%(epoch_idx, batch_idx+1, len(train_data)))
    log_str=add_to_log("train_loss=%0.6f"% (current_train_loss))
    '''
    current_mu = net.att3.fuzzyattention.mu
    current_mu = current_mu.cpu().detach().numpy()
    current_mu = current_mu.squeeze()

    
    current_sigma = net.att3.fuzzyattention.sigma
    current_sigma = current_sigma.cpu().detach().numpy()
    current_sigma = current_sigma.squeeze()
    
    mu_history.append(current_mu)
    sigma_history.append(current_sigma)
    
    visualize_in_batches(mu_history, "mu", batch_size=5, cols=5)
    visualize_in_batches(sigma_history, "sigma", batch_size=5, cols=5)
    '''
    # valid
    net.train(False)
    metric_list.reset()
    running_val_loss = 0.0
    running_val_iou = 0.0
    running_val_dice = 0.0
    sum_ssim = 0.0
    for batch_idx,(X_batch, y_batch, hr_img_batch, *rest) in enumerate(DataLoader(valid_data, batch_size=n_batch)):
        X_batch = Variable(X_batch.to(device=device))
        y_batch = Variable(y_batch.to(device=device))
        hr_img_batch = Variable(hr_img_batch.to(device=device))
     
        with torch.no_grad():   # Cuda out of memory
            pred_hr, attention_map, pred = net(X_batch)
            ###pred_hr, pred= net(X_batch)    
        val_iou = binary_iou(pred, y_batch)
        val_dice = dice(pred,y_batch)
        
        sr_loss = loss_r(pred_hr, hr_img_batch)
        val_loss = loss_seg(pred, y_batch,y_batch)*0.9 + sr_loss*100 + att_loss(pred_hr, hr_img_batch, attention_map)*0.001 + loss_jcam(pred, y_batch)*0.1
        
        
        ###val_loss = loss_seg(pred, y_batch) + loss_r(pred_hr, hr_img_batch)
        metric_list(pred, y_batch)
        
        
        running_val_loss += val_loss.item()
        running_val_iou += val_iou.item()
        running_val_dice += val_dice.item()
        
        ssim_value_batch = ssim_metric_train(pred_hr, hr_img_batch)
        sum_ssim += ssim_value_batch.item()
        
    current_iou = running_val_iou / (batch_idx + 1)
    current_dice = running_val_dice / (batch_idx + 1)
    current_val_loss = running_val_loss / (batch_idx + 1)
    ssim_value = sum_ssim / (batch_idx + 1)
    
    log_str=add_to_log("val_loss=%0.6f"%(current_val_loss))
    val_logs = {'val_loss': running_val_loss / (batch_idx + 1), **metric_list.get_results(normalize=batch_idx + 1),
                'iou': current_iou, 'ssim': ssim_value}
    current_metric = val_logs['branch_score'] + val_logs['ssim']
    scheduler.step(current_metric)
    log_str=add_to_log("branch_score = %0.6f"% (current_metric))
    log_str=add_to_log("SSIM_score = %0.6f"% (ssim_value))
    log_str=add_to_log("IoU_score = %0.6f"% (current_iou))
    log_str=add_to_log("Dice_score = %0.6f"% (current_dice))

    #scheduler.step(current_train_loss)
    del X_batch, y_batch, hr_img_batch,pred_hr, pred, attention_map

    if current_metric > max_metric:
        checkpoint = {
        'epoch': epoch_idx,
        'model_state_dict': net.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        }
        torch.save(checkpoint,os.path.join(results_folder, 'best_fuzzy_model_01jcam_0001att_72.pt'))
        #torch.save(net, os.path.join(results_folder, 'best_uncertainty_model.pt'))
        log_str=add_to_log("Updating best module !")
        max_metric = val_logs['branch_score'] + val_logs['ssim']
        # saving latest model
checkpoint = {
'epoch': epoch_idx,
'model_state_dict': net.state_dict(),
'optimizer_state_dict': optimizer.state_dict(),
}
torch.save(checkpoint,os.path.join(results_folder, 'lastest_fuzzy_model.pt'))
 
