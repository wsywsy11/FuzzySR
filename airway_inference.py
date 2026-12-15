import os
import SimpleITK as sitk
import numpy as np
import torch
from scipy import ndimage
import skimage.measure as measure
from lungmask import mask
from tqdm import tqdm
from time import time
from HR_Fuzzy_fuzzyencoder_4 import Fuzzy_3DUNet
from torch.nn.parallel import DataParallel

os.environ['CUDA_VISIBLE_DEVICES'] = '2'
device_num = 0
device = torch.device('cuda:{}'.format(device_num))

def adjust_window(image, window_center=-300, window_width=1800):
    win_min = window_center - window_width // 2
    win_max = window_center + window_width // 2
    image = 255.0 * (image - win_min) / (win_max - win_min)
    image[image>255] = 255
    image[image<0] = 0
    return image
    
def zcore_normalization(images, p995=255, p005=10.1, mean=124.6, std=64):
    images = (images - mean)/std
    return images
    

def large_connected_domain(label):
    cd, num = measure.label(label, return_num=True, connectivity=1)
    if num ==0:
        return ndimage.binary_fill_holes(label).astype(np.uint8)
    else:
        volume = np.zeros([num])
        for k in range(num):
            volume[k] = ((cd == (k + 1)).astype(np.uint8)).sum()
        volume_sort = np.argsort(volume)
        flag = True
        idex = -1
        while flag:
            label = (cd == (volume_sort[idex] + 1)).astype(np.uint8)
            label_voi = np.where(label > 0)
            z_min, z_max = min(label_voi[0]), max(label_voi[0])
            y_min, y_max = min(label_voi[1]), max(label_voi[1])
            x_min, x_max = min(label_voi[2]), max(label_voi[2])
            z, y, x = z_max-z_min, y_max-y_min,x_max-x_min
            if z/y > 10 or z/x>10:
                print("check this prediction!!!")
                idex += 1
            else:
                flag = False
        label = ndimage.binary_fill_holes(label)
        label = label.astype(np.uint8)
    return label
    
def post_trachea(image_array, mask_array):
    z, y, x = mask_array.shape
    gt_voi = np.where(mask_array > 0)
    _, mask_zmax = min(gt_voi[0]), max(gt_voi[0])
    z_start = mask_zmax - 30
    flag = True
    Failed_flag = False
    while flag:
        slice_n = mask_array[z_start, :, :]
        contours, _ = cv2.findContours(slice_n, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 1:
            z_start += 1
            continue
        contour_area = cv2.contourArea(contours[0])
        if contour_area < 50:
            z_start += 1
        else:
            flag = False
        if z_start >= z:
            print("give up post-processing")
            Failed_flag = True
            break
    if Failed_flag:
        return mask_array
    else:
        z_end = z
        gt_sub = mask_array[z_start:z_end, :, :]
        img_sub = image_array[z_start:z_end, :, :]

        gtsub_voi = np.where(gt_sub > 0)
        roi_voxels = img_sub[gtsub_voi]

        airway_mean = np.mean(roi_voxels)
        airway_std = np.std(roi_voxels)
        airway_min = airway_mean - airway_std * 2
        airway_max = airway_mean + airway_std * 2

        y_min, y_max = min(gtsub_voi[1]) - 10, max(gtsub_voi[1]) + 10
        x_min, x_max = min(gtsub_voi[2]) - 5, max(gtsub_voi[2]) + 5
        for i in range(z_start, z_end):
            slice = image_array[i, y_min:y_max, x_min:x_max]
            slice_mask = mask_array[i, y_min:y_max, x_min:x_max]
            threshmask = np.zeros_like(slice_mask)
            threshmask[slice > airway_min] = 1
            threshmask[slice > airway_max] = 0
            mask_array[i, y_min:y_max, x_min:x_max] += threshmask

        mask_array[mask_array > 0] = 1
        mask_array = large_connected_domain(mask_array)
        return mask_array

data_path = "data/img/"
save_path = "pred"

valid_list = []
for files in os.listdir(data_path):
    if files.endswith(".nii.gz"):
        name_without_extension = files.rsplit('.nii.gz', 1)[0] 
        print(name_without_extension)
        valid_list.append(name_without_extension)



with torch.no_grad():
    
    net = Fuzzy_3DUNet()
    
    device = torch.device('cuda:0')
    checkpoint_path = "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device)
    net.load_state_dict(checkpoint['model_state_dict'])
    net = net.to(device)
    
    
    net.eval()
    
   
    print("module loaded!")

    
    
    use_lungmask = True
    centerline = False
    cube_size = [128, 96, 64] #[128,96,144]
    # ======================================================
    fids = os.listdir(data_path)
    n_id = 0
    t_start = time()
  
    for fid in tqdm(fids):
        if not fid.split('.nii.gz')[0] in valid_list:
            continue
        print("=============== processing file %s ==================" % fid)
        image = sitk.ReadImage(data_path + fid)
        image_array = sitk.GetArrayFromImage(image)
        case_z, case_y, case_x = image_array.shape
        final_prediction = np.zeros_like(image_array)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        if use_lungmask:
            lung = mask.apply(image)
            lung[lung > 0] = 1
            print("Lung segmented!")
            gt_voi = np.where(lung > 0)
            print(gt_voi)
            z, y, x = lung.shape
            z_min, z_max = min(gt_voi[0])+10,max(gt_voi[0])-10 ##case_z no+-10
            y_min, y_max = min(gt_voi[1])+20, max(gt_voi[1])-20#has +-10
            x_min, x_max = min(gt_voi[2])+20, max(gt_voi[2])-20
            image_array_lung = image_array[z_min:z_max, y_min:y_max, x_min:x_max]
            print(image_array_lung.shape)
            volume_array = adjust_window(image_array_lung, window_center=-300, window_width=1800)
            #volume_array = zcore_normalization(volume_array, p995=255, p005=10.1, mean=124.6, std=64)
            pred = np.zeros(volume_array.shape)
        
            if centerline:
                pred_cl = np.zeros(volume_array.shape)
            pred_num = np.zeros(volume_array.shape)
            z, y, x = volume_array.shape
            print(volume_array.shape)
        
            if z < cube_size[0] or y < cube_size[1] or x < cube_size[0]:
                print("this is a compressed case, check: ", fid)
                continue
            volume_array = volume_array[np.newaxis, np.newaxis,...]
            for i in range(0, z, cube_size[0]//2):
                
                for j in range(0, y, cube_size[1]//2):
                    
                    for k in range(0, x, cube_size[2]//2):
                        z_start_idex = min(i, z - cube_size[0])
                        z_end_idex = min(z, i + cube_size[0])
                        x_start_idex = min(k, x - cube_size[2])
                        x_end_idex = min(x, k + cube_size[2])
                        y_start_idex = min(j, y - cube_size[1])
                        y_end_idex = min(y, j + cube_size[1])
                        patch = volume_array[:,:,z_start_idex:z_end_idex, y_start_idex:y_end_idex, x_start_idex:x_end_idex]
                        patch = zcore_normalization(patch, p995=255, p005=10.1, mean=76, std=75)
                        X_patch = torch.Tensor(patch).to(device)
                        
                        if centerline:
                            y_out  = net(X_patch)[0].cpu().detach().numpy()
                            cl_out = net(X_patch)[1].cpu().detach().numpy()
                            cl_out = np.round(cl_out).squeeze()[-1,...]
                            pred_cl[z_start_idex:z_end_idex, y_start_idex:y_end_idex, x_start_idex:x_end_idex] += cl_out
                        else:
                            hr_pred, y_out= net(X_patch)
                            y_out = y_out.cpu().detach().numpy()    

                        if y_out.shape[1] != 1:
                            y_out = np.round(y_out).squeeze()[-1,...]
                        elif y_out.shape[1] == 1:
                            y_out = np.round(y_out).squeeze()
                        pred[z_start_idex:z_end_idex, y_start_idex:y_end_idex, x_start_idex:x_end_idex] += y_out
                        pred_num[z_start_idex:z_end_idex, y_start_idex:y_end_idex, x_start_idex:x_end_idex] += np.ones(cube_size)
                        
            pred = pred / pred_num
            pred[pred >= 0.5] = 1
            pred[pred < 0.5] = 0
            pred = np.squeeze(pred)
            final_prediction[z_min:z_max, y_min:y_max, x_min:x_max] = pred
      
            final_prediction = large_connected_domain(final_prediction)
           
            out_IMG = sitk.GetImageFromArray(final_prediction.astype(np.uint8))
            out_IMG.SetDirection(image.GetDirection())
            out_IMG.SetOrigin(image.GetOrigin())
            out_IMG.SetSpacing(image.GetSpacing())
            del final_prediction, pred
            sitk.WriteImage(out_IMG, save_path + fid+'.nii.gz')
        n_id += 1
    t_end = time()
    print('time cost', (t_end - t_start)/n_id)