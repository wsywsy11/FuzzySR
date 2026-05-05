import numpy as np
import torch
from torch.utils.data import Dataset
import os
import SimpleITK as sitk
#import torchio as tio
from utils.utils import zcore_normalization
from pylab import figure,subplot,imshow,show
from utils.Data_Transform import RandomCrop, RandomFlip_LR, RandomFlip_UD, Center_Crop, Compose,Resize


def expand_dims(mat):
    mat = np.expand_dims(mat, axis=0)
    return mat

def adjust_window(image, window_center=--300, window_width=1800):
    win_min = window_center - window_width // 2
    win_max = window_center + window_width // 2
    image = 255.0 * (image - win_min) / (win_max - win_min)
    image[image>255] = 255
    image[image<0] = 0
    return image


class Dataloader_3D_cl(Dataset):
    """Note all the data should be resampled to the same spacing in advance, see check_spacing.py
    The name of the image, mask and pseudo should be the same
    """
    def __init__(self, dataset_path: str, data_augmentation: bool, cl_flag:str):
        self.dataset_path = dataset_path
        self.img_path = os.path.join(dataset_path, 'lr/')
        self.HR_img_path = os.path.join(dataset_path, 'img/')
        self.mask_path = os.path.join(dataset_path, 'gt/')#'gt/vein/'
        
        self.error_log_path = "/media/ssd/wsy/Fuzzy/checkpoint/Vein/Unet/bad_samples.txt"
        '''
        if cl_flag == 'thin':
            self.clpath = os.path.join(dataset_path, 'cl_thin/')
        else:
            self.clpath = os.path.join(dataset_path, 'cl/')
        '''
        
        self.images_list = os.listdir(self.img_path)

        self.data_augmentation = data_augmentation
        
        self.transforms = Compose([
            RandomFlip_LR(prob=0.5),
            RandomFlip_UD(prob=0.5),
            # RandomRotate()
        ])

    def __len__(self):
        return len(self.images_list)

    def __getitem__(self, idx):
        image_filename = self.images_list[idx]
        try:
        
            # read image
            itk_image = sitk.ReadImage(self.img_path + image_filename)
            image = sitk.GetArrayFromImage(itk_image)
            
            # read mask image
            itk_mask = sitk.ReadImage(self.mask_path +image_filename)
            mask = sitk.GetArrayFromImage(itk_mask).astype(np.int8)
            
            # read HR image
            itk_hr_img = sitk.ReadImage(self.HR_img_path +image_filename)
            hr_img = sitk.GetArrayFromImage(itk_hr_img)
            
            # expand dims
            image = torch.FloatTensor(image).unsqueeze(0)
            mask = torch.FloatTensor(mask).unsqueeze(0)
            hr_img = torch.FloatTensor(hr_img).unsqueeze(0)
            
            if self.data_augmentation:
                image, mask, hr_img = self.transforms(image, mask, hr_img)
            #assert len(np.unique(mask))==2, "number of label > 2! check the input image and mask!"
            unique_vals = np.unique(mask.numpy())
            
            if not (0 in unique_vals and 1 in unique_vals):
                raise ValueError(f"Mask must contain both 0 and 1, got {unique_vals}")
                
            image = zcore_normalization(image, p995=255., p005=10.1,mean=76,std=75)
            hr_img = zcore_normalization(hr_img, p995=255., p005=10.1,mean=76,std=75)
            
            return image, mask, hr_img
        
        except Exception as e:
        
            with open(self.error_log_path, "a") as f:
                f.write(f"{image_filename} | Error: {str(e)}\n")
            print(f"Skipping bad sample: {image_filename}")
            
            return None  

if __name__ == "__main__":
    train_data = Dataloader_3D_1c(r"./data/Train/cut6/", True)
    for image, mask, fid in train_data:
        print(torch.max(image), torch.min(image))