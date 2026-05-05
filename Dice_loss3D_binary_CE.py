import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.loss import _WeightedLoss, _Loss
import numpy as np
import nibabel as nib
from skimage.morphology import skeletonize, skeletonize_3d
from scipy.ndimage import distance_transform_edt

class Dice(torch.nn.Module):
    """
    input: N,1,W,H,C
    """
    def __init__(self, smooth=1, weight=None, size_average=True):
        super(Dice, self).__init__()
        self.smooth = smooth
        self.weights = 0.25

    def forward(self, predict, target):
        predict_m = predict
        target_m = target
     
        dice_sum = 0

        for i in range(predict_m.shape[1]):
            predict_m_i = predict_m[:,i,...].contiguous().view(predict_m.shape[0], -1)
            target_m = target_m.contiguous().view(target_m.shape[0], -1)

            inputs = predict_m_i.contiguous().view(predict_m_i.shape[0],-1)
            targets = target_m.contiguous().view(target_m.shape[0],-1)
            intersection = 2 * torch.sum(torch.mul(inputs, targets), dim=1) + self.smooth
            den = torch.sum(inputs, dim=1) + torch.sum(targets, dim=1) + self.smooth
            dice = (intersection/den).mean()
            dice_sum += dice * self.weights

        return dice_sum

class Dice_bce(nn.Module):
    def __init__(self):
        super().__init__()

        self.bce_loss = nn.BCELoss()
        self.bce_weight = 1.0

    def forward(self, pred, target):

        smooth = 1

        dice = 0.
        # dice系数的定义
        for i in range(pred.size(1)):
            dice += 2 * (pred[:,i] * target[:,i]).sum(dim=1).sum(dim=1).sum(dim=1) / (pred[:,i].pow(2).sum(dim=1).sum(dim=1).sum(dim=1) +
                                                target[:,i].pow(2).sum(dim=1).sum(dim=1).sum(dim=1) + smooth)

        dice = dice / pred.size(1)
        score = torch.clamp((1 - dice).mean(), 0, 1) + self.bce_loss(pred, target) * self.bce_weight

        # 返回的是dice距离 +　二值化交叉熵损失
        return score
        
class DiceLoss_n(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, pred, target):

        # pred = pred.squeeze(dim=1)

        smooth = 1

        dice = 0.
        # dice系数的定义
        for i in range(pred.size(1)):
            dice += 2 * (pred[:,i] * target[:,i]).sum(dim=1).sum(dim=1).sum(dim=1) / (pred[:,i].pow(2).sum(dim=1).sum(dim=1).sum(dim=1) +
                                                target[:,i].pow(2).sum(dim=1).sum(dim=1).sum(dim=1) + smooth)
        # 返回的是dice距离
        dice = dice / pred.size(1)
        return torch.clamp((1 - dice).mean(), 0, 1)
        
class Dice_BCE_CL_3D(_Loss):
    def __init__(self, smooth=1, p=2, weights=None, reduction='mean'):
        super(Dice_BCE_CL_3D, self).__init__()
        self.smooth = smooth
        self.p = p
        self.reduction = reduction
        self.weights = 0.25
        self.dice_loss = DiceLoss()
        self.branch_loss =Central_line_loss()
   
        #assert weights!=None, "set weights for multi-output"

    def forward(self, predict, target,cl):
        predict_m = predict
        target_m = target
        target_cl = cl
     
        #assert predict_m.shape[0] == target_m.shape[0], "predict & target batch size don't match"
        out_loss_m = 0
        out_loss_bd = 0

        #print("shape of predict_m.shape[1] is:", predict_m.shape[1])
        for i in range(predict_m.shape[1]):
            #print("shape of predict_m_i is:", predict_m[:,i,...].shape)
            #print("shape of target_m is:", target_m.shape)
            predict_m_i = predict_m[:,i,...].contiguous().view(predict_m.shape[0], -1)
            target_m = target_m.contiguous().view(target_m.shape[0], -1)
            target_c = target_cl.contiguous().view(target_cl.shape[0], -1)

            dice_m = self.dice_loss(predict_m_i, target_m)
            #print("Dice is:", dice_m)
            BCE_m = F.binary_cross_entropy(predict_m_i, target_m, reduction='mean')
            #print("BCE is:", BCE_m)
            loss_m = BCE_m + dice_m 
            out_loss_m += loss_m * self.weights
            
            loss_bd = self.branch_loss(predict_m_i, target_c)
            #print("BD is:", loss_bd)
            out_loss_bd += loss_bd * self.weights
            
         

            
        out_loss = out_loss_m +  out_loss_bd
        #print("Dice_BCE_CL_3D loss:", out_loss_m)
      
        return out_loss

class Attention(torch.nn.Module):
    def __init__(self, smooth=1, p=2, weights=None, reduction='mean'):
        super(Attention, self).__init__()
        self.smooth = smooth
        self.p = p
        self.reduction = reduction
        self.weights = 0.25


    def forward(self, pred_hr, hr_img_batch, att):
        att_m = att
     
        #assert predict_m.shape[0] == target_m.shape[0], "predict & target batch size don't match"
        out_loss_att = 0

        #print("shape of predict_m.shape[1] is:", predict_m.shape[1])
        for i in range(att_m.shape[1]):
 
            att_m_i = att_m[:,i,...].contiguous().view(att_m.shape[0], -1)
            pred_hr = pred_hr.contiguous().view(pred_hr.shape[0], -1)
            hr_img_batch = hr_img_batch.contiguous().view(hr_img_batch.shape[0], -1)
            mse_loss = (pred_hr - hr_img_batch) ** 2 
            weighted_mse = att_m_i * mse_loss

            out_loss_att += weighted_mse.mean() * self.weights
      
        return out_loss_att


class DiceLoss(torch.nn.Module):
    """
    input: N,1,W,H,C
    """
    def __init__(self, weight=None, size_average=True):
        super(DiceLoss, self).__init__()
        self.smooth = 1

    def forward(self, inputs, targets):
        inputs = inputs.contiguous().view(inputs.shape[0],-1)
        targets = targets.contiguous().view(targets.shape[0],-1)
        intersection = 2 * torch.sum(torch.mul(inputs, targets), dim=1) + self.smooth
        den = torch.sum(inputs, dim=1) + torch.sum(targets, dim=1) + self.smooth
        dice_loss = 1 - intersection/den
        return dice_loss.mean()


class Branch_loss(torch.nn.Module):
    """
    input: airway prediction
    target: airway centerline gt
    """
    def __init__(self):
        super(Branch_loss, self).__init__()
        self.smooth = 1
    def forward(self, inputs, targets):
        inputs = inputs.contiguous().view(inputs.shape[0], -1)
        targets = targets.contiguous().view(targets.shape[0], -1)
        intersection = torch.sum(torch.mul(inputs, targets), dim=1) + self.smooth
        den = torch.sum(targets, dim=1) + self.smooth
        branch_loss = 1 - intersection / den
        print("Branch:",branch_loss.mean())
        return branch_loss.mean()


class Central_line_loss(torch.nn.Module):
    """
    input: airway prediction
    target: airway centerline gt
    """
    def __init__(self):
        super(Central_line_loss, self).__init__()
        self.smooth = 1
     
    def forward(self, inputs, targets):

        
        targets = targets.contiguous().view(targets.shape[0], -1)
        inputs = inputs.contiguous().view(inputs.shape[0], -1)
        
        intersection = torch.sum(torch.mul(inputs, targets), dim=1) + self.smooth
        den = torch.sum(targets, dim=1) + self.smooth
        branch_loss = 1 - intersection / den
        #print("Branch:",branch_loss.mean())
        return branch_loss.mean()

    

def erosion(image):
    
    bin_image = image.detach().cpu().squeeze()
    
    #bin_image=bin_image.get_fdata()

    new_bin_image=skeletonize_3d(bin_image)
    bin_image = np.array(bin_image)

    new_bin_image[new_bin_image==1]=255
    temp_arr=new_bin_image + bin_image
    temp_arr[temp_arr==1]=0
    temp_arr[temp_arr==256]=1
    new_bin_image=temp_arr
    
    new_bin_image = torch.FloatTensor(new_bin_image).unsqueeze(0).unsqueeze(0)

    
    return new_bin_image
        
class general_union_loss(torch.nn.Module):

    def __init__(self):
        super(general_union_loss,self).__init__()
     
    def forward(self, predict, target, dist):
        '''
        pred = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)
        cl = cl.contiguous().view(cl.shape[0], -1)

        ones_tensor = torch.ones_like(cl)
        distance_map_np = distance_transform_edt(ones_tensor.cpu().numpy() - cl.cpu().numpy())
        distance_map = torch.tensor(distance_map_np, device=cl.device)
        
        binary_prediction = torch.sigmoid(pred) > 0.5
        dist = distance_map * binary_prediction
        '''
        #print("The shape of target is:", target.shape)
        #print("The shape of dist is:", dist.shape)
        weight = dist*target + (1-target)
        
        #when weight = 1, this loss becomes Root Tversky loss
        smooth = 1.0
        alpha = 0.1 #alpha=0.1 in stage1 and 0.2 in stage2
        beta = 1 - alpha
        sigma1 = 0.0001
        sigma2 = 0.0001
        weight_i = target*sigma1 + (1-target)*sigma2
        intersection = (weight*((predict+weight_i)**0.7)*target).sum()
        intersection2 = (weight*(alpha*predict + beta*target)).sum()
        out = 1-(intersection + smooth)/(intersection2 + smooth)
        
        return out
    
        

class JCAM_loss(torch.nn.Module):
    def __init__(self):
        super(JCAM_loss,self).__init__()
    
    def jaccard_loss(self, predict, target):
        intersection = torch.sum(predict * target)
        union = torch.sum(predict) + torch.sum(target) - intersection
        jaccard_loss = 1 - (intersection / union)
        return jaccard_loss
    
    def accumulation_mapping_loss(self, predict, target):
        predicted_cumsum = torch.cumsum(predict, dim=1)
        target_cumsum = torch.cumsum(target, dim=1)
    
        loss = F.mse_loss(predicted_cumsum, target_cumsum)
        normalized_loss = torch.sigmoid(loss)
        return normalized_loss
    def forward(self, predict, target):
    
        out_loss_m = 0
        out_acc = 0
        predict_m = predict
        target_m = target
        
        for i in range(predict_m.shape[1]):
            predict_m_i = predict_m[:,i,...].contiguous().view(predict_m.shape[0], -1)
            target_m = target_m.contiguous().view(target_m.shape[0], -1)

            jaccard_m = self.jaccard_loss(predict_m_i, target_m)
            #accumulation_m = self.accumulation_mapping_loss(predict_m_i, target_m)
            
            loss_m = jaccard_m
            #out_acc += accumulation_m
            out_loss_m += loss_m 
         
        out_loss = out_loss_m
        #print("accumulation_m is:", out_loss)
        return out_loss
         
    

