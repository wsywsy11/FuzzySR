import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from FuzzyLayer_Attention import FuzzyLayer_OR
import time
from ptflops import get_model_complexity_info


class Encoder3D(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels, dropout=False, down_sample=False):
        super(Encoder3D, self).__init__()

        if down_sample:
            self.conv1 = nn.Conv3d(in_channels, middle_channels, kernel_size=3, padding=1, stride=2)
        else:
            self.conv1 = nn.Conv3d(in_channels, middle_channels, kernel_size=3, padding=1)
        #self.norm1 = nn.InstanceNorm3d(middle_channels)
        self.act1 = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv3d(middle_channels, out_channels, kernel_size=3, padding=1)
        #self.norm2 = nn.InstanceNorm3d(out_channels)
        self.act2 = nn.LeakyReLU(inplace=True)

        if dropout:
            assert 0 <= dropout <= 1, 'dropout must be between 0 and 1'
            self.drop = nn.Dropout3d(p=dropout)

    def forward(self, x):
        e0 = self.conv1(x)
        #e0 = self.norm1(e0)
        e0 = self.act1(e0)
        e1 = self.conv2(e0)
        #e1 = self.norm2(e1)
        e1 = self.act2(e1)
        #e1 = self.drop(e1)
        return e0, e1


class Center3D(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels, deconv_channels, Up_method, dropout=False):
        super(Center3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, middle_channels, kernel_size=3, padding=1, stride=2)
        self.norm1 = nn.InstanceNorm3d(middle_channels)
        self.act1 = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv3d(middle_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.InstanceNorm3d(out_channels)
        self.act2 = nn.LeakyReLU(inplace=True)
        if Up_method == 'ConvTrans':
            self.up = nn.ConvTranspose3d(out_channels, deconv_channels, kernel_size=2, stride=2,output_padding=(0, 0, 1))
        elif Up_method == 'Upsampling':
            self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        if dropout:
            assert 0 <= dropout <= 1, 'dropout must be between 0 and 1'
            self.drop = nn.Dropout3d(p=dropout)

    def forward(self, x):
        #print("The size of x is:", x.shape)
        c = self.conv1(x)
        c = self.norm1(c)
        c = self.act1(c)
        #print("The size of x1 is:", c.shape)
        c = self.conv2(c)
        c = self.norm2(c)
        c = self.act2(c)
        #print("The size of x2 is:", c.shape)
        #c = self.drop(c)
        c = self.up(c)
        #print("The size of c is:", c.shape)
        
        return c


class Decoder3D(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels, deconv_channels, Up_method, dropout=False):
        super(Decoder3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, middle_channels, kernel_size=3, padding=1, stride=1)
        self.norm1 = nn.InstanceNorm3d(middle_channels)
        self.act1 = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv3d(middle_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.InstanceNorm3d(out_channels)
        self.act2 = nn.LeakyReLU(inplace=True)
        if Up_method == 'ConvTrans':
            self.up = nn.ConvTranspose3d(out_channels, deconv_channels, kernel_size=2, stride=2)
        elif Up_method == 'Upsampling':
            self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)
        if dropout:
            assert 0 <= dropout <= 1, 'dropout must be between 0 and 1'
            self.drop = nn.Dropout3d(p=dropout)

    def forward(self, x):
        c = self.conv1(x)
        c = self.norm1(c)
        c = self.act1(c)
        c = self.conv2(c)
        c = self.norm2(c)
        c = self.act2(c)
        #c = self.drop(c)
        up = self.up(c)
        return c, up


class Output_Layer(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels, up_scale):
        super(Output_Layer, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, middle_channels, kernel_size=3, padding=1)
        self.norm1 = nn.InstanceNorm3d(middle_channels)
        self.act1 = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv3d(middle_channels, out_channels, kernel_size=1)
        self.out_act = nn.Sigmoid()
        self.up_sample = nn.Upsample(scale_factor=up_scale, mode='trilinear', align_corners=True)
        #self.up_to_hr = nn.Upsample(scale_factor=(1,1,2), mode='trilinear', align_corners=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.out_act(out)
        out = self.up_sample(out)
        #out = self.up_to_hr(out)
        return out


class Last_Layer(nn.Module):
    def __init__(self, channels):
        super(Last_Layer, self).__init__()
        self.conv1 = nn.Conv3d(channels[0], channels[1], kernel_size=3, padding=1)
        self.norm1 = nn.InstanceNorm3d(channels[1])
        self.act1 = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv3d(channels[1], channels[2], kernel_size=3, padding=1)
        self.norm2 = nn.InstanceNorm3d(channels[2])
        self.act2 = nn.LeakyReLU(inplace=True)
        self.conv3 = nn.Conv3d(channels[2], channels[3], kernel_size=1)
        self.out_act = nn.Sigmoid()
        #self.up_to_hr = nn.Upsample(scale_factor=(1,1,2), mode='trilinear', align_corners=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act1(out)
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.act2(out)
        out = self.conv3(out)
        out = self.out_act(out)
        #out = self.up_to_hr(out)
        return out
        
        

class FuzzyAttention_Layer(nn.Module):
    def __init__(self, filter_d, filter_e, filter_mix, fuzzy_num):
        super(FuzzyAttention_Layer, self).__init__()
        self.conv1 = nn.Conv3d(filter_d, filter_mix, kernel_size=1)
        self.norm1 = nn.InstanceNorm3d(filter_mix)
        self.act1 = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv3d(filter_e, filter_mix, kernel_size=1)
        self.norm2 = nn.InstanceNorm3d(filter_mix)
        self.act2 = nn.LeakyReLU(inplace=True)
        self.relu = nn.LeakyReLU(inplace=True)
        self.fuzzyattention = FuzzyLayer_OR(filter_mix,filter_mix,fuzzy_num)

    def forward(self, e, d):
        #print("************************Size of d and e is:",d.shape, e.shape)
        d1 = self.act1(self.norm1(self.conv1(d)))
        e1 = self.act2(self.norm2(self.conv2(e)))
        #print("************************Size of d1 and e1 is:",d1.shape, e1.shape)
        fusion = self.relu(d1+e1)
        fusion = self.fuzzyattention(fusion)
        out = e*fusion
        return out, fusion
        
        

class Fuzzy_3DUNet(nn.Module):
    # (16, 32, 64, 128, 256)
    def __init__(self, in_channel=1, n_classes=1, Up_method='Upsampling'):
        super(Fuzzy_3DUNet, self).__init__()
        self.in_channel = in_channel
        self.n_classes = n_classes
        # Plain CNN
        self.ec4 = Encoder3D(self.in_channel, 32, 32)     # 32, w, h
        self.ec5 = Encoder3D(32, 32, 32, down_sample=False)   # 64, w/2, h/2
        self.ec6 = Encoder3D(32, 32, 32, down_sample=False)  # 128, w/4, h/4

        #self.ec7 = Encoder3D(64, 32, 32, down_sample=False)
        self.ec8 = Encoder3D(32, 32, 32, down_sample=False)
        self.ec9 = Encoder3D(32, 32, self.in_channel, down_sample=False)
        
        self.att4 = FuzzyAttention_Layer(32, 32, 32, 1)
        self.att5 = FuzzyAttention_Layer(32, 32, 32, 1)
        #self.att4 = FuzzyAttention_Layer(64, 64, 64, 4)
        #self.att5 = FuzzyAttention_Layer(64, 64, 64, 4) 
        # Unet
        #self.ec0 = Encoder3D(self.in_channel, 16, 32)
        self.ec1 = Encoder3D(32, 64, 64, down_sample=True)   # 64, w/2, h/2
        self.ec2 = Encoder3D(64, 128, 128, down_sample=True)  # 128, w/4, h/4
        self.ec3 = Encoder3D(128, 256, 256, down_sample=True)  # 256, w/8, h/8
        self.c = Center3D(256,512,256, 256, Up_method)        # 256, w/8, h/8

        self.att0 = FuzzyAttention_Layer(256, 256, 256, 1)
        self.dc0 = Decoder3D(512, 128, 128, 128, Up_method)
        self.out0 = Output_Layer(128, 64, n_classes, up_scale=8)
        self.att0_out0 = Output_Layer(256, 128, self.n_classes, up_scale=8)

        self.att1 = FuzzyAttention_Layer(128, 128, 128, 1)
        self.dc1 = Decoder3D(256, 64, 64, 64, Up_method)
        self.out1 = Output_Layer(64, 32, n_classes, up_scale=4)
        self.att1_out1 = Output_Layer(128, 64, self.n_classes, up_scale=4)

        self.att2 = FuzzyAttention_Layer(64, 64, 64, 1)
        self.dc2 = Decoder3D(128, 32, 32, 32, Up_method)
        self.out2 = Output_Layer(32, 16, n_classes, up_scale=2)
        self.att2_out2 = Output_Layer(64, 32, self.n_classes, up_scale=2)

        self.att3 = FuzzyAttention_Layer(32, 32, 32, 1)
        self.out = Last_Layer([64, 32, 32, self.n_classes])
        self.att3_out3 = Last_Layer([32, 16, 16, self.n_classes])

    def forward(self, x):
    
        # Plain CNN Encoder
        e4_0, e4_1 = self.ec4(x)
        e5_0, e5_1 = self.ec5(e4_1)
        att4, fusion4 = self.att4(e5_1,e4_1)
        
        
        # Simul Decoder
        e6_0, e6_1 = self.ec6(e5_1)
        #att5, fusion5 = self.att5(e6_1,e5_1) #att4/ec_6
        #e7_0, e7_1 = self.ec7(e6_1)
        e8_0, e8_1 = self.ec8(e6_1)
        ###att5, fusion5 = self.att5(e8_1,e5_1)
        e9_0, e9_1 = self.ec9(e8_1)
  
        
        #print("att4 32######################################")  

        hr_simu = e9_1 + x
   
        # UNet
        #e0_0, e0_1 = self.ec0(hr_simu)
        e1_0, e1_1 = self.ec1(att4)
        e2_0, e2_1 = self.ec2(e1_1)
        e3_0, e3_1 = self.ec3(e2_1)

        center = self.c(e3_1)
        att0, fusion0 = self.att0(e3_1, center)
        #print("att0 256 ###########################################")
        att0_out0 = self.att0_out0(att0)
        cat0 = torch.cat((center,att0), 1)
        dc0, up0 = self.dc0(cat0)
        out0 = self.out0(dc0)

        att1, fusion1 = self.att1(e2_1, up0)
        #print("att1 128##################")
        att1_out1 = self.att1_out1(att1)
        cat1 = torch.cat((up0, att1), 1)
        dc1, up1 = self.dc1(cat1)
        out1 = self.out1(dc1)

        att2,fusion2 = self.att2(e1_1, up1)
        #print("att2 64 ###############")
        att2_out2 = self.att2_out2(att2)
        cat2 = torch.cat((up1, att2), 1)
        dc2, up2 = self.dc2(cat2)
        out2 = self.out2(dc2)

        att3, fusion3 = self.att3(att4, up2)
        #print("fusion3 shape is: #######################", fusion3.shape)
        att3_out3 = self.att3_out3(att3)
        cat3 = torch.cat((up2, att3), 1)
        out3 = self.out(cat3)

        pred = torch.cat((out0,out1,out2,out3), 1)
        att = torch.cat((att0_out0,att1_out1,att2_out2,att3_out3), 1)
        att = fusion3
        

        return hr_simu, att, pred


def get_model():
    net = Fuzzy_3DUNet()
    return net

if __name__ == '__main__':
    
    net = get_model()
    net = net.cuda()
    net.eval()
    inputs = torch.randn(1, 1, 128, 96, 64).cuda()
    start = time.time()
    with torch.no_grad():
        hr_simu, att, pred = net(inputs)
    end = time.time()
    inference_time = (end - start)
    
    macs, params = get_model_complexity_info(net, (1, 128, 96, 64), as_strings=True, print_per_layer_stat=False)
    print("MACS and Params are:", macs, params)
    print(pred.shape)
    print("Inference Time:", inference_time)
