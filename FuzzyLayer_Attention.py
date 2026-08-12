import torch
import torch.nn as nn


class FuzzyLayer_AND(nn.Module):
    def __init__(self, input_channel, reduction_channel, fuzzynum):
        super(FuzzyLayer_AND, self).__init__()
        # n is the membership
        self.conv1 = nn.Conv3d(input_channel, reduction_channel, kernel_size=1)
        self.norm = nn.InstanceNorm3d(reduction_channel)
        self.act = nn.LeakyReLU(inplace=True)

        self.fuzzynum = fuzzynum
        self.channel = input_channel
        self.reduction_channel = reduction_channel
        self.mu = nn.Parameter(torch.randn((1, self.fuzzynum, self.reduction_channel,1,1,1)))
        self.sigma = nn.Parameter(torch.randn((1, self.fuzzynum, self.reduction_channel, 1,1,1)))


    def forward(self, x):
        f0 = self.conv1(x)
        f0 = self.act(self.norm(f0))
        fuzzy_and = torch.ones(f0.size(), dtype=torch.float).cuda()
        for i in range(self.fuzzynum):
            fuzzy = torch.square((f0 - self.mu[:,i,...]) / self.sigma[:,i,...])
            fuzzy_and += fuzzy
        fuzzy_and_ = torch.exp(-fuzzy_and)
        return fuzzy_and_


class FuzzyLayer_OR(nn.Module):
    def __init__(self, input_channel, reduction_channel, fuzzynum):
        super(FuzzyLayer_OR, self).__init__()
        # n is the membership
        self.conv1 = nn.Conv3d(input_channel, reduction_channel, kernel_size=1)
        self.norm = nn.InstanceNorm3d(reduction_channel)
        self.act = nn.LeakyReLU(inplace=True)

        self.fuzzynum = fuzzynum
        self.channel = input_channel
        self.reduction_channel = reduction_channel
        self.mu = nn.Parameter(torch.abs(torch.randn((1, self.fuzzynum, self.reduction_channel, 1, 1, 1))) + 1e-6)
        self.sigma = nn.Parameter(torch.abs(torch.randn((1, self.fuzzynum, self.reduction_channel, 1, 1, 1))) + 1e-6)
        self.df = nn.Parameter(torch.abs(torch.randn((1, self.fuzzynum, self.reduction_channel, 1, 1, 1))) + 1e-6)
        self.scale = torch.sqrt(torch.FloatTensor([reduction_channel])).cuda()
      

    def forward(self, x):
        f0 = self.conv1(x)
        f0 = self.act(self.norm(f0))
        
        fuzzy_or = torch.zeros(f0.size(), dtype=torch.float).cuda()
        fuzzy_min = torch.full_like(f0, float('inf')).cuda()
        #fuzzy_min = torch.ones_like(f0, dtype=torch.float)
        #fuzzy_min = torch.full(f0.size(), 1.0, dtype=torch.float, device=f0.device)
        '''
        if torch.isnan(f0).any():
            print("Input f0 contains NaN values.")
            f0 = torch.where(torch.isnan(f0), torch.tensor(0.0, device=f0.device), f0)
        if torch.isnan(self.mu).any():
            print("Input mu contains NaN values.")
            self.mu.data = torch.where(torch.isnan(self.mu), torch.tensor(0.0, device=self.mu.device), self.mu)
        if torch.isnan(self.sigma).any():
            print("Input sigma contains NaN values.")
            self.sigma.data = torch.where(torch.isnan(self.sigma), torch.tensor(0.0, device=self.sigma.device), self.sigma)
        if torch.isnan(self.df).any():
            print("Input df contains NaN values.")
            self.df.data = torch.where(torch.isnan(self.df), torch.tensor(0.0, device=self.df.device), self.df)
        '''
        for i in range(self.fuzzynum):
            #original OR
            
            fuzzy = torch.square((f0 - self.mu[:,i,...]) / self.sigma[:,i,...])
            fuzzy_or = torch.maximum(fuzzy, fuzzy_or)
            #fuzzy_or_= torch.exp(-fuzzy_or)
            #fuzzy_guass = torch.exp(-fuzzy_or)
            
            
            #T-distribution
            #fuzzy_t = (1 + (torch.square((f0 - self.mu[:,i,...]) / self.sigma[:,i,...]) / self.df[:,i,...])) ** (-(self.df[:,i,...] + 1) / 2)
            #fuzzy_t = torch.clamp(torch.pow(1 / (1 + torch.square((f0 - self.mu[:, i, ...]) / self.sigma[:, i, ...])), self.df[:, i, ...] / 2), min=0)

            
            #Triangular
            #fuzzy_left = torch.sigmoid((f0 - (self.mu[:,i,...] - self.sigma[:,i,...])) / self.sigma[:,i,...])
            #fuzzy_right = torch.sigmoid(-(f0 - (self.mu[:,i,...] + self.sigma[:,i,...])) / self.sigma[:,i,...])
            #fuzzy_triang = fuzzy_left * fuzzy_right
            
            
            #current_min = torch.minimum(fuzzy_t, fuzzy_triang)
            #fuzzy_min = torch.minimum(fuzzy_min, current_min)
            
            #fuzzy_min = torch.minimum(fuzzy_min, fuzzy_triang)
            

            #Cross Attention
            '''
            epsilon = 1e-6
            fuzzy_left = torch.relu((self.mu[:,i,...] - self.sigma[:,i,...] - f0) / (self.sigma[:,i,...] + epsilon))
            fuzzy_right = torch.relu((f0 - self.mu[:,i,...] + self.sigma[:,i,...]) / (self.sigma[:,i,...] + epsilon))
            fuzzy_triang = fuzzy_left * fuzzy_right
            fuzzy_triang = 1 / (fuzzy_triang + epsilon)
            
            batch_size, channels, depth, height, width = f0.shape
            chunk_size = channels
            spatial_size = depth * height * width
            query_flat = fuzzy_triang.view(batch_size, channels, spatial_size)  # [1, channel, 128*96*144]
            key_flat = fuzzy_t.view(batch_size, channels, spatial_size)
            
            #print("fuzzy_t:", fuzzy_t)
            weighted_fuzzy = torch.zeros_like(query_flat)
            weighted_fuzzy_t = torch.zeros_like(key_flat)
            for i in range(0, spatial_size, chunk_size):
                if i + chunk_size > spatial_size:
                    end_i = spatial_size
                    i = spatial_size -channels
                else:
                    end_i = min(i + chunk_size, spatial_size)
                query_chunk = query_flat[:, :, i:end_i]  # [batch_size, channels, chunk_size]
                key_chunk = key_flat[:, :, i:end_i]  # [batch_size, channels, chunk_size]
                
                #print("querk chunk:", query_chunk)
                #print("key chunk:", key_chunk)
                score_chunk = torch.matmul(query_chunk.transpose(1, 2), key_chunk) / self.scale  # [batch_size, chunk_size, chunk_size]
                #print("before softmax:",score_chunk)
        
                score_chunk = torch.softmax(score_chunk, dim=-1)
                #print("sfter softmax:", score_chunk)
              
                weighted_fuzzy_chunk = torch.matmul(score_chunk, query_chunk.transpose(1, 2))
                weighted_fuzzy[:, :, i:end_i] += weighted_fuzzy_chunk
                weighted_fuzzy_t_chunk = torch.matmul(score_chunk, key_chunk.transpose(1, 2))
                weighted_fuzzy_t[:, :, i:end_i] += weighted_fuzzy_t_chunk
                 
            weighted_fuzzy = weighted_fuzzy.view(batch_size, channels, depth, height, width) 
            weighted_fuzzy_t = weighted_fuzzy_t.view(batch_size, channels, depth, height, width) 
          
            fuzzy_or_ = torch.minimum(weighted_fuzzy, weighted_fuzzy_t)
            '''

        
        #current_min = torch.minimum(fuzzy_t, fuzzy_guass)
        #fuzzy_or_ = torch.minimum(fuzzy_triang, fuzzy_t) 
        #fuzzy_or_ = fuzzy_min
        fuzzy_or_= torch.exp(-fuzzy_or)
        #fuzzy_or_ = torch.minimum(fuzzy_t, fuzzy_triang)

        return fuzzy_or_

        



if __name__ == '__main__':
    use_gpu = True
    net = FuzzyLayer_OR(32, 32, 4)
    if use_gpu:
        net = net.cuda()
        inputs = torch.randn(2, 32, 64, 128, 128).cuda()
    else:
        inputs = torch.randn(2, 32, 64, 128, 128)

    output = net(inputs)
    print(output.shape)
