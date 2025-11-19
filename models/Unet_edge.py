from torch import nn
import torch
from torch.nn import functional as F


class Conv_Block(nn.Module):   #卷积
    def __init__(self, in_channel, out_channel):
        super(Conv_Block, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 3, 1, 1, padding_mode='reflect', 
                      bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Dropout2d(0.3),
            nn.LeakyReLU(),
            nn.Conv2d(out_channel, out_channel, 3, 1, 1, padding_mode='reflect', 
                      bias=False),
            nn.BatchNorm2d(out_channel),
            nn.Dropout2d(0.3),
            nn.LeakyReLU()
            )
        
    def forward(self, x):
        return self.layer(x)
    
    
class DownSample(nn.Module):    #下采样
    def __init__(self, channel):
        super(DownSample, self).__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(channel, channel,3,2,1,padding_mode='reflect',
                      bias=False),
            nn.BatchNorm2d(channel),
            nn.LeakyReLU()
            
            )
        
    def forward(self,x):
        return self.layer(x)
    
    
class UpSample(nn.Module):   #上采样（最邻近插值法）
    def __init__(self, channel):
        super(UpSample, self).__init__()
        self.layer = nn.Conv2d(channel, channel//2,1,1)
        
    def forward(self,x, feature_map):
        up = F.interpolate(x, scale_factor=2, mode='nearest')
        out = self.layer(up)
        return torch.cat((out,feature_map),dim=1)
    
    
class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        self.Edgec1=Conv_Block(3,64)
        self.Edged1=DownSample(64)
        self.Edgec2=Conv_Block(64, 128)
        self.Edged2=DownSample(128)
        self.Edgec3=Conv_Block(128,256)
        self.Edged3=DownSample(256)
        self.Edgec4=Conv_Block(256,512)
        self.Edged4=DownSample(512)
        self.Edgec5=Conv_Block(512,1024)
        self.Edgeu1=UpSample(1024)
        self.Edgec6=Conv_Block(1024,512)
        self.Edgeu2=UpSample(512)
        self.Edgec7=Conv_Block(512,256)
        self.Edgeu3=UpSample(256)
        self.Edgec8=Conv_Block(256,128)
        self.Edgeu4=UpSample(128)
        self.Edgec9=Conv_Block(128,64)
        
        self.Edgeout = nn.Conv2d(64,1,3,1,1)
        self.EdgeTh = nn.Sigmoid()

       
        
    def forward(self,x):
        R1 = self.Edgec1(x)
        R2 = self.Edgec2(self.Edged1(R1))
        R3 = self.Edgec3(self.Edged2(R2))
        R4 = self.Edgec4(self.Edged3(R3))
        R5 = self.Edgec5(self.Edged4(R4))
        O1 = self.Edgec6(self.Edgeu1(R5,R4))
        O2 = self.Edgec7(self.Edgeu2(O1,R3))
        O3 = self.Edgec8(self.Edgeu3(O2,R2))
        O4 = self.Edgec9(self.Edgeu4(O3,R1))
        
        return self.EdgeTh(self.Edgeout(O4))
    
if __name__ == "__main__":
    x = torch.randn(2, 3, 256, 256)
    net  = UNet()
    print(net(x).shape)