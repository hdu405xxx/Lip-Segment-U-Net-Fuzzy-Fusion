import torch
import torchvision
from thop import profile
from models.dunet_fuzzy import DUNet

net = DUNet()
input1 = torch.rand(4,3,256,256)
input2 = torch.rand(4,1,256,256)
inputs = (input1,input2)

flops, params = profile(net, inputs=inputs)

print(f"FLOPs: {flops / 1e9:.2f} GFLOPs")
print(f"Params: {params / 1e6:.2f} M")