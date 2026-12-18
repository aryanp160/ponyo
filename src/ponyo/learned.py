"""Optional causal CNN research model. Not used by the reference bitstream."""
from __future__ import annotations
import torch
from torch import nn

class CausalResidualModel(nn.Module):
    """Predict residual-symbol logits from left/up/upper-left pixel context."""
    def __init__(self,in_channels:int=12,hidden:int=64,classes:int=256)->None:
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(in_channels,hidden,3,padding=1),nn.GELU(),
                               nn.Conv2d(hidden,hidden,3,padding=1),nn.GELU(),
                               nn.Conv2d(hidden,classes,1))
    def forward(self,x:torch.Tensor)->torch.Tensor:
        return self.net(x)

def causal_context(image:torch.Tensor)->torch.Tensor:
    left=nn.functional.pad(image[:,:,:,:-1],(1,0,0,0))
    up=nn.functional.pad(image[:,:,:-1,:],(0,0,1,0))
    upper_left=nn.functional.pad(image[:,:,:-1,:-1],(1,0,1,0))
    return torch.cat((left,up,upper_left,image),dim=1)
