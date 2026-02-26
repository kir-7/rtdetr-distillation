import torch
from torch import nn
import torch.nn.functional as F

import numpy as np
from typing import List, Optional, Dict, Any, Tuple
import math
import timm

def autopad(k, p=None, d=1):  # kernel, padding, dilation
    """Pad to 'same' shape outputs."""
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p

class Conv(nn.Module):
    def __init__(self, c_in, c_out, k=1, s=1, p=None, g=1, d=1, act=nn.SiLU):
        super().__init__()

        self.conv = nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=autopad(k, p, d), groups=g, dilation=d, bias=False)

        self.bn = nn.BatchNorm2d(c_out)
        self.act = act() if act is not None else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class DWConv(Conv):
    def __init__(self, c_in, c_out, k=1, s=1, d=1, act=nn.SiLU):
        super().__init__(c_in, c_out, k, s, g=math.gcd(c_in, c_out), d=d, act=act)

class LightConv(nn.Module):
    def __init__(self, c_in, c_out, k=1, act=nn.ReLU):

        super().__init__()
        self.conv1 = Conv(c_in, c_out, 1, act=None)
        self.conv2 = DWConv(c_out, c_out, k, act=act)

    def forward(self, x:torch.Tensor):
        return self.conv2(self.conv1(x))


class RepConv(nn.Module):
    def __init__(self, c_in, c_out, k=3, s=1, p=1, g=1, d=1, act=nn.SiLU):
        super().__init__()
        self.c_in, self.c_out, self.k = c_in, c_out, k

        self.act = act() if act is not None else nn.Identity()
        self.conv1 = Conv(c_in, c_out, k, s, p=p, g=g, act=None)
        self.conv2 = Conv(c_in, c_out, 1, s, p=(p-k // 2), g=g, act=None)

    def forward(self, x:torch.Tensor):
        if hasattr(self, "conv"):
            return self.act(self.conv(x))

        return self.act(self.conv1(x) + self.conv2(x))

    def get_equivalent_kernel_bias(self):

        kernel3x3, bias3x3 = self._fuse_bn_tensor(self.conv1)
        kernel1x1, bias1x1 = self._fuse_bn_tensor(self.conv2)
        kernelid, biasid = self._fuse_bn_tensor(self.bn)
        return kernel3x3 + self._pad_1x1_to_3x3_tensor(kernel1x1) + kernelid, bias3x3 + bias1x1 + biasid

    @staticmethod
    def _pad_1x1_to_3x3_tensor(kernel1x1):
        if kernel1x1 is None:
            return 0
        else:
            return F.pad(kernel1x1, [1, 1, 1, 1])

    def _fuse_bn_tensor(self, branch):
        if branch is None:
            return 0, 0
        if isinstance(branch, Conv):
            kernel = branch.conv.weight
            running_mean = branch.bn.running_mean
            running_var = branch.bn.running_var
            gamma = branch.bn.weight
            beta = branch.bn.bias
            eps = branch.bn.eps
        elif isinstance(branch, nn.BatchNorm2d):
            if not hasattr(self, "id_tensor"):
                input_dim = self.c1 // self.g
                kernel_value = np.zeros((self.c1, input_dim, 3, 3), dtype=np.float32)
                for i in range(self.c1):
                    kernel_value[i, i % input_dim, 1, 1] = 1
                self.id_tensor = torch.from_numpy(kernel_value).to(branch.weight.device)
            kernel = self.id_tensor
            running_mean = branch.running_mean
            running_var = branch.running_var
            gamma = branch.weight
            beta = branch.bias
            eps = branch.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def fuse_convs(self):
        if hasattr(self, "conv"):
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv = nn.Conv2d(
            in_channels=self.conv1.conv.in_channels,
            out_channels=self.conv1.conv.out_channels,
            kernel_size=self.conv1.conv.kernel_size,
            stride=self.conv1.conv.stride,
            padding=self.conv1.conv.padding,
            dilation=self.conv1.conv.dilation,
            groups=self.conv1.conv.groups,
            bias=True,
        ).requires_grad_(False)
        self.conv.weight.data = kernel
        self.conv.bias.data = bias
        for para in self.parameters():
            para.detach_()
        self.__delattr__("conv1")
        self.__delattr__("conv2")
        if hasattr(self, "nm"):
            self.__delattr__("nm")
        if hasattr(self, "id_tensor"):
            self.__delattr__("id_tensor")

class RepC3(nn.Module):
    def __init__(self, c_in, c_out, n:int=3, e:float=1.0):
        super().__init__()
        c_ = int(c_out * e)
        self.c1 = Conv(c_in, c_, 1, 1)
        self.c2 = Conv(c_in, c_, 1, 1)
        self.layers = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.c3 = Conv(c_, c_out, 1, 1) if c_ != c_out else nn.Identity()

    def forward(self, x:torch.Tensor):
        return self.c3(self.layers(self.c1(x)) + self.c2(x))


class StemBlock(nn.Module):
    def __init__(self, c_in : int, cm : int, c_out : int):

        super().__init__()
        self.stem1 = Conv(c_in, cm, 3, 2, act=nn.ReLU)
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU)
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU)
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU)
        self.stem4 = Conv(cm, c_out, 1, 1, act=nn.ReLU)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x:torch.Tensor):
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)

        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x

class HGBlock(nn.Module):
    def __init__(self, c_in, cm, c_out, k=3, n=6, light_conv:bool=False, shortcut:bool=False, act:nn.Module=nn.ReLU):
        super().__init__()

        block = LightConv if light_conv else Conv
        self.blocks = nn.ModuleList([block(c_in if i == 0 else cm, cm, k=k, act=act) for i in range(n)])
        self.squeeze = Conv(c_in + n*cm, c_out //2, 1, 1, act=act)
        self.excitation = Conv(c_out//2, c_out, 1, 1, act=act)
        self.add = shortcut and c_in == c_out

    def forward(self, x:torch.Tensor):
        out = [x]

        for block in self.blocks: out.append(block(out[-1]))

        out = self.excitation(self.squeeze(torch.cat(out, 1)))
        return out + x if self.add else out

class HGStage(nn.Module):
    def __init__(self, c_in, cm, c_out, n_blocks, n_layers:int=6, kernel_size:int=3, downsample:bool=False, light_conv:bool=True):
        super().__init__()

        self.downsample = downsample
        if downsample: self.downsample = Conv(c_in, c_in, 3, 2, g=c_in, act=None)

        self.blocks = nn.Sequential(*[HGBlock(c_in if i == 0 else c_out, cm, c_out, k=kernel_size, n=n_layers, light_conv=light_conv, shortcut=False if i == 0 else True) for i in range(n_blocks)])

    def forward(self, x:torch.Tensor):
        if self.downsample:
            x = self.downsample(x)
        x = self.blocks(x)
        return x

class Backbone(nn.Module):
    def __init__(self, stem_channels : list, stage_config:dict):
        super().__init__()

        self.return_idx = [1, 2, 3]
        self.stem_channels = stem_channels
        self.stage_config = stage_config

        self._out_strides = [4, 8, 16, 32]
        self._out_channels = [stage_config[k][2] for k in stage_config]

        # stem
        self.stem = StemBlock(stem_channels[0], stem_channels[1], stem_channels[2])

        self.stages = nn.ModuleList()

        for c_in, cm, c_out, n_blocks, downsample, light_conv, kernel_size, n_layers in stage_config.values():
            self.stages.append(HGStage(c_in, cm, c_out, n_blocks, n_layers, kernel_size, downsample, light_conv))

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def forward(self, x:torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        outs : List[torch.Tensor] = []

        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i in self.return_idx:  outs.append(x)

        return outs



class PretrainedHGNet(nn.Module):
    def __init__(self, name:str='hgnet_tiny'):
        super().__init__()
        self.backbone = timm.create_model(name, pretrained=True)

    def forward(self, x):
        x = self.backbone.stem(x)
        feats = [x]
        for stage in self.backbone.stages: feats.append(stage(feats[-1]))
        return feats[2:]
