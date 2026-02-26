import torch
from torch import nn
import torch.nn.functional as F

from einops import rearrange

import numpy as np
from typing import List, Optional, Dict, Any, Tuple
import math
from layers import RepC3, RepConv, Conv

class AIFI(nn.Module):
    def __init__(self, c_in, cm:int=2048, num_heads:int=8, dropout:float=0.0, act:nn.Module=nn.GELU, normalize_before:bool=False):
        super().__init__()

        self.ma = nn.MultiheadAttention(c_in, num_heads, dropout, batch_first=True)

        #ffn model
        self.fc1 = nn.Linear(c_in, cm)
        self.fc2 = nn.Linear(cm, c_in)

        self.norm1 = nn.LayerNorm(c_in)
        self.norm2 = nn.LayerNorm(c_in)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = act() if act is not None else nn.Identity()
        self.norm_before = normalize_before

    @staticmethod
    def with_pos_embed(x:torch.Tensor, pos:Optional[torch.Tensor]=None):
        return x + pos if pos is not None else x

    def forward_pre(self, src:torch.Tensor, pos=None):

        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.ma(q, k, value=src2)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.fc2(self.dropout(self.act(self.fc1(src2))))

        return src + self.dropout2(src2)

    def forward_post(self, src:torch.Tensor, pos=None):


        q = k = self.with_pos_embed(src, pos)

        src2 = self.ma(q, k, value=src)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        src = src + self.dropout2(src2)

        return self.norm2(src)

    def forward(self, x:torch.Tensor):

        c, h, w = x.shape[1:]
        pos_emb = self.build_2d_sincos_pos_emb(w, h, c, device=x.device)
        # x : (B, C, H, W) -> (B, HW, C)

        if self.norm_before: x = self.forward_pre(rearrange(x, 'b c h w -> b (h w) c'), pos_emb)
        else: x = self.forward_post(rearrange(x, 'b c h w -> b (h w) c'), pos_emb)

        return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w).contiguous()

    @staticmethod
    def build_2d_sincos_pos_emb(w:int, h:int, embed_dim:int=256, temperature:float=10000.0, device='cpu'):

        assert embed_dim % 4 == 0, "Embed dimension must be divisible by 4 for 2D sin-cos position embedding"
        grid_w = torch.arange(w, dtype=torch.float32, device=device)
        grid_h = torch.arange(h, dtype=torch.float32, device=device)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32, device=device) / pos_dim
        omega = 1.0 / (temperature**omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.cat([torch.sin(out_w), torch.cos(out_w), torch.sin(out_h), torch.cos(out_h)], 1)[None]
    
class Encoder(nn.Module):
    def __init__(self, c_ins, hd, n_heads, dropout:float = 0.0, dim_ffn_aifi:int = 1024, repc3_depth_mult:float=1.0, repc3_expansion_mult:float=1.0, enc_act:nn.Module=nn.GELU, act:nn.Module=nn.SiLU):
        super().__init__()

        self.c_ins = c_ins
        self.hd = hd

        self.inp_projs = nn.ModuleList(Conv(c_in, hd, k=1, p=None, act=None) for c_in in c_ins)

        self.AIFI = AIFI(hd, dim_ffn_aifi, n_heads, dropout=dropout, act=enc_act)

        self.lateral_convs = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        for i in range(len(c_ins)-1, 0, -1):
            self.lateral_convs.append(Conv(hd, hd, 1, 1, act=act))
            self.fpn_blocks.append(RepC3(hd*2, hd, n=round(3*repc3_depth_mult), e=repc3_expansion_mult))

        for i in range(len(c_ins)-1):
            self.downsamples.append(Conv(hd, hd, 3, 2, act=act))
            self.upsamples.append(nn.Upsample(None, 2, 'nearest'))
            self.pan_blocks.append(RepC3(hd*2, hd, n=round(3*repc3_depth_mult), e=repc3_expansion_mult))

        # self.reset_parameters()

    def forward(self, xs : List[torch.Tensor]):
        '''
        follows: https://github.com/ultralytics/ultralytics/blob/a7910a9a077a5b052df60877b214ed3462884bcb/ultralytics/cfg/models/rt-detr/rtdetr-l.yaml

        hopefully it works

        xs is a list of feature maps from backbone starting from largest feature map
           ex: xs = [torch.Size([1, 512, 64, 64]),
                    torch.Size([1, 1024, 32, 32]),
                    torch.Size([1, 2048, 16, 16])]]

        This correctly implements Hybrid Encoder, but need re-structuring for better readability.

        '''

        assert len(xs) == len(self.c_ins)

        # convert input feature maps into same channels
        xs = [proj(x) for proj, x in zip(self.inp_projs, xs)]

        z_1 = self.lateral_convs[0](self.AIFI(xs[-1]))

        y = torch.cat([self.upsamples[0](z_1), xs[-2]], dim=1)

        z_2 = self.lateral_convs[1](self.fpn_blocks[0](y))


        y_1 = self.fpn_blocks[1](torch.cat([self.upsamples[1](z_2), xs[-3]], dim=1))


        y_2 = self.pan_blocks[0](torch.cat([self.downsamples[0](y_1), z_2], dim=1))

        y_3 = self.pan_blocks[1](torch.cat([self.downsamples[1](y_2), z_1], dim=1))

        return (y_1, y_2, y_3)
