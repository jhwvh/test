# Dynamic Language Enhancement and Synergistic Cross-Modal Transformer Fusion Network
import os
import sys
import collections

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function

from .LESCTsubNets import Transformer, CrossTransformer, LanguageEnhancementEncoder ,BimG

from models.subNets.BertTextEncoder import BertTextEncoder

__all__ = ['LESCT']

class LESCT(nn.Module):
    def __init__(self, args):
        super(LESCT, self).__init__()
        # text subnets
        self.aligned = args.need_data_aligned
        self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)

        # the post_fusion layers
        self.post_fusion_dropout = nn.Dropout(p=args.post_fusion_dropout)
        self.post_fusion_layer_1 = nn.Linear(3*args.dle_dim, args.post_fusion_dim)
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1)

        # the classify layer for text
        self.post_text_dropout = nn.Dropout(p=args.post_text_dropout)
        self.post_text_layer_1 = nn.Linear(args.dle_dim, args.post_text_dim)
        self.post_text_layer_2 = nn.Linear(args.post_text_dim, args.post_text_dim)
        self.post_text_layer_3 = nn.Linear(args.post_text_dim, 1)

        # the classify layer for audio
        self.post_audio_dropout = nn.Dropout(p=args.post_audio_dropout)
        self.post_audio_layer_1 = nn.Linear(args.dle_dim, args.post_audio_dim)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim)
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        self.post_video_layer_1 = nn.Linear(args.dle_dim, args.post_video_dim)
        self.post_video_layer_2 = nn.Linear(args.post_video_dim, args.post_video_dim)
        self.post_video_layer_3 = nn.Linear(args.post_video_dim, 1)

        if args.datasetName == 'mosi':
            self.proj_l0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(5, 128)
            self.proj_v0 = nn.Linear(20, 128)
        elif args.datasetName == 'mosei':
            self.proj_l0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(74, 128)
            self.proj_v0 = nn.Linear(35, 128)
        elif args.datasetName == 'sims':
            self.proj_l0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(33, 128)
            self.proj_v0 = nn.Linear(709, 128)
        else:
            assert False, "DatasetName must be mosi, mosei, sims."

        self.DLE_a = LanguageEnhancementEncoder(dim=args.dle_dim, depth=args.dle_depth, heads=args.dle_heads, \
                                                dim_head=args.dle_dim_heads, dropout = args.dle_dropout)
        self.DLE_v = LanguageEnhancementEncoder(dim=args.dle_dim, depth=args.dle_depth, heads=args.dle_heads, \
                                                dim_head=args.dle_dim_heads, dropout = args.dle_dropout)

        self.text_encoder = Transformer(num_frames=args.num_frames, save_hidden=True, token_len=None, dim=args.Transformer_dim, \
                                        depth=args.dle_depth, heads=args.Transformer_heads, mlp_dim=args.Transformer_mlp_dim)
     
        self.BimG_VL = BimG(token=args.num_frames, channel=args.bg_d, hidden_size=args.bg_hs, depth=args.bg_depth)
        self.BimG_AL = BimG(token=args.num_frames, channel=args.bg_d, hidden_size=args.bg_hs, depth=args.bg_depth)
        self.BimG_AV = BimG(token=args.num_frames, channel=args.bg_d, hidden_size=args.bg_hs, depth=args.bg_depth)

        self.fusion_layer_v = CrossTransformer(source_num_frames=args.num_frames, tgt_num_frames=args.num_frames, \
                                                dim=args.ct_dim, depth=args.ct_depth, heads=args.ct_heads, mlp_dim=args.ct_mdim)
        self.fusion_layer_a = CrossTransformer(source_num_frames=args.num_frames, tgt_num_frames=args.num_frames, \
                                                dim=args.ct_dim, depth=args.ct_depth, heads=args.ct_heads, mlp_dim=args.ct_mdim)
        self.fusion_layer_l = CrossTransformer(source_num_frames=args.num_frames, tgt_num_frames=args.num_frames, \
                                                dim=args.ct_dim, depth=args.ct_depth, heads=args.ct_heads, mlp_dim=args.ct_mdim)

        self.yingshe_vl = nn.Conv1d(in_channels=args.conv1d_in, out_channels=args.conv1d_out, kernel_size=args.conv1d_kernel, bias=True)
        self.yingshe_al = nn.Conv1d(in_channels=args.conv1d_in, out_channels=args.conv1d_out, kernel_size=args.conv1d_kernel, bias=True)
        self.yingshe_av = nn.Conv1d(in_channels=args.conv1d_in, out_channels=args.conv1d_out, kernel_size=args.conv1d_kernel, bias=True)

        self.pool_text =  AttentivePool(dim=args.ct_dim, hidden=64)
        self.pool_audio = AttentivePool(dim=args.ct_dim, hidden=64)
        self.pool_video = AttentivePool(dim=args.ct_dim, hidden=64)
        self.pool_fusion = AttentivePool(dim=3*args.ct_dim, hidden=args.ct_dim)

    def forward(self, text, audio, video):
        audio, _ = audio
        video, _ = video

        text_mask = torch.any(text != 0, dim=-1)  
        text_lengths = torch.sum(text_mask, dim=1).int()  
        text = self.text_model(text)
        
        # language enhancement
        video = self.proj_v0(video)
        audio = self.proj_a0(audio)
        text = self.proj_l0(text)  

        h_a = audio
        h_v = video
        h_t_list = self.text_encoder(text)   
        h_a = self.DLE_a(h_t_list, audio, h_a)  
        h_v = self.DLE_v(h_t_list, video, h_v)  

        audio = h_a
        video = h_v
        text = h_t_list[-1]
        max_seq_len = max(text.shape[1], video.shape[1])
        if text.shape[1] < max_seq_len:
            text = F.pad(text, (0, 0, 0, max_seq_len - text.shape[1]))

        # synergistic fusion
        h_v_l = torch.cat([text, video], dim=-1) 
        h_a_l = torch.cat([audio, text], dim=-1) 
        h_a_v = torch.cat([audio, video], dim=-1)

        h_v_l = self.BimG_VL(h_v_l.transpose(1, 2)) 
        h_a_l = self.BimG_AL(h_a_l.transpose(1, 2))
        h_a_v = self.BimG_AV(h_a_v.transpose(1, 2))

        h_v_l = self.yingshe_vl(h_v_l).transpose(1, 2)
        h_a_l = self.yingshe_al(h_a_l).transpose(1, 2)
        h_a_v = self.yingshe_av(h_a_v).transpose(1, 2)

        v = self.fusion_layer_v(h_a_l, video) 
        a = self.fusion_layer_a(h_v_l, audio)
        t = self.fusion_layer_l(h_a_v, text)

        fusion_h = torch.cat([t, a, v], dim=-1)  

        text, _ = self.pool_text(text, text_lengths)   
        audio, _ = self.pool_audio(audio, text_lengths)
        video, _ = self.pool_video(video, text_lengths)
        fusion_h, _ = self.pool_fusion(fusion_h, text_lengths)  

        fusion_h = self.post_fusion_dropout(fusion_h)  
        fusion_h = F.relu(self.post_fusion_layer_1(fusion_h), inplace=False)  
        # # text
        text_h = self.post_text_dropout(text)
        text_h = F.relu(self.post_text_layer_1(text_h), inplace=False)
        # audio
        audio_h = self.post_audio_dropout(audio)
        audio_h = F.relu(self.post_audio_layer_1(audio_h), inplace=False)
        # vision
        video_h = self.post_video_dropout(video)
        video_h = F.relu(self.post_video_layer_1(video_h), inplace=False)

        # classifier-fusion
        x_f = F.relu(self.post_fusion_layer_2(fusion_h), inplace=False)
        output_fusion = self.post_fusion_layer_3(x_f)

        # classifier-text
        x_t = F.relu(self.post_text_layer_2(text_h), inplace=False)
        output_text = self.post_text_layer_3(x_t)

        # classifier-audio
        x_a = F.relu(self.post_audio_layer_2(audio_h), inplace=False)
        output_audio = self.post_audio_layer_3(x_a)

        # classifier-vision
        x_v = F.relu(self.post_video_layer_2(video_h), inplace=False)
        output_video = self.post_video_layer_3(x_v)

        res = {
            'M': output_fusion, 
            'T': output_text,
            'A': output_audio,
            'V': output_video,
            'Feature_t': text_h,
            'Feature_a': audio_h,
            'Feature_v': video_h,
            'Feature_f': fusion_h,
        }
        return res

def make_mask(lengths, max_len=None, device=None):
    if device is None:
        device = lengths.device if isinstance(lengths, torch.Tensor) else torch.device('cpu')
    if not isinstance(lengths, torch.Tensor):
        lengths = torch.tensor(lengths, device=device)
    B = lengths.size(0)
    if max_len is None:
        max_len = int(lengths.max().item())
    arange = torch.arange(max_len, device=device).unsqueeze(0).expand(B, -1) 
    mask = arange < lengths.unsqueeze(1)  
    return mask  

def masked_mean(x, lengths):
    mask = make_mask(lengths, max_len=x.size(1), device=x.device).unsqueeze(-1)  
    x_masked = x * mask  
    sum_x = x_masked.sum(dim=1) 
    denom = lengths.clamp(min=1).unsqueeze(1).to(x.device)
    return sum_x / denom 

def masked_max(x, lengths):
    mask = make_mask(lengths, max_len=x.size(1), device=x.device)  
    neg_inf = -1e9
    mask_f = mask.unsqueeze(-1).to(x.device)
    x_masked = x.clone()
    x_masked[~mask_f.expand_as(x_masked)] = neg_inf
    return x_masked.max(dim=1).values  

def stat_pool(x, lengths):
    mean = masked_mean(x, lengths)
    mask = make_mask(lengths, max_len=x.size(1), device=x.device).unsqueeze(-1)
    x_masked = x * mask
    denom = lengths.clamp(min=1).unsqueeze(1).to(x.device)
    mean_expand = mean.unsqueeze(1).expand_as(x)  
    sq_mean = (x_masked ** 2).sum(dim=1) / denom
    var = (sq_mean - mean**2).clamp(min=1e-6)
    std = torch.sqrt(var)
    return torch.cat([mean, std], dim=-1)  

class AttentivePool(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.w = nn.Linear(dim, hidden)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x, lengths):
        B, T, D = x.size()
        mask = make_mask(lengths, max_len=T, device=x.device)  
        h = torch.tanh(self.w(x))  
        scores = self.v(h).squeeze(-1)  
        neg_inf = -1e9
        scores = scores.masked_fill(~mask, neg_inf)
        alpha = torch.softmax(scores, dim=1) 
        out = (alpha.unsqueeze(-1) * x).sum(dim=1)  
        return out, alpha  

class GatedAttentivePool(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.w = nn.Linear(dim, hidden)
        self.v = nn.Linear(hidden, 1)
        self.gate = nn.Linear(dim, hidden)

    def forward(self, x, lengths):
        mask = make_mask(lengths, max_len=x.size(1), device=x.device)
        h = torch.tanh(self.w(x))  
        scores = self.v(h).squeeze(-1)
        gate = torch.sigmoid(self.gate(x)).mean(dim=-1)  
        scores = scores * gate
        scores = scores.masked_fill(~mask, -1e9)
        alpha = torch.softmax(scores, dim=1)
        out = (alpha.unsqueeze(-1) * x).sum(dim=1)
        return out, alpha
