# Dynamic Language Enhancement and Synergistic Cross-Modal Transformer Fusion Network
import os
import sys
import collections

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import Function
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

from .LESCTsubNets import Transformer, CrossTransformer, LanguageEnhancementEncoder, BimG, AuViSubNet

from models.subNets.BertTextEncoder import BertTextEncoder

__all__ = ['LESCT']

class LESCT(nn.Module):
    def __init__(self, args):
        super(LESCT, self).__init__()
        # text subnets
        self.aligned = args.need_data_aligned
        self.text_model = BertTextEncoder(language=args.language, use_finetune=args.use_finetune)

        # audio-vision subnets
        audio_in, video_in = args.feature_dims[1:]
        self.audio_model = AuViSubNet(audio_in, args.a_lstm_hidden_size, args.audio_out, \
                            num_layers=args.a_lstm_layers, dropout=args.a_lstm_dropout)
        self.video_model = AuViSubNet(video_in, args.v_lstm_hidden_size, args.video_out, \
                            num_layers=args.v_lstm_layers, dropout=args.v_lstm_dropout)

        # the post_fusion layers
        self.post_fusion_dropout = nn.Dropout(p=args.post_fusion_dropout)
        # self.post_fusion_layer_1 = nn.Linear(args.text_out + args.video_out + args.audio_out, args.post_fusion_dim)
        self.post_fusion_layer_1 = nn.Linear(3*args.dle_dim, args.post_fusion_dim)
        self.post_fusion_layer_2 = nn.Linear(args.post_fusion_dim, args.post_fusion_dim)
        self.post_fusion_layer_3 = nn.Linear(args.post_fusion_dim, 1)

        # the classify layer for text
        self.post_text_dropout = nn.Dropout(p=args.post_text_dropout)
        # self.post_text_layer_1 = nn.Linear(args.text_out, args.post_text_dim)
        self.post_text_layer_1 = nn.Linear(args.dle_dim, args.post_text_dim)
        self.post_text_layer_2 = nn.Linear(args.post_text_dim, args.post_text_dim)
        self.post_text_layer_3 = nn.Linear(args.post_text_dim, 1)

        # the classify layer for audio
        self.post_audio_dropout = nn.Dropout(p=args.post_audio_dropout)
        # self.post_audio_layer_1 = nn.Linear(args.audio_out, args.post_audio_dim)
        self.post_audio_layer_1 = nn.Linear(args.dle_dim, args.post_audio_dim)
        self.post_audio_layer_2 = nn.Linear(args.post_audio_dim, args.post_audio_dim)
        self.post_audio_layer_3 = nn.Linear(args.post_audio_dim, 1)

        # the classify layer for video
        self.post_video_dropout = nn.Dropout(p=args.post_video_dropout)
        # self.post_video_layer_1 = nn.Linear(args.video_out, args.post_video_dim)
        self.post_video_layer_1 = nn.Linear(args.dle_dim, args.post_video_dim)
        self.post_video_layer_2 = nn.Linear(args.post_video_dim, args.post_video_dim)
        self.post_video_layer_3 = nn.Linear(args.post_video_dim, 1)

        if args.datasetName == 'mosi':
            self.proj_l0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(16, 128)
            self.proj_v0 = nn.Linear(32, 128)
        elif args.datasetName == 'mosei':
            self.proj_l0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(16, 128)
            self.proj_v0 = nn.Linear(32, 128)
        elif args.datasetName == 'sims':
            self.proj_l0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(16, 128)
            self.proj_v0 = nn.Linear(32, 128)
        elif args.datasetName == 'simsv2':
            self.proj_l0 = nn.Linear(768, 128)
            self.proj_a0 = nn.Linear(25, 128)
            self.proj_v0 = nn.Linear(177, 128)
        else:
            assert False, "DatasetName must be mosi, mosei, sims or simsv2."

        self.DLE_a = LanguageEnhancementEncoder(dim=args.dle_dim, depth=args.dle_depth, heads=args.dle_heads, \
                                                dim_head=args.dle_dim_heads, dropout = args.dle_dropout)
        self.DLE_v = LanguageEnhancementEncoder(dim=args.dle_dim, depth=args.dle_depth, heads=args.dle_heads, \
                                                dim_head=args.dle_dim_heads, dropout = args.dle_dropout)

        self.text_encoder = Transformer(save_hidden=True, dim=args.Transformer_dim, depth=args.Transformer_depth, \
                                         heads=args.Transformer_heads, mlp_dim=args.Transformer_mlp_dim)

        self.BimG_VL = BimG(d_model=args.bg_d, hidden_size=args.bg_hs, depth=args.bg_depth)
        self.BimG_AL = BimG(d_model=args.bg_d, hidden_size=args.bg_hs, depth=args.bg_depth)
        self.BimG_AV = BimG(d_model=args.bg_d, hidden_size=args.bg_hs, depth=args.bg_depth)

        self.fusion_layer_v = CrossTransformer(dim=args.ct_dim, depth=args.ct_depth, heads=args.ct_heads, mlp_dim=args.ct_mdim)
        self.fusion_layer_a = CrossTransformer(dim=args.ct_dim, depth=args.ct_depth, heads=args.ct_heads, mlp_dim=args.ct_mdim)
        self.fusion_layer_l = CrossTransformer(dim=args.ct_dim, depth=args.ct_depth, heads=args.ct_heads, mlp_dim=args.ct_mdim)

        self.yingshe_vl = nn.Conv1d(in_channels=args.conv1d_in, out_channels=args.conv1d_out, kernel_size=args.conv1d_kernel, bias=True)
        self.yingshe_al = nn.Conv1d(in_channels=args.conv1d_in, out_channels=args.conv1d_out, kernel_size=args.conv1d_kernel, bias=True)
        self.yingshe_av = nn.Conv1d(in_channels=args.conv1d_in, out_channels=args.conv1d_out, kernel_size=args.conv1d_kernel, bias=True)

    def forward(self, text, audio, video):
        audio, audio_lengths = audio
        video, video_lengths = video

        mask_len = torch.sum(text[:,1,:], dim=1, keepdim=True)
        text_lengths = mask_len.squeeze().int().detach().cpu()
        text = self.text_model(text)[:,0,:]
        # print("text:", text.shape) #32, 768

        if self.aligned:
            audio = self.audio_model(audio, text_lengths)
            video = self.video_model(video, text_lengths)
        else:
            # print("audio前:", audio.shape) # 32, 400, 33
            # print("video前:", video.shape) # 32，55，709
            audio = self.audio_model(audio, audio_lengths)
            video = self.video_model(video, video_lengths)
            # print("audio后:", audio.shape) # 32, 16
            # print("video后:", video.shape) # 32，32
        
        # language enhancement
        video = self.proj_v0(video) 
        audio = self.proj_a0(audio) 
        text = self.proj_l0(text)   

        h_hyper_a = audio
        h_hyper_v = video
        h_t_list = self.text_encoder(text)   
        h_hyper_a = self.DLE_a(h_t_list, audio, h_hyper_a)  # 用文本增强语音
        h_hyper_v = self.DLE_v(h_t_list, video, h_hyper_v)  # 用文本增强视觉

        audio = h_hyper_a
        video = h_hyper_v
        text = h_t_list[-1]

        # synergistic fusion
        h_v_l = torch.cat([text, video], dim=-1) # 128，256
        h_a_l = torch.cat([audio, text], dim=-1) # 128，256
        h_a_v = torch.cat([audio, video], dim=-1) # 128，256

        h_v_l = self.BimG_VL(h_v_l) #256
        h_a_l = self.BimG_VL(h_a_l)
        h_a_v = self.BimG_VL(h_a_v)

        h_v_l = self.yingshe_vl(h_v_l.unsqueeze(-1)).squeeze(-1)  #128
        h_a_l = self.yingshe_al(h_a_l.unsqueeze(-1)).squeeze(-1)
        h_a_v = self.yingshe_av(h_a_v.unsqueeze(-1)).squeeze(-1)

        v = self.fusion_layer_v(h_a_l, video) #128
        a = self.fusion_layer_a(h_v_l, audio)
        t = self.fusion_layer_l(h_a_v, text)

        fusion_h = torch.cat([t, a, v], dim=-1)  # 128，384
        fusion_h = self.post_fusion_dropout(fusion_h)   # 128，384
        fusion_h = F.relu(self.post_fusion_layer_1(fusion_h), inplace=False)  # 128，128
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
