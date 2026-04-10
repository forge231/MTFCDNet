import torch
from torch import nn
from layers.Dual_branch_Enc import Encoder
from layers.RevIN import RevIN
from layers.decomp import DECOMP

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in
        self.encoder = nn.ModuleList()#根据 self.n_fft 列表创建多个 Encoder，每个 encoder 使用不同 n_fft
        self.n_fft = configs.n_fft# configs.n_fft is a list of different n_fft values
        self.encoder_list = nn.ModuleList()
        for i in self.n_fft:
            self.encoder_list.append(Encoder(enc_in = configs.enc_in, 
                                             seq_len = configs.seq_len, n_fft = i,
                                             d_model=configs.d_model,
                                             dropout = configs.dropout, 
                                             individual = configs.individual_factor))
        self.mlp1 = nn.Linear(len(self.n_fft), 1, bias = False)#将多个频段（len(self.n_fft)）的输出合并为 1 （无偏置）
        self.mlp2 = nn.Linear(len(self.n_fft), 1, bias = False)
        self.dropout = nn.Dropout(p = configs.dropout)
        self.linear1 = nn.Linear(configs.seq_len, configs.pred_len)

        self.ma_type = configs.ma_type
        alpha = configs.alpha       # smoothing factor for EMA (Exponential Moving Average)
        beta=configs.beta
        kernel_size = configs.kernel_size
        stride = configs.stride
        self.decomp = DECOMP(
            self.ma_type, 
            alpha,
            beta,
            kernel_size,
            stride 
        )

        self.revin_layer = RevIN(configs.enc_in, affine=False, subtract_last=False)

    def forward(self, x_enc):
        B, L, variation = x_enc.shape
        x_enc = self.revin_layer(x_enc, 'norm')

        if self.ma_type == 'reg': 
            seasonal_init, trend_init=x_enc
        else:
             seasonal_init, trend_init = self.decomp(x_enc)

        trend_init = trend_init.permute(0, 2, 1)# 从 (B, L, C) -> (B, C, L)
        trend_init = trend_init.reshape(B * variation, L)# 合并 batch 与通道用于 encoder 输入

        seasonal_init = seasonal_init.permute(0, 2, 1)
        seasonal_init = seasonal_init.reshape(B * variation, L)

        out_seasonal = torch.zeros((B * variation, L, len(self.n_fft))).to(seasonal_init.device)# 5) 为不同频段准备输出容器：
        out_trend = torch.zeros((B * variation, L, len(self.n_fft))).to(trend_init.device)
        for index, encoder in enumerate(self.encoder_list):
            out_seasonal[:, :, index], out_trend[:, :, index] = encoder(seasonal_init, trend_init)
        # 6) 遍历 encoder_list：
        #    - 每个 encoder 接收 seasonal_init, trend_init（形状 (B*variation, L)）
        #    - encoder 返回该频段的 (seasonal_out, trend_out)，填到对应 index 的切片    
        if len(self.n_fft) > 1:
            out_seasonal = self.mlp1(out_seasonal).squeeze(dim = -1)
            out_trend = self.mlp2(out_trend).squeeze(dim = -1)
        else:
            out_seasonal = out_seasonal.squeeze(dim = -1)
            out_trend = out_trend.squeeze(dim = -1)

        out = out_seasonal + out_trend
        out = self.linear1(out)
        out = self.dropout(out)
        out = out.reshape(B, variation, self.pred_len)

        out = out.permute(0, 2, 1)
        out = self.revin_layer(out, 'denorm')
        return out
