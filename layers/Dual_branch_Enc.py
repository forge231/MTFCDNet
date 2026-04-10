import torch
import math
from torch import nn
import torch.nn.functional as F
from einops import rearrange

def complex_tanh(input):
    return F.tanh(input.real).type(torch.complex64) + 1j * F.tanh(input.imag).type(torch.complex64)

def gumbel_softmax(logits, tau=1, hard=True, eps=1e-10, dim=-1):
    gumbels = -torch.empty_like(logits).exponential_().log()
    gumbels = (logits + gumbels) / tau
    y_soft = F.softmax(gumbels, dim=dim)
    
    if hard:
        index = y_soft.max(dim, keepdim=True)[1]
        y_hard = torch.zeros_like(logits).scatter_(dim, index, 1.0)
        ret = y_hard - y_soft.detach() + y_soft
    else:
        ret = y_soft
    return ret

class STFTProcessor(nn.Module):
    def __init__(self, n_fft=48, hop_length=None):
        super(STFTProcessor, self).__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length if hop_length is not None else int(n_fft * 0.5)
        
    def forward(self, x):
        """
        输入: x [B*C, L]
        输出: stft_result [B*C, M, N]
        """
        return torch.stft(x, n_fft=self.n_fft, hop_length=self.hop_length, 
                         return_complex=True)
    
    def inverse(self, stft_data):
        """
        输入: stft_data [B*C, M, N]
        输出: 时域信号 [B*C, L]
        """
        return torch.istft(stft_data, n_fft=self.n_fft, hop_length=self.hop_length)

class STFT_Mahalanobis_mask(nn.Module):
    def __init__(self, frequency_size, time_size, enc_in):
        super(STFT_Mahalanobis_mask, self).__init__()
        self.enc_in = enc_in
        self.A_freq = nn.Parameter(torch.randn(frequency_size, frequency_size), requires_grad=True)
        
    def calculate_prob_distance(self, X_stft):
        """
        X_stft: [B*C, M, N] 的STFT数据
        """
        B_times_C, M, N = X_stft.shape
        B = B_times_C // self.enc_in
        C = self.enc_in
        
        # 重塑为 [B, C, M, N]
        X_stft_reshaped = X_stft.reshape(B, C, M, N)
        
        # 计算绝对值并沿时间维度池化
        X_abs = torch.abs(X_stft_reshaped)        # [B, C, M, N]
        X_pooled = X_abs.mean(dim=-1)             # [B, C, M]
        
        # 准备通道间比较
        X1 = X_pooled.unsqueeze(2)                # [B, C, 1, M]
        X2 = X_pooled.unsqueeze(1)                # [B, 1, C, M]
        
        # 计算通道间差异
        diff = X1 - X2                            # [B, C, C, M]
        
        # 应用马氏变换
        temp = torch.einsum("dm,bxyd->bxym", self.A_freq, diff)
        dist = torch.einsum("bxym,bxym->bxy", temp, temp)
        
        # 距离转相似性概率
        exp_dist = 1 / (dist + 1e-10)             # [B, C, C]
        
        # 掩码处理（对角线置零）
        identity_matrices = 1 - torch.eye(C)
        mask = identity_matrices.repeat(B, 1, 1).to(exp_dist.device)
        exp_dist = torch.einsum("bxy,bxy->bxy", exp_dist, mask)
        
        # 归一化
        exp_max, _ = torch.max(exp_dist, dim=-1, keepdim=True)
        p = exp_dist / exp_max.detach()
        
        # 恢复对角线并平滑
        identity_matrices = torch.eye(C)
        p1 = torch.einsum("bxy,bxy->bxy", p, mask)
        diag = identity_matrices.repeat(B, 1, 1).to(p.device)
        p = (p1 + diag) * 0.99
        
        return p

    def bernoulli_gumbel_rsample(self, distribution_matrix,hard=True):
        b, c, d = distribution_matrix.shape
        flatten_matrix = rearrange(distribution_matrix, 'b c d -> (b c d) 1')
        r_flatten_matrix = 1 - flatten_matrix

        log_flatten_matrix = torch.log(flatten_matrix / r_flatten_matrix)
        log_r_flatten_matrix = torch.log(r_flatten_matrix / flatten_matrix)

        new_matrix = torch.concat([log_flatten_matrix, log_r_flatten_matrix], dim=-1)
        resample_matrix = gumbel_softmax(new_matrix, hard=hard)

        resample_matrix = rearrange(resample_matrix[..., 0], '(b c d) -> b c d', b=b, c=c, d=d)
        return resample_matrix
    
    def forward(self, X_stft, hard=None):
        p = self.calculate_prob_distance(X_stft)
    
        # 如果显式指定了hard参数，优先使用；否则根据训练模式自动选择: 训练时使用软采样保持梯度;推理时使用硬采样
        if hard is None:
           hard = not self.training  # 训练时False，推理时True
     
        sample = self.bernoulli_gumbel_rsample(p, hard=hard)
        return sample  # [B, C, C]

class SpectralSparseGraphFusion(nn.Module):
    def __init__(self, enc_in, window_len, window, d_model):
        super(SpectralSparseGraphFusion, self).__init__()
        self.enc_in = enc_in
        self.d_model = d_model
        
        # 频谱特征投影 - 处理复数数据
        self.spectral_to_query = nn.Linear(window_len * window , d_model)  # *2 用于实部和虚部
        self.spectral_to_key = nn.Linear(window_len * window , d_model)
        self.spectral_to_value = nn.Linear(window_len * window , d_model)
        
        # 输出投影 - 输出复数数据
        self.output_proj_real = nn.Linear(d_model, window_len * window)
        #self.output_proj_imag = nn.Linear(d_model, window_len * window)
        
        self.scale = math.sqrt(d_model)

    def forward(self, x_stft, similarity_mask):
        B, C, M, N = x_stft.shape
        
        # 1. 将复数频谱拆分为实部和虚部
        x_real = x_stft.real  # [B, C, M, N]
        x_imag = x_stft.imag  # [B, C, M, N]
        
        # 2. 拼接实部和虚部
        x_combined = torch.cat([x_real, x_imag], dim=-1)  # [B, C, M, 2*N]
        x_flat = x_real.reshape(B, C, -1)  # [B, C, M*N]
    
        # 3. 生成Q, K, V
        Q = self.spectral_to_query(x_flat)  # [B, C, d_model]
        K = self.spectral_to_key(x_flat)    # [B, C, d_model]  
        V = self.spectral_to_value(x_flat)  # [B, C, d_model]
        
        # 4. 计算注意力分数
        attn_scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale  # [B, C, C]
        
        # 5. 应用相似性掩码
        masked_scores = attn_scores * similarity_mask + (1 - similarity_mask) * (-1e9)
        
        # 6. Softmax和加权平均
        attn_weights = F.softmax(masked_scores, dim=-1)  # [B, C, C]
        output = torch.bmm(attn_weights, V)  # [B, C, d_model]
        
        # 7. 投影回频谱空间 - 分别处理实部和虚部
        output_real_flat = self.output_proj_real(output)  # [B, C, M*N]
        #output_imag_flat = self.output_proj_imag(output)  # [B, C, M*N]
        
        output_real = output_real_flat.reshape(B, C, M, N)
        #output_imag = output_imag_flat.reshape(B, C, M, N)
        
        # 8. 组合为复数 + 残差连接
        output_stft = torch.complex(output_real, x_imag)
        enhanced_stft = x_stft + output_stft
        
        return enhanced_stft

class seasonal_encoder(nn.Module):
    def __init__(self, enc_in, individual, d_model,seq_len, n_fft=48, dropout=0.05):
        super(seasonal_encoder, self).__init__()
        self.enc = enc_in
        self.d_model=d_model
        self.n_fft = n_fft
        self.window = int((seq_len / (n_fft * 0.5)) + 1)
        self.window_len = int(n_fft / 2) + 1

        # 共享STFT处理器
        self.stft_processor = STFTProcessor(n_fft=n_fft)

        # IK模式参数
        self.wc1 = nn.Parameter(torch.rand(enc_in, individual, dtype=torch.cfloat))
        self.wc2 = nn.Parameter(
            torch.rand(individual, self.window_len, self.window, self.window, dtype=torch.cfloat))
        nn.init.xavier_normal_(self.wc1)
        nn.init.xavier_normal_(self.wc2)

        # 马氏距离相似性模块
        self.stft_mahalanobis = STFT_Mahalanobis_mask(
            frequency_size=self.window_len, 
            time_size=self.window,
            enc_in=enc_in
        )

        # 稀疏图注意力融合模块
        self.fusion_module = SpectralSparseGraphFusion(
            enc_in=enc_in,
            window_len=self.window_len,
            window=self.window,
            d_model=self.d_model
        )

        # Frequency-FFN参数
        self.wf1 = nn.Parameter(torch.rand(self.window_len, self.window_len, dtype=torch.cfloat))
        self.bf1 = nn.Parameter(torch.rand(self.window_len, 1, dtype=torch.cfloat))
        self.wf2 = nn.Parameter(torch.rand(self.window_len, self.window_len, dtype=torch.cfloat))
        self.bf2 = nn.Parameter(torch.rand(self.window_len, 1, dtype=torch.cfloat))
        self.norm = nn.LayerNorm(seq_len)
        self.dropout = nn.Dropout(p=dropout)

        nn.init.xavier_normal_(self.wf1)
        nn.init.xavier_normal_(self.bf1)
        nn.init.xavier_normal_(self.wf2)
        nn.init.xavier_normal_(self.bf2)

    def forward(self, q):
        # 输入q: [B*C, L]
        B_times_C, L = q.shape
        B = B_times_C // self.enc
        
        # 使用共享STFT处理器
        xq_stft = self.stft_processor(q)  # [B*C, M, N]
        
        # 计算通道相似性矩阵
        similarity_mask = self.stft_mahalanobis(xq_stft)  # [B, C, C]
        
        # IK模式处理
        xq_stft_reshaped = xq_stft.reshape(B, self.enc, self.window_len, self.window)  # [B, C, M, N]
        
        # 计算每个通道的独立输出
        wc = torch.einsum("fi,ihlw->fhlw", self.wc1, self.wc2)  # [C, M, N, N]
        channel_outputs = torch.einsum("bfhi,fhio->bfho", xq_stft_reshaped, wc)  # [B, C, M, N]
        
        # 使用稀疏图注意力进行融合
        enhanced_outputs = self.fusion_module(channel_outputs, similarity_mask)  # [B, C, M, N]
        
        # 重塑回原始格式
        out = enhanced_outputs.reshape(B * self.enc, self.window_len, self.window)  # [B*C, M, N]

        # Frequency-FFN
        out_ = out
        out = torch.einsum("biw,io->bow", out, self.wf1) + self.bf1.repeat(1, out.shape[2])
        out = complex_tanh(out)
        out = out_ + out

        # 使用共享STFT处理器进行逆变换
        out = self.stft_processor.inverse(out)
        out = self.dropout(out)
        return out
        
class trend_encoder(nn.Module):
    def __init__(self, seq_len,individual, n_fft=48, dropout=0.05):
        super(trend_encoder, self).__init__()
        self.n_fft = n_fft
        self.window = int((seq_len / (n_fft * 0.5)) + 1)  # 时间窗数量 N
        self.window_len = int(1 * (int(n_fft / 2) + 1))  # 频率维度 M
       

        self.stft_processor = STFTProcessor(n_fft=n_fft)

        # --- 低秩分解参数 ---
        self.wc_in = nn.Parameter(torch.rand(self.window_len, self.window, individual, dtype=torch.cfloat))
        self.wc_out = nn.Parameter(torch.rand(self.window_len, individual, self.window, dtype=torch.cfloat))
        
        # --- 修正上下文门控 ---
        # 输入维度应该是 batch_size * channels，输出维度保持为1
        # 我们需要先确定输入特征的实际维度
        self.context_gate_in_features = self.window_len  # 频率维度M作为输入特征
        
        # 使用实数线性层，因为复数线性层可能有问题
        self.context_gate = nn.Linear(self.context_gate_in_features, 1) 

        # Frequency-FFN 参数
        self.wf1 = nn.Parameter(torch.rand(self.window_len, self.window_len, dtype=torch.cfloat))
        self.bf1 = nn.Parameter(torch.rand(self.window_len, 1, dtype=torch.cfloat))
        self.dropout = nn.Dropout(p=dropout)
        
        # 初始化
        nn.init.xavier_normal_(self.wc_in)
        nn.init.xavier_normal_(self.wc_out)
        nn.init.xavier_normal_(self.wf1)
        nn.init.xavier_normal_(self.bf1)

    def forward(self, q):
        # 使用共享STFT处理器
        xq_stft = self.stft_processor(q)  # [B*C, M, N]
        batch_size_times_channels = xq_stft.shape[0]  # B*C
        
        # --- 修正上下文门控计算 ---
        # 沿着时间维度 N 池化，获得每个频率的平均特征: [B*C, M]
        xq_pooled = xq_stft.mean(dim=-1)  # 移除keepdim，得到 [B*C, M]
        
        # 分离实部和虚部，分别处理
        xq_pooled_real = xq_pooled.real
        xq_pooled_imag = xq_pooled.imag
        
        # 对实部和虚部分别应用门控
        gate_real = torch.tanh(self.context_gate(xq_pooled_real))  # [B*C, 1]
        gate_imag = torch.tanh(self.context_gate(xq_pooled_imag))  # [B*C, 1]
        
        # 合并为复数门控值
        gate = torch.complex(gate_real, gate_imag).unsqueeze(1)  # [B*C, 1, 1]
        
        # --- Adaptive Low-Rank Temporal Projection ---
        # 2a. Input Projection: [B*C, M, N] x [M, N, K] -> [B*C, M, K]
        h1 = torch.einsum("bhi, hik->bhk", xq_stft, self.wc_in) 
        
        # 2b. 应用上下文门控
        h1 = h1 * gate 
        
        # 2c. Output Projection: [B*C, M, K] x [M, K, N] -> [B*C, M, N]
        h = torch.einsum("bhk, hko->bho", h1, self.wc_out) 
        
        # 残差连接
        h_ = h
        
        # Frequency-FFN
        h = torch.einsum("biw,io->bow", h, self.wf1) + self.bf1.repeat(1, h.shape[2])
        h = complex_tanh(h)
        out = h_ + h
        
        # 逆变换
        out = self.stft_processor.inverse(out)
        out = self.dropout(out)
        return out
class Encoder(nn.Module):
    def __init__(self, enc_in, d_model,seq_len=512, individual=7, n_fft=16, dropout=0.05):
        super(Encoder, self).__init__()
        # 移除kernel_num参数
        self.block_seasonal = seasonal_encoder(enc_in=enc_in, individual=individual,
                                               seq_len=seq_len, 
                                               d_model=d_model, 
                                               n_fft=n_fft, dropout=dropout)
        self.block_trend = trend_encoder(seq_len=seq_len, individual=individual, n_fft=n_fft, dropout=dropout)

    def forward(self, q1, q2):
        seasonal = self.block_seasonal(q1)
        trend = self.block_trend(q2)
        return seasonal, trend

