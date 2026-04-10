import torch
from torch import nn
import torch.nn.functional as F

class SMA(nn.Module):#moving_avg
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size = kernel_size, stride = stride, padding = 0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim = 1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x

class DEMA(nn.Module):
    """
    Double Exponential Moving Average (DEMA) block to highlight the trend of time series
    """
    def __init__(self, alpha, beta):
        super(DEMA, self).__init__()
        # self.alpha = nn.Parameter(alpha)    # Learnable alpha
        # self.beta = nn.Parameter(beta)      # Learnable beta
        self.alpha = alpha.to(device='cuda')
        self.beta = beta.to(device='cuda')

    def forward(self, x):
        # self.alpha.data.clamp_(0, 1)        # Clamp learnable alpha to [0, 1]
        # self.beta.data.clamp_(0, 1)         # Clamp learnable beta to [0, 1]
        s_prev = x[:, 0, :]
        b = x[:, 1, :] - s_prev
        res = [s_prev.unsqueeze(1)]
        for t in range(1, x.shape[1]):
            xt = x[:, t, :]
            s = self.alpha * xt + (1 - self.alpha) * (s_prev + b)
            b = self.beta * (s - s_prev) + (1 - self.beta) * b
            s_prev = s
            res.append(s.unsqueeze(1))
        return torch.cat(res, dim=1)

class EMA(nn.Module):
    """
    Exponential Moving Average (EMA) block to highlight the trend of time series
    """
    def __init__(self, alpha):
        super(EMA, self).__init__()
        # self.alpha = nn.Parameter(alpha)    # Learnable alpha
        self.alpha = alpha

    # Optimized implementation with O(1) time complexity
    def forward(self, x):
        # x: [Batch, Input, Channel]
        # self.alpha.data.clamp_(0, 1)        # Clamp learnable alpha to [0, 1]
        _, t, _ = x.shape
        powers = torch.flip(torch.arange(t, dtype=torch.double), dims=(0,))
        weights = torch.pow((1 - self.alpha), powers).to('cuda')
        divisor = weights.clone()
        weights[1:] = weights[1:] * self.alpha
        weights = weights.reshape(1, t, 1)
        divisor = divisor.reshape(1, t, 1)
        x = torch.cumsum(x * weights, dim=1)
        x = torch.div(x, divisor)
        return x.to(torch.float32)
    
    # # Naive implementation with O(n) time complexity
    # def forward(self, x):
    #     # self.alpha.data.clamp_(0, 1)        # Clamp learnable alpha to [0, 1]
    #     s = x[:, 0, :]
    #     res = [s.unsqueeze(1)]
    #     for t in range(1, x.shape[1]):
    #         xt = x[:, t, :]
    #         s = self.alpha * xt + (1 - self.alpha) * s
    #         res.append(s.unsqueeze(1))
    #     return torch.cat(res, dim=1)

class AdaptiveEMA(nn.Module):
    """
    自适应 EMA 趋势分解模块
    输入格式: (B, L, C)
    - 根据回溯窗口统计特征（方差、ACF(1)、L）计算自适应 α
    - 对每个通道独立进行 EMA 分解
    - 输出趋势 trend，形状与输入一致 (B, L, C)
    """
    def __init__(self, alpha_min=1e-4, alpha_max=0.999, use_learnable_weights=True):
        super().__init__()
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max

        # 方差、自相关的权重，可以固定，也可以训练
        if use_learnable_weights:
            self.w_var = nn.Parameter(torch.tensor(1.0))
            self.w_acf = nn.Parameter(torch.tensor(1.0))
            self.bias = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer('w_var', torch.tensor(1.0))
            self.register_buffer('w_acf', torch.tensor(1.0))
            self.register_buffer('bias', torch.tensor(0.0))

    def forward(self, x_full):
        """
        x_full: (B, L, C)
        return: trend, (B, L, C)
        """
        B, L, C = x_full.shape
        
        # 转换为 (B*C, L) 方便批处理
        x = x_full.permute(0, 2, 1).reshape(B * C, L)  # [B*C, L]

        # ===== 1️⃣ 提取时间统计特征 =====
        var = x.var(dim=-1, unbiased=False)  # 方差 [B*C]

        # 一阶自相关 ACF(1) - 优化计算
        x_mean = x.mean(dim=-1, keepdim=True)
        x_centered = x - x_mean
        acf1 = (x_centered[:, :-1] * x_centered[:, 1:]).mean(dim=-1) / (x_centered[:, :-1].var(dim=-1) + 1e-6)

        # ===== 2️⃣ 计算 α =====
        logits = self.bias + self.w_var * var - self.w_acf * acf1
        # 根据窗口长度L调节：L 越大，α 越小
        logits = logits - torch.log(torch.tensor(float(L) + 1e-6, device=x.device))
        alpha = torch.sigmoid(logits).clamp(self.alpha_min, self.alpha_max)  # [B*C]
        alpha = alpha.unsqueeze(-1)  # [B*C, 1]

        # ===== 3️⃣ 使用完全安全的EMA计算 =====
        trend = self._gradient_safe_ema(x, alpha)  # [B*C, L]

        # reshape 回 (B, L, C)
        trend = trend.reshape(B, C, L).permute(0, 2, 1)  # (B, L, C)
        return trend

    def _gradient_safe_ema(self, x, alpha):
        """
        完全梯度安全的EMA实现，避免所有inplace操作
        x: [N, L], alpha: [N, 1]
        返回 trend: [N, L]
        """
        N, L = x.shape
        device = x.device
        
        # 预分配所有中间结果
        trend_list = []
        
        # 初始值
        s_prev = x[:, 0].clone()
        trend_list.append(s_prev.unsqueeze(1))
        
        one_minus_alpha = 1 - alpha[:, 0]
        
        # 逐个时间步计算，每次都创建新张量
        for t in range(1, L):
            # 创建全新的张量，避免任何inplace操作
            s_current = alpha[:, 0] * x[:, t] + one_minus_alpha * s_prev
            trend_list.append(s_current.unsqueeze(1))
            s_prev = s_current  # 更新引用，但s_current是新创建的
        
        # 拼接所有时间步
        trend = torch.cat(trend_list, dim=1)
        return trend

class OptimizedAdaptiveEMA(nn.Module):
    """
    优化版本的自适应EMA
    在计算效率和自适应效果之间取得平衡
    基于原始EMA的向量化实现，但支持动态alpha调整
    """
    def __init__(self, alpha_min=0.1, alpha_max=0.9, window_size=16):
        super(OptimizedAdaptiveEMA, self).__init__()
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.window_size = window_size
        self.eps = 1e-8
        
        # 预注册缓冲区用于卷积权重
        self.register_buffer('variance_weights', 
                           torch.ones(1, 1, window_size) / window_size)

    def compute_variance_adjustment(self, x):
        """
        计算基于局部方差的alpha调整因子 - 完全向量化
        x: [Batch, Length, Channel]
        返回: var_norm [Batch, Length, Channel] 归一化的方差
        """
        batch_size, seq_len, channels = x.shape
        
        # 调整维度为 [Batch * Channels, 1, Length]
        x_reshaped = x.permute(0, 2, 1).contiguous()  # [B, C, L]
        x_reshaped = x_reshaped.view(-1, 1, seq_len)  # [B*C, 1, L]
        
        # 使用卷积计算局部方差 (完全向量化)
        padding = self.window_size // 2
        
        # 计算局部均值
        local_mean = F.conv1d(x_reshaped, self.variance_weights, 
                            padding=padding, groups=1)
        local_mean = local_mean[:, :, :seq_len]  # 裁剪到原始长度
        
        # 计算局部方差
        centered = x_reshaped - local_mean
        local_var = F.conv1d(centered ** 2, self.variance_weights, 
                           padding=padding, groups=1)
        local_var = local_var[:, :, :seq_len]  # 裁剪到原始长度
        
        # 重塑回原始维度 [Batch, Channels, Length]
        local_var = local_var.view(batch_size, channels, seq_len)
        local_var = local_var.permute(0, 2, 1)  # [B, L, C]
        
        # 归一化局部方差到 [0, 1]
        var_min = local_var.min(dim=1, keepdim=True)[0]  # [B, 1, C]
        var_max = local_var.max(dim=1, keepdim=True)[0]  # [B, 1, C]
        var_range = var_max - var_min + self.eps
        
        var_norm = (local_var - var_min) / var_range
        
        return var_norm

    def forward(self, x):
        """
        优化的自适应EMA前向传播
        使用分块自适应策略：将序列分为多个块，每个块使用不同的alpha
        x: [Batch, Input, Channel]
        返回: EMA结果 [Batch, Input, Channel]
        """
        batch_size, seq_len, channels = x.shape
        
        # 计算局部方差调整因子
        var_adj = self.compute_variance_adjustment(x)  # [B, L, C]
        
        # 将序列分为多个块，每个块使用平均alpha
        chunk_size = max(4, seq_len // 8)  # 自适应分块大小
        num_chunks = (seq_len + chunk_size - 1) // chunk_size
        
        # 为每个块计算平均alpha
        chunk_alphas = []
        for i in range(num_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, seq_len)
            
            # 计算块内的平均方差调整
            chunk_var_adj = var_adj[:, start_idx:end_idx, :].mean(dim=1, keepdim=True)  # [B, 1, C]
            
            # 计算块alpha：基础alpha + 调整
            base_alpha = (self.alpha_min + self.alpha_max) / 2
            adaptive_range = (self.alpha_max - self.alpha_min) / 2
            chunk_alpha = base_alpha + adaptive_range * (2 * chunk_var_adj - 1)
            chunk_alpha = torch.clamp(chunk_alpha, self.alpha_min, self.alpha_max)
            
            chunk_alphas.append(chunk_alpha)
        
        # 对每个块分别应用EMA
        result = torch.zeros_like(x)
        
        for i in range(num_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, seq_len)
            chunk_length = end_idx - start_idx
            
            if chunk_length == 0:
                continue
                
            chunk_data = x[:, start_idx:end_idx, :]  # [B, chunk_length, C]
            chunk_alpha = chunk_alphas[i]  # [B, 1, C]
            
            # 使用原始EMA的向量化方法处理当前块
            powers = torch.flip(
                torch.arange(chunk_length, dtype=torch.double, device=x.device), 
                dims=(0,)
            )
            
            # 扩展维度以支持广播
            powers_expanded = powers.unsqueeze(0).unsqueeze(-1)  # [1, chunk_length, 1]
            chunk_alpha_expanded = chunk_alpha.unsqueeze(1)     # [B, 1, C]
            
            # 计算权重
            weights = torch.pow((1 - chunk_alpha_expanded), powers_expanded)
            divisor = weights.clone()
            weights[:, 1:, :] = weights[:, 1:, :] * chunk_alpha_expanded
            
            # 应用权重
            chunk_weighted = chunk_data * weights.to(x.dtype)
            chunk_cumsum = torch.cumsum(chunk_weighted, dim=1)
            chunk_result = chunk_cumsum / divisor.to(x.dtype)
            
            result[:, start_idx:end_idx, :] = chunk_result
        
        return result


