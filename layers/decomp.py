import torch
from torch import nn
from layers.AEMA import EMA,DEMA,SMA


class DECOMP(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, ma_type, alpha, beta,kernel_size, stride):
        super(DECOMP, self).__init__()
        self.ma_type = ma_type
        if ma_type == 'sma':
            self.ma = SMA(kernel_size, stride)
        elif ma_type == 'ema':
            self.ma = EMA(alpha)
        elif ma_type == 'dema':
            self.ma = DEMA(alpha, beta)
    def forward(self, x):
        moving_average = self.ma(x)
        res = x - moving_average
        return res, moving_average