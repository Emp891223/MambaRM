from torch import nn
from module.mamba_block import MambaConv
from module.multiscale_fusion import MultiScaleFusion
from module.cga import SpatialAttention, ChannelAttention, PixelAttention


class DEABlockTrain(nn.Module):
    def __init__(self, conv, dim, kernel_size, reduction=8):
        super(DEABlockTrain, self).__init__()
        self.conv1 = MambaConv(dim)
        self.act1 = nn.ReLU(inplace=True)
        self.msf = MultiScaleFusion(dim, rates=(1, 2, 4, 8))
        self.conv2 = conv(dim, dim, kernel_size, bias=True)
        self.sa = SpatialAttention()
        self.ca = ChannelAttention(dim, reduction)
        self.pa = PixelAttention(dim)

    def forward(self, x):
        res = self.conv1(x)
        res = self.act1(res)
        res = self.msf(res)
        res = res + x
        res = self.conv2(res)
        cattn = self.ca(res)
        sattn = self.sa(res)
        pattn1 = sattn + cattn
        pattn2 = self.pa(res, pattn1)
        res = res * pattn2
        res = res + x
        return res


class DEBlockTrain(nn.Module):
    def __init__(self, conv, dim, kernel_size):
        super(DEBlockTrain, self).__init__()
        self.conv1 = MambaConv(dim)
        self.act1 = nn.ReLU(inplace=True)
        self.msf = MultiScaleFusion(dim, rates=(1, 2, 4, 8))
        self.conv2 = conv(dim, dim, kernel_size, bias=True)

    def forward(self, x):
        res = self.conv1(x)
        res = self.act1(res)
        res = self.msf(res)
        res = res + x
        res = self.conv2(res)
        res = res + x
        return res