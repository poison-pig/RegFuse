import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """ 通道注意力 """
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, 1)
        self.fc2 = nn.Conv2d(in_channels // reduction, in_channels, 1)

    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.relu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class SpatialAttention(nn.Module):
    """ 空间注意力 """
    def __init__(self, in_channels):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=7, padding=3)

    def forward(self, x):
        w = torch.sigmoid(self.conv(x))
        return x * w


class ResidualBlock(nn.Module):
    """ 残差块 """
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity)


class FusionDecoder(nn.Module):
    """ 红外 + 纠正可见光特征融合解码器 """
    def __init__(self, in_channels=64, mid_channels=64, out_channels=1):
        super(FusionDecoder, self).__init__()

        self.conv1 = nn.Conv2d(in_channels * 2, mid_channels, kernel_size=3, padding=1)
        self.ca = ChannelAttention(mid_channels)
        self.sa = SpatialAttention(mid_channels)

        self.res1 = ResidualBlock(mid_channels)
        self.res2 = ResidualBlock(mid_channels)

        self.conv2 = nn.Conv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(mid_channels // 2, out_channels, kernel_size=1)

    def forward(self, F_ir, F_vi_corr):

        x = torch.cat([F_ir, F_vi_corr], dim=1)  # (B, 96, H, W)
        x = F.relu(self.conv1(x))
        x = self.ca(x)
        x = self.sa(x)

        x = self.res1(x)
        x = self.res2(x)

        x = F.relu(self.conv2(x))
        out = torch.sigmoid(self.conv3(x))

        return out







# decoder = FusionDecoder(in_channels=128, mid_channels=64, out_channels=1).cuda()
#
# B, C, H, W = 2, 128, 480, 640
# F_ir = torch.randn(B, C, H, W).cuda()
# F_vi_corr = torch.randn(B, C, H, W).cuda()
#
# fused_out = decoder(F_ir, F_vi_corr)
# print(fused_out.shape)  # (B, 1, H, W)






