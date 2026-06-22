import torch
import torch.nn as nn
import torch.nn.functional as F

# Attention Modules
class PositionAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        mid = max(in_channels // 8, 1)
        self.query = nn.Conv2d(in_channels, mid, 1)
        self.key   = nn.Conv2d(in_channels, mid, 1)
        self.value = nn.Conv2d(in_channels, in_channels, 1)
        self.pool  = nn.AdaptiveAvgPool2d(8)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        xs = self.pool(x)
        _, _, h, w = xs.shape
        Q    = self.query(xs).view(B, -1, h * w).permute(0, 2, 1)
        K    = self.key(xs).view(B, -1, h * w)
        attn = torch.softmax(torch.bmm(Q, K), dim=-1)
        V    = self.value(xs).view(B, -1, h * w)
        out  = torch.bmm(V, attn.permute(0, 2, 1)).view(B, C, h, w)
        out  = F.interpolate(out, size=(H, W),
                             mode='bilinear', align_corners=False)
        return self.gamma * out + x


class ChannelAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query = nn.Conv2d(in_channels, in_channels, 1)
        self.key   = nn.Conv2d(in_channels, in_channels, 1)
        self.value = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        Q    = self.query(x).view(B, C, -1)
        K    = self.key(x).view(B, C, -1).permute(0, 2, 1)
        attn = torch.softmax(torch.bmm(Q, K), dim=-1)
        V    = self.value(x).view(B, C, -1)
        out  = torch.bmm(attn, V).view(B, C, H, W)
        return self.gamma * out + x


class FAM(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.pos = PositionAttention(in_channels)
        self.cha = ChannelAttention(in_channels)

    def forward(self, x):
        return self.pos(x) + self.cha(x)

# ASPP Module
class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels=256):
        super().__init__()
        def _block(dil):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3,
                          padding=dil, dilation=dil, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True))

        self.c1  = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        self.c2  = _block(6)
        self.c3  = _block(12)
        self.c4  = _block(18)
        self.gap = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.ReLU(inplace=True))
        self.proj = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Dropout(0.5))

    def forward(self, x):
        H, W = x.shape[2:]
        g = F.interpolate(self.gap(x), (H, W),
                          mode='bilinear', align_corners=False)
        return self.proj(torch.cat(
            [self.c1(x), self.c2(x), self.c3(x), self.c4(x), g], dim=1))

# U-Net Components
def _conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

# Encoder
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.s1   = _conv_block(3,   64)
        self.s2   = _conv_block(64,  128)
        self.s3   = _conv_block(128, 256)
        self.s4   = _conv_block(256, 512)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        f1 = self.s1(x)
        f2 = self.s2(self.pool(f1))
        f3 = self.s3(self.pool(f2))
        f4 = self.s4(self.pool(f3))
        return f1, f2, f3, f4

# Decoder Block
class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = _conv_block(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:],
                          mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))

# Siamese AUNet
class SiameseAUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.fam1 = FAM(64)
        self.fam2 = FAM(128)
        self.fam3 = FAM(256)
        self.fam4 = FAM(512)
        self.aspp = ASPP(1024, out_channels=512)
        self.dec4 = DecoderBlock(512, 512, 256)
        self.dec3 = DecoderBlock(256, 256, 128)
        self.dec2 = DecoderBlock(128, 128,  64)
        self.dec1 = DecoderBlock( 64,  64,  32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, xA, xB):
        fA1, fA2, fA3, fA4 = self.encoder(xA)
        fB1, fB2, fB3, fB4 = self.encoder(xB)
        d1 = self.fam1(torch.abs(fA1 - fB1))
        d2 = self.fam2(torch.abs(fA2 - fB2))
        d3 = self.fam3(torch.abs(fA3 - fB3))
        d4 = self.fam4(torch.abs(fA4 - fB4))
        x  = self.aspp(torch.cat([fA4, fB4], dim=1))
        x  = self.dec4(x, d4)
        x  = self.dec3(x, d3)
        x  = self.dec2(x, d2)
        x  = self.dec1(x, d1)
        x  = F.interpolate(x, size=xA.shape[2:],
                           mode='bilinear', align_corners=False)
        return self.head(x)


# Upgrade 5: BCE + Dice + IoU loss 
class BCEDiceIoULoss(nn.Module):
    def __init__(self, bce_w=0.4, dice_w=0.4, iou_w=0.2):
        super().__init__()
        self.bce    = nn.BCEWithLogitsLoss()
        self.bce_w  = bce_w
        self.dice_w = dice_w
        self.iou_w  = iou_w

    def forward(self, pred, target):
        # BCE
        bce_loss = self.bce(pred, target)

        # Dice
        p      = torch.sigmoid(pred)
        smooth = 1e-6
        inter  = (p * target).sum()
        dice_loss = 1 - (2 * inter + smooth) / \
                    (p.sum() + target.sum() + smooth)

        # IoU
        iou_loss = 1 - (inter + smooth) / \
                   (p.sum() + target.sum() - inter + smooth)

        return (self.bce_w  * bce_loss +
                self.dice_w * dice_loss +
                self.iou_w  * iou_loss)


# Keep old name working too
BCEDiceLoss = BCEDiceIoULoss