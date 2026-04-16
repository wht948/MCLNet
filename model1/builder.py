
import torch
import torch.nn as nn
import torch.nn.functional as F


from backbone.mmseg.models.backbones import mit_b2, mit_b4, mit_b3, mit_b1

from model1.MLPDecoder import DecoderHead
from model1.net_utils import SFWG_l, SLF_l, FW



class Simam_module(torch.nn.Module):
    def __init__(self, e_lambda=1e-4):
        super(Simam_module, self).__init__()
        self.act = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5

        return x * self.act(y)

class BasicConv2d(nn.Module):
    def __init__(
        self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False,
    ):
        super(BasicConv2d, self).__init__()

        self.basicconv = nn.Sequential(
            nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias,
            ),
            nn.BatchNorm2d(out_planes),
            nn.ReLU(inplace=True),
        )
        # self.sim = Simam_module()

    def forward(self, x):
        x = self.basicconv(x)
        # x = self.sim(x)
        return x
# class DBE(nn.Module):
#     def __init__(self, int_c, ratio=16):
#         super(DBE, self).__init__()
#         self.local_att = nn.Sequential(
#             nn.MaxPool2d(1, padding=0, stride=1),
#             nn.Conv2d(int_c, int_c // ratio, kernel_size=1, stride=1, padding=0),
#             nn.BatchNorm2d(int_c // ratio),
#             nn.ReLU(inplace=True),
#         )
#         # 全局注意力
#         self.global_att = nn.Sequential(
#             nn.AdaptiveAvgPool2d(1),
#             nn.Conv2d(int_c , int_c // ratio, kernel_size=1, stride=1, padding=0),
#             nn.BatchNorm2d(int_c // ratio),
#             nn.ReLU(inplace=True),
#         )
#
#         self.MLP = nn.Sequential(
#             nn.Conv2d(int_c // ratio, int_c, 1, bias=False),
#             nn.ReLU(),
#             # nn.Conv2d(int_c // ratio, int_c // ratio, 1, bias=False)
#         )
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         avg = self.global_att(x)
#         max = self.local_att(x)
#         y = self.sigmoid(self.MLP(avg + max))
#         out = x*y + x
#         return out
# class FusionNet1(nn.Module):
#     def __init__(self):
#         super(FusionNet1, self).__init__()
#         self.FE_R = nn.Sequential(
#             nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
#             nn.PReLU(),
#             nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
#         )
#         self.FE_T = nn.Sequential(
#             nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
#             nn.PReLU(),
#             nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
#         )
#         # self.fuse = SF(64, 64)
#         self.SIF = SIF1()
#         # self.fuse = Fusion(64, 64)
#         self.de = nn.Sequential(
#             nn.Conv2d(in_channels= 64, out_channels=32, kernel_size=3, stride=1, padding=1),
#             nn.Conv2d(in_channels=32, out_channels=1, kernel_size=3, stride=1, padding=1),
#             # nn.Sigmoid()
#         )
#         self.sigomid = nn.Sigmoid()
#
#         # self.mmn = MinMaxScaler(feature_range=(0,1))
#     def forward(self, x, y, R_s, T_s):
#         RGB_1 = self.FE_R(x)
#         TIR_1 = self.FE_T(y)
#         fuse = RGB_1 + TIR_1
#         # fuse = self.fuse(RGB_1, TIR_1)
#         att = self.de(fuse)
#         att_r2, att_t2 = self.SIF(att, R_s, T_s)
#         att1 = self.sigomid(att)
#         att_r1 = att1
#         att_t1 = torch.ones(att_r1.shape).cuda() - att_r1
#         # att_r1 = att1[:, 0, ...].unsqueeze(1)
#         # att_t1 = att1[:, 1, ...].unsqueeze(1)
#
#         RGB1 = torch.mul(x, att_r1)
#         TIR1 = torch.mul(y, att_t1)
#         RGB2 = torch.mul(x, att_r2)
#         TIR2 = torch.mul(y, att_t2)
#         out1 = RGB1 + TIR1
#         out2 = RGB2 + TIR2
#         out =  out2 + out1
#         # out = self.mmn.fit_transform(out)
#         return out, att_r1, att_t1, att_r2, att_t2
# class FusionNet_h(nn.Module):
#     def __init__(self):
#         super(FusionNet_h, self).__init__()
#         self.FE_R = nn.Sequential(
#             nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
#             nn.PReLU(),
#             nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
#         )
#         self.FE_T = nn.Sequential(
#             nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
#             nn.PReLU(),
#             nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
#         )
#         # self.fuse = SF(64, 64)
#         self.SIF = SIF()
#         # self.fuse = Fusion(64, 64)
#         self.de = nn.Sequential(
#             nn.Conv2d(in_channels= 64, out_channels=32, kernel_size=3, stride=1, padding=1),
#             nn.Conv2d(in_channels=32, out_channels=2, kernel_size=3, stride=1, padding=1),
#             # nn.Sigmoid()
#         )
#         self.sigomid = nn.Sigmoid()
#
#         # self.mmn = MinMaxScaler(feature_range=(0,1))
#     def forward(self, x, y, R_s, T_s):
#         RGB_1 = self.FE_R(x)
#         TIR_1 = self.FE_T(y)
#         fuse = RGB_1 + TIR_1
#         # fuse = self.fuse(RGB_1, TIR_1)
#         att = self.de(fuse)
#         att_r2, att_t2 = self.SIF(att, R_s, T_s)
#         # att1 = self.sigomid(att)
#         # att_r1 = att1[:, 0, ...].unsqueeze(1)
#         # att_t1 = att1[:, 1, ...].unsqueeze(1)
#
#         # RGB1 = torch.mul(x, att_r1)
#         # TIR1 = torch.mul(y, att_t1)
#         RGB2 = torch.mul(x, att_r2)
#         TIR2 = torch.mul(y, att_t2)
#         # out1 = RGB1 + TIR1
#         out2 = RGB2 + TIR2
#         out =  out2
#         # out = self.mmn.fit_transform(out)
#         # return out, att_r1, att_t1, att_r2, att_t2
#         return out,  att_r2, att_t2
class FusionNet(nn.Module):
    def __init__(self):
        super(FusionNet, self).__init__()
        self.FE_R = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
        )
        self.FE_T = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.PReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
        )
        # self.fuse = SF(64, 64)
        self.SIF = SIF()
        # self.fuse = Fusion(64, 64)
        self.de = nn.Sequential(
            nn.Conv2d(in_channels= 64, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels=32, out_channels=2, kernel_size=3, stride=1, padding=1),
            # nn.Sigmoid()
        )
        self.sigomid = nn.Sigmoid()
        # self.BN = nn.BatchNorm2d(2)

        # self.mmn = MinMaxScaler(feature_range=(0,1))
    def forward(self, x, y, R_s, T_s):
        RGB_1 = self.FE_R(x)
        TIR_1 = self.FE_T(y)
        fuse = RGB_1 + TIR_1
        # fuse = self.fuse(RGB_1, TIR_1)
        att = self.de(fuse)
        # att = self.BN(att)

        att_r2, att_t2 = self.SIF(att, R_s, T_s)
        # BN = nn.BatchNorm2d(2).cuda(0)
        # att = BN(att)
        att1 = self.sigomid(att)
        att_r1 = att1[:, 0, ...].unsqueeze(1)
        att_t1 = att1[:, 1, ...].unsqueeze(1)
        # att_r2 = att_r1
        # att_t2 = att_t1
        # att_r1 = att1
        # att_t1 = torch.ones(att_r1.shape).cuda() - att_r1
        # nm = transforms.Normalize([ 0.449, 0.449], [ 0.226, 0.226])
        # att_r1 = nm(att_r1)
        # att_r2 = nm(att_r2)
        # att_t1 = nm(att_t1)
        # att_t2 = nm(att_t2)
        RGB1 = torch.mul(x, att_r1)
        TIR1 = torch.mul(y, att_t1)
        RGB2 = torch.mul(x, att_r2)
        TIR2 = torch.mul(y, att_t2)
        out1 = RGB1 + TIR1
        out2 = RGB2 + TIR2
        out =  out2 + out1
        # out = self.mmn.fit_transform(out)
        return out, att_r1, att_t1, att_r2, att_t2
        # return out,  att_r2, att_t2

class SIF(nn.Module):
    def __init__(self):
        super(SIF, self).__init__()
        self.conv_R = nn.Sequential(
            nn.Conv2d(512, 1, kernel_size=3, stride=1, padding=1),
            # nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )
        self.conv_T = nn.Sequential(
            nn.Conv2d(512, 1, kernel_size=3, stride=1, padding=1),
            # nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
        )
        # self.R = nn.Conv2d(1, out_c//16, kernel_size=1, stride=1, padding=0)
        # self.T = nn.Conv2d(1, out_c//16, kernel_size=1, stride=1, padding=0)
        # self.conv_recR = nn.Conv2d(out_c//16, out_c, kernel_size=1, stride=1, padding=0)
        # self.conv_recT = nn.Conv2d(out_c // 16, out_c, kernel_size=1, stride=1, padding=0)
        # self.gamma_rf = nn.Parameter(torch.ones(1)*0.1,requires_grad=True)
        # self.gamma_tf = nn.Parameter(torch.ones(1)*0.1,requires_grad=True)
        self.sigmoid1 = nn.Sigmoid()
        self.sigmoid2 = nn.Sigmoid()


    def forward(self, att, R_s, T_s):
        x = att[:, 0, ...].unsqueeze(1)
        y = att[:, 1, ...].unsqueeze(1)
        # BN1 = nn.BatchNorm2d(1).cuda(0)
        size = x.size()[2:]
        R_s = self.conv_R(R_s)
        T_s = self.conv_T(T_s)
        # R_w = self.R(R_w)
        # T_w = self.T(T_w)
        R_s = F.interpolate(R_s, size=size, mode='bilinear', align_corners=True)
        T_s = F.interpolate(T_s, size=size, mode='bilinear', align_corners=True)
        rec_R = torch.mul(x, R_s)
        rec_T = torch.mul(y, T_s)

        # rec_R = self.conv_recR(rec_R)
        # rec_T = self.conv_recT(rec_T)
        # rec_R = self.gamma_rf*rec_R + x
        # rec_T = self.gamma_tf*rec_T + y
        rec_R = rec_R + x
        rec_T = rec_T + y
        R_w = self.sigmoid1(rec_R)
        T_w = self.sigmoid2(rec_T)
        return R_w, T_w
class FWGNet(nn.Module):
    def __init__(self,  pretrained=True):
        super(FWGNet, self).__init__()
        self.rgb = mit_b2()  # .load_state_dict(torch.load("/home/noone/桌面/sp_vgg_new/backbone/SegFormer_master/weight/mit_b1.pth"))
        self.t = mit_b2()
        if pretrained:
            print("Load backbone weights")
            # self.load_state_dict(torch.load("model_data/segformer_b0_backbone_weights.pth"), strict=False)
            self.rgb.load_state_dict(torch.load("/home/server07/Wu/code/Multimodal_wu/backbone/SegFormer_master/weight/mit_b2.pth"), strict=False)
            self.t.load_state_dict(torch.load("/home/server07/Wu/code/Multimodal_wu/backbone/SegFormer_master/weight/mit_b2.pth"), strict=False)
        self.Fusion = FusionNet()

        # 融合模块

        self.SFWG1 = SFWG_l(64, 64)
        self.SFWG2 = SFWG_l(128, 128)
        self.DFWG3 = SFWG_l(320, 320)
        self.DFWG4 = SFWG_l(512, 512)

        self.Decoder = DecoderHead()


    def forward(self, x, y, vi_Y):   #vi_Y
        # H, W = inputs.size(2), inputs.size(3)
        H, W = x.size(2), x.size(3)
        size = x.size()[2:]
        out_r = self.rgb(x)
        out_t = self.rgb(y)
        T = y[:, :1, ...]
        r1, r2, r3, r4 = out_r
        t1, t2, t3, t4 = out_t
        Fusion_out, RGB_w1, TIR_w1, RGB_w2, TIR_w2 = self.Fusion(vi_Y, T, r4, t4)
        # Fusion_out, RGB_w2, TIR_w2 = self.Fusion(vi_Y, T, r4, t4)

        F1, rec_R1, rec_T1 = self.SFWG1(r1, t1, RGB_w1, TIR_w1)
        F2, rec_R2, rec_T2 = self.SFWG2(r2, t2, RGB_w1, TIR_w1)
        F3, rec_R3, rec_T3 = self.DFWG3(r3, t3, RGB_w2, TIR_w2)
        F4, rec_R4, rec_T4 = self.DFWG4(r4, t4, RGB_w2, TIR_w2)

        seg= self.Decoder(F1, F2, F3, F4)
        # x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)
        # return seg, Fusion_out, RGB_w1, TIR_w1, RGB_w2, TIR_w2
        return seg, Fusion_out


if __name__ == '__main__':

    i = torch.randn(2, 3, 640, 480)
    i2 = torch.randn(2, 3, 640, 480)
    i3 = torch.randn(2, 1, 640, 480)
    i4 = torch.randn(2, 1, 640, 480)
    i5 = torch.randn(2, 2048, 15, 30)
    # w2 = torch.randn(2, 1, 240, 480)
    # i3 = torch.randn(2, 1, 120, 240)


    ca = FWGNet()

