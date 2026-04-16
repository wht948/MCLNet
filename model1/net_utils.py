import torch
import torch.nn as nn
# from efficientnet_pytorch.utils import MemoryEfficientSwish
import torch.nn.functional as F
from timm.models.layers import trunc_normal_
import math





class Conv1(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, padding=0, stride=1, dilation=1, groups=1, dropout_ratio=0.2):
        super(Conv1, self).__init__()
        # self.basicconv1 = nn.Sequential(
        #     nn.Conv2d(
        #         in_channels,
        #         out_channels,
        #         kernel_size=kernel_size,
        #         stride=stride,
        #         padding=padding,
        #         dilation=dilation,
        #         groups=groups,
        #     ),
        #     nn.BatchNorm2d(out_channels),
        #     nn.ReLU(inplace=True),
        # )
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=groups)
        # self.sim = Simam_module()
        self.dropout_ratio = dropout_ratio


        if dropout_ratio > 0:
            self.dropout = nn.Dropout2d(dropout_ratio)
        else:
            self.dropout = None

    def forward(self,x):
        x = self.conv(x)

        # x = self.dropout(x)
        # x = self.sim(x)
        return x
# class ChannelWeights(nn.Module):
#     def __init__(self, dim, reduction=1):
#         super(ChannelWeights, self).__init__()
#         self.dim = dim
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
#         self.mlp = nn.Sequential(
#                     nn.Linear(self.dim * 4, self.dim * 4 // reduction),
#                     nn.ReLU(inplace=True),
#                     nn.Linear(self.dim * 4 // reduction, self.dim * 2),
#                     nn.Sigmoid())
#
#     def forward(self, x1, x2):
#         B, _, H, W = x1.shape
#         x = torch.cat((x1, x2), dim=1)
#         avg = self.avg_pool(x).view(B, self.dim * 2)
#         max = self.max_pool(x).view(B, self.dim * 2)
#         y = torch.cat((avg, max), dim=1) # B 4C
#         y = self.mlp(y).view(B, self.dim * 2, 1)
#         channel_weights = y.reshape(B, 2, self.dim, 1, 1).permute(1, 0, 2, 3, 4) # 2 B C 1 1
#         return channel_weights
#
#
# class SpatialWeights(nn.Module):
#     def __init__(self, dim, reduction=1):
#         super(SpatialWeights, self).__init__()
#         self.dim = dim
#         self.mlp = nn.Sequential(
#                     nn.Conv2d(self.dim * 2, self.dim // reduction, kernel_size=1),
#                     nn.ReLU(inplace=True),
#                     nn.Conv2d(self.dim // reduction, 2, kernel_size=1),
#                     nn.Sigmoid())
#
#     def forward(self, x1, x2):
#         B, _, H, W = x1.shape
#         x = torch.cat((x1, x2), dim=1) # B 2C H W
#         spatial_weights = self.mlp(x).reshape(B, 2, 1, H, W).permute(1, 0, 2, 3, 4) # 2 B 1 H W
#         return spatial_weights
#
#
# class FeatureRectifyModule(nn.Module):
#     def __init__(self, dim, reduction=1, lambda_c=.5, lambda_s=.5):
#         super(FeatureRectifyModule, self).__init__()
#         self.lambda_c = lambda_c
#         self.lambda_s = lambda_s
#         self.channel_weights = ChannelWeights(dim=dim, reduction=reduction)
#         self.spatial_weights = SpatialWeights(dim=dim, reduction=reduction)
#
#     def _init_weights(self, m):
#         if isinstance(m, nn.Linear):
#             trunc_normal_(m.weight, std=.02)
#             if isinstance(m, nn.Linear) and m.bias is not None:
#                 nn.init.constant_(m.bias, 0)
#         elif isinstance(m, nn.LayerNorm):
#             nn.init.constant_(m.bias, 0)
#             nn.init.constant_(m.weight, 1.0)
#         elif isinstance(m, nn.Conv2d):
#             fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
#             fan_out //= m.groups
#             m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
#             if m.bias is not None:
#                 m.bias.data.zero_()
#
#     def forward(self, x1, x2):
#         channel_weights = self.channel_weights(x1, x2)
#         spatial_weights = self.spatial_weights(x1, x2)
#         out_x1 = x1 + self.lambda_c * channel_weights[1] * x2 + self.lambda_s * spatial_weights[1] * x2
#         out_x2 = x2 + self.lambda_c * channel_weights[0] * x1 + self.lambda_s * spatial_weights[0] * x1
#         return out_x1, out_x2
#
#
# # Stage 1
# class CrossAttention(nn.Module):
#     def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None):
#         super(CrossAttention, self).__init__()
#         assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
#
#         self.dim = dim
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.scale = qk_scale or head_dim ** -0.5
#         self.kv1 = nn.Linear(dim, dim * 2, bias=qkv_bias)
#         self.kv2 = nn.Linear(dim, dim * 2, bias=qkv_bias)
#
#     def forward(self, x1, x2):
#         B, N, C = x1.shape
#         q1 = x1.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
#         q2 = x2.reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
#         k1, v1 = self.kv1(x1).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
#         k2, v2 = self.kv2(x2).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
#
#         ctx1 = (k1.transpose(-2, -1) @ v1) * self.scale
#         ctx1 = ctx1.softmax(dim=-2)
#         ctx2 = (k2.transpose(-2, -1) @ v2) * self.scale
#         ctx2 = ctx2.softmax(dim=-2)
#
#         x1 = (q1 @ ctx2).permute(0, 2, 1, 3).reshape(B, N, C).contiguous()
#         x2 = (q2 @ ctx1).permute(0, 2, 1, 3).reshape(B, N, C).contiguous()
#
#         return x1, x2
#
#
# class CrossPath(nn.Module):
#     def __init__(self, dim, reduction=1, num_heads=None, norm_layer=nn.LayerNorm):
#         super().__init__()
#         self.channel_proj1 = nn.Linear(dim, dim // reduction * 2)
#         self.channel_proj2 = nn.Linear(dim, dim // reduction * 2)
#         self.act1 = nn.ReLU(inplace=True)
#         self.act2 = nn.ReLU(inplace=True)
#         self.cross_attn = CrossAttention(dim // reduction, num_heads=num_heads)
#         self.end_proj1 = nn.Linear(dim // reduction * 2, dim)
#         self.end_proj2 = nn.Linear(dim // reduction * 2, dim)
#         self.norm1 = norm_layer(dim)
#         self.norm2 = norm_layer(dim)
#
#     def forward(self, x1, x2):
#         y1, u1 = self.act1(self.channel_proj1(x1)).chunk(2, dim=-1)
#         y2, u2 = self.act2(self.channel_proj2(x2)).chunk(2, dim=-1)
#         v1, v2 = self.cross_attn(u1, u2)
#         y1 = torch.cat((y1, v1), dim=-1)
#         y2 = torch.cat((y2, v2), dim=-1)
#         out_x1 = self.norm1(x1 + self.end_proj1(y1))
#         out_x2 = self.norm2(x2 + self.end_proj2(y2))
#         return out_x1, out_x2
#
#
# # Stage 2
# class ChannelEmbed(nn.Module):
#     def __init__(self, in_channels, out_channels, reduction=1, norm_layer=nn.BatchNorm2d):
#         super(ChannelEmbed, self).__init__()
#         self.out_channels = out_channels
#         self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
#         self.channel_embed = nn.Sequential(
#                         nn.Conv2d(in_channels, out_channels//reduction, kernel_size=1, bias=True),
#                         nn.Conv2d(out_channels//reduction, out_channels//reduction, kernel_size=3, stride=1, padding=1, bias=True, groups=out_channels//reduction),
#                         nn.ReLU(inplace=True),
#                         nn.Conv2d(out_channels//reduction, out_channels, kernel_size=1, bias=True),
#                         norm_layer(out_channels)
#                         )
#         self.norm = norm_layer(out_channels)
#
#     def forward(self, x, H, W):
#         B, N, _C = x.shape
#         x = x.permute(0, 2, 1).reshape(B, _C, H, W).contiguous()
#         residual = self.residual(x)
#         x = self.channel_embed(x)
#         out = self.norm(residual + x)
#         return out
#
#
# class FeatureFusionModule(nn.Module):
#     def __init__(self, dim, reduction=1, num_heads=None, norm_layer=nn.BatchNorm2d):
#         super().__init__()
#         self.cross = CrossPath(dim=dim, reduction=reduction, num_heads=num_heads)
#         self.channel_emb = ChannelEmbed(in_channels=dim*2, out_channels=dim, reduction=reduction, norm_layer=norm_layer)
#         self.apply(self._init_weights)
#
#     def _init_weights(self, m):
#         if isinstance(m, nn.Linear):
#             trunc_normal_(m.weight, std=.02)
#             if isinstance(m, nn.Linear) and m.bias is not None:
#                 nn.init.constant_(m.bias, 0)
#         elif isinstance(m, nn.LayerNorm):
#             nn.init.constant_(m.bias, 0)
#             nn.init.constant_(m.weight, 1.0)
#         elif isinstance(m, nn.Conv2d):
#             fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
#             fan_out //= m.groups
#             m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
#             if m.bias is not None:
#                 m.bias.data.zero_()
#
#     def forward(self, x1, x2):
#         B, C, H, W = x1.shape
#         x1 = x1.flatten(2).transpose(1, 2)
#         x2 = x2.flatten(2).transpose(1, 2)
#         x1, x2 = self.cross(x1, x2)
#         merge = torch.cat((x1, x2), dim=-1)
#         merge = self.channel_emb(merge, H, W)
#
#         return merge
# class SpatialAttentionModule(nn.Module):
#     def __init__(self):
#         super(SpatialAttentionModule, self).__init__()
#         self.conv2d = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=7, stride=1, padding=3)
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         avgout = torch.mean(x, dim=1, keepdim=True)
#         maxout, _ = torch.max(x, dim=1, keepdim=True)
#         out = torch.cat([avgout, maxout], dim=1)
#         out = self.sigmoid(self.conv2d(out))
#         return out
#
# class ASPP(nn.Module):
#     def __init__(self, outchannel):
#         super(ASPP, self).__init__()
#         self.conv1 = nn.Conv2d(outchannel, outchannel, kernel_size=3, dilation=1, padding=1)
#         self.conv2 = nn.Conv2d(outchannel, outchannel, kernel_size=3, dilation=2, padding=2)
#         self.conv3 = nn.Conv2d(outchannel, outchannel, kernel_size=3, dilation=4, padding=4)
#         self.conv4 = nn.Conv2d(outchannel, outchannel, kernel_size=3, dilation=8, padding=8)
#         self.conv0 = nn.Conv2d(outchannel, outchannel, kernel_size=1)
#
#         self.conv = nn.Conv2d(5*outchannel, outchannel, kernel_size=1)
#
#         self.rconv = nn.Sequential(
#             nn.Conv2d(outchannel, outchannel, kernel_size=3, padding=1),
#             nn.BatchNorm2d(outchannel),
#             nn.ReLU()
#         )
#
#     def forward(self, x):
#         x0 = self.conv0(x)
#         x1 = self.conv1(x)
#         x2 = self.conv2(x)
#         x3 = self.conv3(x)
#         x4 = self.conv4(x)
#
#         out = torch.cat((x0, x1, x2, x3, x4), dim=1)
#         out = self.conv(out)
#
#         out = out + x
#         out = self.rconv(out)
#
#
#         return out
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

    def forward(self, x):
        return self.basicconv(x)


class Feature_Pool(nn.Module):
    def __init__(self, dim, ratio=2):
        super(Feature_Pool, self).__init__()
        self.gap_pool = nn.AdaptiveAvgPool2d(1)
        self.down = nn.Linear(dim, dim * ratio)
        self.act = nn.GELU()
        self.up = nn.Linear(dim * ratio, dim)
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.up(self.act(self.down(self.gap_pool(x).permute(0,2,3,1)))).permute(0,3,1,2).view(b,c)
        return y

class SLF_l(nn.Module):
    def __init__(self, int_c, out_c,i=1):
        super(SLF_l, self).__init__()
        self.RGB_K = Conv1(out_c, out_c//i, kernel_size=1, stride=1)
        self.RGB_Q = Conv1(out_c, out_c//i, kernel_size=1, stride=1)
        self.RGB_V = Conv1(out_c, out_c//i, kernel_size=1, stride=1)
        self.TIR_K = Conv1(out_c, out_c//i, kernel_size=1, stride=1)
        self.TIR_Q = Conv1(out_c, out_c//i, kernel_size=1, stride=1)
        self.TIR_V = Conv1(out_c, out_c//i, kernel_size=1, stride=1)
        # self.RGB_K = ScConv(out_c // i)
        # self.RGB_Q = ScConv(out_c // i)
        # self.RGB_V = ScConv(out_c // i)
        # self.TIR_K = ScConv(out_c // i)
        # self.TIR_Q = ScConv(out_c // i)
        # self.TIR_V = ScConv(out_c // i)
        self.pool = nn.AvgPool2d(kernel_size=4, stride=4)
        self.softmax = nn.Softmax(dim=-1)
        self.Sigmoid = nn.Sigmoid()
        self.DW_K_R = BasicConv2d(out_c//i, out_c//i, kernel_size=5, stride=1, padding=2, groups=out_c//i)
        self.DW_Q_R = BasicConv2d(out_c//i, out_c//i, kernel_size=5, stride=1, padding=2, groups=out_c//i)
        self.DW_V_R = BasicConv2d(out_c//i, out_c//i, kernel_size=5, stride=1, padding=2, groups=out_c//i)
        self.DW_K_T = BasicConv2d(out_c // i, out_c // i, kernel_size=5, stride=1, padding=2, groups=out_c // i)
        self.DW_Q_T = BasicConv2d(out_c // i, out_c // i, kernel_size=5, stride=1, padding=2, groups=out_c // i)
        self.DW_V_T = BasicConv2d(out_c // i, out_c // i, kernel_size=5, stride=1, padding=2, groups=out_c // i)
        # self.att_block1 = nn.Sequential(
        #     nn.Conv2d(out_c//i, out_c//i, 1, 1, 0),
        #     MemoryEfficientSwish(),
        #     nn.Conv2d(out_c//i, out_c//i, 1, 1, 0)
        # )
        # self.att_block2 = nn.Sequential(
        #     nn.Conv2d(out_c // i, out_c // i, 1, 1, 0),
        #     MemoryEfficientSwish(),
        #     nn.Conv2d(out_c // i, out_c // i, 1, 1, 0)
        # )
        self.att_block1 = Feature_Pool(out_c//i)
        self.att_block2 = Feature_Pool(out_c//i)
        # self.att_block1 = SpatialAttention(out_c // i)
        # self.att_block2 = SpatialAttention(out_c // i)
        self.gamma1 = nn.Parameter(torch.ones(1)*1, requires_grad=True)
        self.gamma2 = nn.Parameter(torch.ones(1)*1, requires_grad=True)
        # self.gamma1 = nn.Parameter(torch.zeros(1,out_c, 1, 1),requires_grad=True)
        # self.gamma2 = nn.Parameter(torch.zeros(1, out_c, 1, 1),requires_grad=True)
        self.conv_r = BasicConv2d(out_c//i,out_c,1, 1, 0)
        self.conv_t = BasicConv2d(out_c // i, out_c, 1, 1, 0)
        # self.conv_out = BasicConv2d((out_c)*2, out_c, kernel_size=1, stride=1, padding=0)

    def forward(self, x, y):
        b, c, h, w = x.size()
        RGB_K = self.DW_K_R(self.RGB_K(x))
        RGB_Q = self.DW_Q_R(self.RGB_Q(x))
        RGB_V = self.DW_V_R(self.RGB_V(x))
        TIR_K = self.DW_K_T(self.TIR_K(y))
        TIR_Q = self.DW_Q_T(self.TIR_Q(y))
        TIR_V = self.DW_V_T(self.TIR_V(y))
        # RGB_K = (self.RGB_K(x))
        # RGB_Q = (self.RGB_Q(x))
        # RGB_V = (self.RGB_V(x))
        # TIR_K = (self.TIR_K(y))
        # TIR_Q = (self.TIR_Q(y))
        # TIR_V = (self.TIR_V(y))
        att_rt = torch.mul(RGB_Q, TIR_K)
        # att_rt = torch.tanh(self.att_block1(att_rt))
        # out_rt = torch.mul(TIR_V, att_rt)
        att_rt = self.Sigmoid(self.att_block1(att_rt))
        att_rt = att_rt.reshape(b,c,1, 1)
        # att_rt = self.att_block1(att_rt)
        out_rt = TIR_V * att_rt
        out_rt = self.conv_r(out_rt)
        att_tr = torch.mul(TIR_Q, RGB_K)
        # att_tr = torch.tanh(self.att_block2(att_tr))
        # out_tr = torch.mul(RGB_V, att_tr)
        att_tr = self.Sigmoid(self.att_block2(att_tr))
        att_tr = att_tr.reshape(b,c,1,1)
        # att_tr = self.att_block2(att_tr)
        out_tr = RGB_V * att_tr
        out_tr = self.conv_t(out_tr)
        rt = out_rt
        tr = out_tr
        # out_rt = out_rt.permute(0, 2, 3, 1)
        out_rt = self.gamma1*out_rt
        # out_rt = out_rt.permute(0, 3, 1, 2)
        # out_tr = out_tr.permute(0, 2, 3, 1)
        out_tr = self.gamma2 * out_tr
        # out_tr = out_tr.permute(0, 3, 1, 2)
        out_rt = x+out_rt
        out_tr = y+out_tr
        # out_rt = x
        # out_tr = y
        # out = torch.cat([out_rt, out_tr], dim=1)
        out = out_rt + out_tr
        # out = self.conv_out(out)
        return out

class FW(nn.Module):
    def __init__(self, int_c, out_c,i=4):
        super(FW, self).__init__()
        self.conv_R = nn.Sequential(
            nn.Conv2d(int_c, out_c//i, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_c//i),
            nn.ReLU(),
        )
        self.conv_T =  nn.Sequential(
            nn.Conv2d(int_c, out_c//i, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_c//i),
            nn.ReLU(),
        )
        self.R = nn.Conv2d(1, out_c//i, kernel_size=1, stride=1, padding=0)
        self.T = nn.Conv2d(1, out_c//i, kernel_size=1, stride=1, padding=0)
        self.conv_recR = nn.Conv2d(out_c//i, out_c, kernel_size=1, stride=1, padding=0)
        self.conv_recT = nn.Conv2d(out_c//i, out_c, kernel_size=1, stride=1, padding=0)
        # self.gamma_rf = nn.Parameter(torch.ones(1)*0.3, requires_grad=True)
        # self.gamma_tf = nn.Parameter(torch.ones(1)*0.3, requires_grad=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, y, R_w, T_w):
        size = x.size()[2:]
        b,c,h,w = x.size()
        RGB = self.conv_R(x)
        TIR = self.conv_T(y)
        R_w = self.R(R_w)
        T_w = self.T(T_w)
        R_w = F.interpolate(R_w, size=size, mode='bilinear', align_corners=True)
        T_w = F.interpolate(T_w, size=size, mode='bilinear', align_corners=True)
        # R_w = self.sigmoid(R_w)
        # T_w = self.sigmoid(T_w)
        rec_R = torch.mul(RGB, R_w)
        rec_T = torch.mul(TIR, T_w)

        rec_R = self.conv_recR(rec_R)
        rec_T = self.conv_recT(rec_T)
        # rec_R = self.gamma_rf*rec_R +x
        # rec_T = self.gamma_tf*rec_T +y
        rec_T=rec_T +y
        rec_R=rec_R+x
        # rec_R = rec_R + x*self.gamma_rf
        # rec_T = rec_T + y*self.gamma_rf
        return rec_R, rec_T

class SFWG_l(nn.Module):
    def __init__(self, int_c, out_c):
        super(SFWG_l, self).__init__()
        self.FW2 = FW(int_c, out_c)
        self.SLF = SLF_l(int_c, out_c)

    def forward(self, x, y, R_w, T_w):
        # out = self.GLA(x, y)
        # return out
        rec_R, rec_T = self.FW2(x, y, R_w, T_w)
        out = self.SLF(rec_R, rec_T)
        return out, rec_R, rec_T

if __name__ == '__main__':
    i = torch.randn(2, 64, 120, 160)
    i2 = torch.randn(2, 128, 60, 80)
    i3 = torch.randn(2, 320, 30, 40)
    i4 = torch.randn(2, 512, 15, 20)
    i5 = torch.randn(2, 2048, 15, 30)
    # w2 = torch.randn(2, 1, 240, 480)
    # i3 = torch.randn(2, 1, 120, 240)


    # ca = Decoder2()
    #
    # out = ca(i, i2, i3, i4)


