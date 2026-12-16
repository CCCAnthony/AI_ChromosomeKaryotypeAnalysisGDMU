import torch
import torchvision
from torchvision import models
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from nets.resnet import resnet34
from nets.unet_model import UNet
from nets.SelfAttention import ScaledDotProductAttention
from nets.SimplifiedSelfAttention import SimplifiedScaledDotProductAttention

from nets.vgg import VGG16


class ASPP(nn.Module):
    def __init__(self, in_dims, out_dims, rate=[2, 4, 6]):
        super(ASPP, self).__init__()

        self.aspp_block1 = nn.Sequential(
            nn.Conv2d(
                in_dims, out_dims, 3, stride=1, padding=rate[0], dilation=rate[0]
            ),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_dims),
        )
        self.aspp_block2 = nn.Sequential(
            nn.Conv2d(
                in_dims, out_dims, 3, stride=1, padding=rate[1], dilation=rate[1]
            ),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_dims),
        )
        self.aspp_block3 = nn.Sequential(
            nn.Conv2d(
                in_dims, out_dims, 3, stride=1, padding=rate[2], dilation=rate[2]
            ),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(out_dims),
        )

        self.output = nn.Conv2d(len(rate) * out_dims, out_dims, 1)
        self._init_weights()

    def forward(self, x):
        x1 = self.aspp_block1(x)
        x2 = self.aspp_block2(x)
        x3 = self.aspp_block3(x)
        out = torch.cat([x1, x2, x3], dim=1)
        return self.output(out)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 利用1x1卷积代替全连接
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class cbam_block(nn.Module):
    def __init__(self, channel, ratio=8, kernel_size=7):
        super(cbam_block, self).__init__()
        self.channelattention = ChannelAttention(channel, ratio=ratio)
        self.spatialattention = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x):
        x = x * self.channelattention(x)
        x = x * self.spatialattention(x)
        return x


class eca_layer(nn.Module):
    """Constructs a ECA module.

    Args:
        channel: Number of channels of the input feature map
        k_size: Adaptive selection of kernel size
    """

    def __init__(self, channel, k_size=3):
        super(eca_layer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: input features with shape [b, c, h, w]
        b, c, h, w = x.size()

        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Two different branches of ECA module
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)

        return x * y.expand_as(x)


class PositionAttentionModule(nn.Module):

    def __init__(self, d_model=512, kernel_size=3, H=7, W=7):
        super().__init__()
        self.cnn = nn.Conv2d(d_model, d_model, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)
        self.pa = ScaledDotProductAttention(d_model, d_k=d_model, d_v=d_model, h=1)

    def forward(self, x):
        bs, c, h, w = x.shape
        y = self.cnn(x)
        y = y.view(bs, c, -1).permute(0, 2, 1)  # bs,h*w,c
        y = self.pa(y, y, y)  # bs,h*w,c
        return y


class ChannelAttentionModule(nn.Module):

    def __init__(self, d_model=512, kernel_size=3, H=7, W=7):
        super().__init__()
        self.cnn = nn.Conv2d(d_model, d_model, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)
        self.pa = SimplifiedScaledDotProductAttention(H * W, h=1)

    def forward(self, x):
        bs, c, h, w = x.shape
        y = self.cnn(x)
        y = y.view(bs, c, -1)  # bs,c,h*w
        y = self.pa(y, y, y)  # bs,c,h*w
        return y


class DAModule(nn.Module):

    def __init__(self, d_model=512, kernel_size=3, H=7, W=7):
        super().__init__()
        self.position_attention_module = PositionAttentionModule(d_model=512, kernel_size=3, H=7, W=7)
        self.channel_attention_module = ChannelAttentionModule(d_model=512, kernel_size=3, H=7, W=7)

    def forward(self, input):
        bs, c, h, w = input.shape
        p_out = self.position_attention_module(input)
        c_out = self.channel_attention_module(input)
        p_out = p_out.permute(0, 2, 1).view(bs, c, h, w)
        c_out = c_out.view(bs, c, h, w)
        return p_out + c_out


class ParallelPolarizedSelfAttention(nn.Module):

    def __init__(self, channel=512):
        super().__init__()
        self.ch_wv = nn.Conv2d(channel, channel // 2, kernel_size=(1, 1))
        self.ch_wq = nn.Conv2d(channel, 1, kernel_size=(1, 1))
        self.softmax_channel = nn.Softmax(1)
        self.softmax_spatial = nn.Softmax(-1)
        self.ch_wz = nn.Conv2d(channel // 2, channel, kernel_size=(1, 1))
        self.ln = nn.LayerNorm(channel)
        self.sigmoid = nn.Sigmoid()
        self.sp_wv = nn.Conv2d(channel, channel // 2, kernel_size=(1, 1))
        self.sp_wq = nn.Conv2d(channel, channel // 2, kernel_size=(1, 1))
        self.agp = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        b, c, h, w = x.size()

        # Channel-only Self-Attention
        channel_wv = self.ch_wv(x)  # bs,c//2,h,w
        channel_wq = self.ch_wq(x)  # bs,1,h,w
        channel_wv = channel_wv.reshape(b, c // 2, -1)  # bs,c//2,h*w
        channel_wq = channel_wq.reshape(b, -1, 1)  # bs,h*w,1
        channel_wq = self.softmax_channel(channel_wq)
        channel_wz = torch.matmul(channel_wv, channel_wq).unsqueeze(-1)  # bs,c//2,1,1
        channel_weight = self.sigmoid(self.ln(self.ch_wz(channel_wz).reshape(b, c, 1).permute(0, 2, 1))).permute(0, 2,
                                                                                                                 1).reshape(
            b, c, 1, 1)  # bs,c,1,1
        channel_out = channel_weight * x

        # Spatial-only Self-Attention
        spatial_wv = self.sp_wv(x)  # bs,c//2,h,w
        spatial_wq = self.sp_wq(x)  # bs,c//2,h,w
        spatial_wq = self.agp(spatial_wq)  # bs,c//2,1,1
        spatial_wv = spatial_wv.reshape(b, c // 2, -1)  # bs,c//2,h*w
        spatial_wq = spatial_wq.permute(0, 2, 3, 1).reshape(b, 1, c // 2)  # bs,1,c//2
        spatial_wq = self.softmax_spatial(spatial_wq)
        spatial_wz = torch.matmul(spatial_wq, spatial_wv)  # bs,1,h*w
        spatial_weight = self.sigmoid(spatial_wz.reshape(b, 1, h, w))  # bs,1,h,w
        spatial_out = spatial_weight * x
        out = spatial_out + channel_out
        return out


class SequentialPolarizedSelfAttention(nn.Module):

    def __init__(self, channel=512):
        super().__init__()
        self.ch_wv = nn.Conv2d(channel, channel // 2, kernel_size=(1, 1))
        self.ch_wq = nn.Conv2d(channel, 1, kernel_size=(1, 1))
        self.softmax_channel = nn.Softmax(1)
        self.softmax_spatial = nn.Softmax(-1)
        self.ch_wz = nn.Conv2d(channel // 2, channel, kernel_size=(1, 1))
        self.ln = nn.LayerNorm(channel)
        self.sigmoid = nn.Sigmoid()
        self.sp_wv = nn.Conv2d(channel, channel // 2, kernel_size=(1, 1))
        self.sp_wq = nn.Conv2d(channel, channel // 2, kernel_size=(1, 1))
        self.agp = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        b, c, h, w = x.size()

        # Channel-only Self-Attention
        channel_wv = self.ch_wv(x)  # bs,c//2,h,w
        channel_wq = self.ch_wq(x)  # bs,1,h,w
        channel_wv = channel_wv.reshape(b, c // 2, -1)  # bs,c//2,h*w
        channel_wq = channel_wq.reshape(b, -1, 1)  # bs,h*w,1
        channel_wq = self.softmax_channel(channel_wq)
        channel_wz = torch.matmul(channel_wv, channel_wq).unsqueeze(-1)  # bs,c//2,1,1
        channel_weight = self.sigmoid(self.ln(self.ch_wz(channel_wz).reshape(b, c, 1).permute(0, 2, 1))).permute(0, 2,
                                                                                                                 1).reshape(
            b, c, 1, 1)  # bs,c,1,1
        channel_out = channel_weight * x

        # Spatial-only Self-Attention
        spatial_wv = self.sp_wv(channel_out)  # bs,c//2,h,w
        spatial_wq = self.sp_wq(channel_out)  # bs,c//2,h,w
        spatial_wq = self.agp(spatial_wq)  # bs,c//2,1,1
        spatial_wv = spatial_wv.reshape(b, c // 2, -1)  # bs,c//2,h*w
        spatial_wq = spatial_wq.permute(0, 2, 3, 1).reshape(b, 1, c // 2)  # bs,1,c//2
        spatial_wq = self.softmax_spatial(spatial_wq)
        spatial_wz = torch.matmul(spatial_wq, spatial_wv)  # bs,1,h*w
        spatial_weight = self.sigmoid(spatial_wz.reshape(b, 1, h, w))  # bs,1,h,w
        spatial_out = spatial_weight * channel_out
        return spatial_out


def upsize(x, scale_factor=2):
    # x = F.interpolate(x, size=e.shape[2:], mode='nearest')
    x = F.interpolate(x, scale_factor=scale_factor, mode='nearest')
    return x


class DecoderBlock(nn.Module):
    def __init__(self,
                 in_channels=512,
                 out_channels=256,
                 kernel_size=3,
                 is_deconv=False,
                 ):
        super().__init__()

        # B, C, H, W -> B, C/4, H, W
        self.conv1 = nn.Conv2d(in_channels, out_channels // 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels // 2)
        self.relu1 = nn.ReLU(inplace=True)

        # B, C/4, H, W -> B, C/4, H, W
        '''
        if is_deconv == True:
            self.deconv2 = nn.ConvTranspose2d(in_channels // 4,
                                              in_channels // 4,
                                              3,
                                              stride=2,
                                              padding=1,
                                              output_padding=conv_padding,bias=False)
        else:
            self.deconv2 = nn.Upsample(scale_factor=2,**up_kwargs)
        '''
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels // 2)
        self.relu2 = nn.ReLU(inplace=True)

        # B, C/4, H, W -> B, C, H, W
        self.conv3 = nn.Conv2d(out_channels // 2, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm3 = nn.BatchNorm2d(out_channels)
        self.relu3 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = torch.cat(x, 1)
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.relu2(x)
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.relu3(x)
        return x


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride, padding=0):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, bias=False)  # verify bias false
        self.bn = nn.BatchNorm2d(out_planes,
                                 eps=0.001,  # value found in tensorflow
                                 momentum=0.1,  # default pytorch value
                                 affine=True)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class ResNext50UnetPlus(nn.Module):
    def __init__(self,
                 num_class,
                 backbone='resnet',
                 num_channels=3,
                 is_deconv=False,
                 decoder_kernel_size=3,
                 ):
        super().__init__()

        filters = [64, 128, 256, 512, 1024]
        if backbone == 'vgg':
            self.vgg = VGG16()

        elif backbone == 'resnet':
            resnet = resnet34(pretrained=True)

            self._up_kwargs = {'mode': 'bilinear', 'align_corners': True}

            self.firstconv = resnet.conv1
            # assert num_channels == 3, "num channels not used now. to use changle first conv layer to support num channels other then 3"
            # try to use 8-channels as first input
            # if num_channels == 3:
            #     self.firstconv = resnet.conv1
            # else:
            #     self.firstconv = nn.Conv2d(num_channels, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3),bias=False)

            self.firstbn = resnet.bn1
            self.firstrelu = resnet.relu
            self.firstmaxpool = resnet.maxpool

            self.encoder1 = resnet.layer1
            self.encoder2 = resnet.layer2
            self.encoder3 = resnet.layer3
            self.encoder4 = resnet.layer4
        else:
            self.unet = UNet()
        self.mix = nn.Parameter(torch.FloatTensor(5))
        self.mix.data.fill_(1)

        # aspp--------------
        self.aspp_bridge4 = ASPP(filters[3], filters[4])
        self.aspp_bridge3 = ASPP(filters[2], filters[3])
        self.aspp_bridge2 = ASPP(filters[1], filters[2])
        self.aspp_bridge1 = ASPP(filters[0], filters[1])

        self.ASPP_e3 = nn.Sequential(
            ASPP(filters[1], filters[2]),
            nn.MaxPool2d(2, 2)
        )

        self.ASPP_e4 = nn.Sequential(
            ASPP(filters[2], filters[3]),
            nn.MaxPool2d(2, 2)
        )

        # Decoder
        self.decoder0_1 = DecoderBlock(in_channels=128,
                                       out_channels=64,
                                       kernel_size=decoder_kernel_size,
                                       is_deconv=is_deconv)

        self.decoder1_1 = DecoderBlock(in_channels=192,
                                       out_channels=64,
                                       kernel_size=decoder_kernel_size,
                                       is_deconv=is_deconv)
        self.decoder0_2 = DecoderBlock(in_channels=64 + 64 + 64,
                                       out_channels=64,
                                       kernel_size=decoder_kernel_size,
                                       is_deconv=is_deconv)

        self.decoder2_1 = DecoderBlock(in_channels=384,
                                       out_channels=128,
                                       kernel_size=decoder_kernel_size,
                                       is_deconv=is_deconv)
        self.decoder1_2 = DecoderBlock(in_channels=256,
                                       out_channels=128,
                                       kernel_size=decoder_kernel_size,
                                       is_deconv=is_deconv)
        self.decoder0_3 = DecoderBlock(in_channels=64 + 64 + 64 + 128,
                                       out_channels=128,
                                       kernel_size=decoder_kernel_size,
                                       is_deconv=is_deconv)

        self.decoder3_1 = DecoderBlock(in_channels=768,
                                       out_channels=256,
                                       kernel_size=decoder_kernel_size,
                                       is_deconv=is_deconv)
        self.decoder2_2 = DecoderBlock(in_channels=512,
                                       out_channels=256,
                                       kernel_size=decoder_kernel_size,
                                       is_deconv=is_deconv)
        self.decoder1_3 = DecoderBlock(in_channels=512,
                                       out_channels=256,
                                       kernel_size=decoder_kernel_size,
                                       is_deconv=is_deconv)
        self.decoder0_4 = DecoderBlock(in_channels=64 + 64 + 64 + 128 + 256,
                                       out_channels=256,
                                       kernel_size=decoder_kernel_size,
                                       is_deconv=is_deconv)

        self.logit1 = nn.Conv2d(64, num_class, kernel_size=1)
        self.logit2 = nn.Conv2d(64, num_class, kernel_size=1)
        self.logit3 = nn.Conv2d(128, num_class, kernel_size=1)
        self.logit4 = nn.Conv2d(256, num_class, kernel_size=1)
        # self.con1 = nn.Conv2d( 64,num_class, kernel_size=1)
        self.con2 = nn.Conv2d(128, 64, kernel_size=1)
        self.con3 = nn.Conv2d(256, 128, kernel_size=1)
        self.con4 = nn.Conv2d(512, 256, kernel_size=1)

        #####eca#####
        # self.cbam1=cbam_block()
        self.eca1 = eca_layer(64)
        self.eca2 = eca_layer(64)
        self.eca3 = eca_layer(128)
        self.eca4 = eca_layer(256)
        self.eca5 = eca_layer(512)
        self.eca_backbone1 = cbam_block(64)
        self.eca_backbone2 = cbam_block(64)
        self.eca_backbone3 = cbam_block(128)
        self.eca_backbone4 = cbam_block(256)
        self.backbone = backbone

    def forward(self, x):
        input_size = (x.size()[2], x.size()[3])
        _, _, H, W = x.shape
        # stem
        if self.backbone == 'resnet':
            x = self.firstconv(x)  # subsample
            x = self.firstbn(x)
            x_ = self.firstrelu(x)

            # Encoder
            x = self.firstmaxpool(x_)  # 64
            x = self.eca1(x)
            x = self.eca_backbone1(x)

            e1_ = self.encoder1(x)  # 64
            e1 = self.eca2(e1_)

            e1_ = self.eca_backbone2(e1_)
            e2_ = self.encoder2(e1_)  # 128
            e2 = self.eca3(e2_)
            e2_ = self.eca_backbone3(e2_)

            # e3_ = self.encoder3(e2_)  #256
            # 把原来的编码器的第三层改成aspp加下采样
            e3_ = self.ASPP_e3(e2_)

            e3 = self.eca4(e3_)
            e3_ = self.eca_backbone4(e3_)

            # e4_ = self.encoder4(e3_)  #512
            e4_ = self.ASPP_e4(e3_)  # 把原来的编码器的第三层改成aspp加下采样

            e4 = self.eca5(e4_)
        elif self.backbone == 'vgg':
            x_, e1, e2, e3, e4 = self.vgg(x)

            e1 = self.con2(e1)

            e2 = self.con3(e2)

            # e3=self.con4(e3)
            e3 = self.ASPP_e3(e2)  # 把原来的编码器的第三层改成aspp

            e1 = self.eca2(e1)
            e2 = self.eca3(e2)
            e3 = self.eca4(e3)

            # e4=self.eca5(e4)
            e4 = self.ASPP_e4(e3)
            e4 = self.dowm(e4)
            # print(x_.shape)
            # print(e1.shape)
            # print(e2.shape)
            # print(e3.shape)
            # print(e4.shape)


        else:
            x_, e1, e2, e3, e4 = self.unet(x)
            e3 = self.ASPP_e3(e2)
            e4 = self.ASPP_e4(e3)

        # --------Unet Plus Plus Decoder----------------------------------------------

        x0_0 = x_
        x1_0 = e1
        # print(x0_0.shape, x1_0.shape)  #64 128 128
        x0_1 = self.decoder0_1([x0_0, upsize(x1_0)])  # 256 256

        x2_0 = e2
        x1_1 = self.decoder1_1([x1_0, upsize(x2_0)])
        # print(x0_0.shape, x0_1.shape, x1_1.shape)
        x0_2 = self.decoder0_2([x0_0, x0_1, upsize(x1_1)])

        x3_0 = e3
        # print(x3_0.shape)

        # print(x3_0.shape)
        x2_1 = self.decoder2_1([x2_0, upsize(x3_0)])
        x1_2 = self.decoder1_2([x1_0, x1_1, upsize(x2_1)])
        x0_3 = self.decoder0_3([x0_0, x0_1, x0_2, upsize(x1_2)])

        x4_0 = e4
        # print(x4_0.shape)

        # print(x4_0.shape)
        x3_1 = self.decoder3_1([x3_0, upsize(x4_0)])
        x2_2 = self.decoder2_2([x2_0, x2_1, upsize(x3_1)])
        x1_3 = self.decoder1_3([x1_0, x1_1, x1_2, upsize(x2_2)])
        x0_4 = self.decoder0_4([x0_0, x0_1, x0_2, x0_3, upsize(x1_3)])

        logit1 = self.logit1(x0_1)
        logit2 = self.logit2(x0_2)
        logit3 = self.logit3(x0_3)
        logit4 = self.logit4(x0_4)
        # print(self.mix)
        logit = self.mix[1] * logit1 + self.mix[2] * logit2 + self.mix[3] * logit3 + self.mix[4] * logit4
        logit = F.interpolate(logit, size=(H, W), mode='bilinear', align_corners=False)

        return logit
