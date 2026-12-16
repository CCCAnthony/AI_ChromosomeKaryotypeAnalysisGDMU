import torch.nn as nn
import torch



#定义层结构

#对应的是18和34层版的残差结构
class BasicBlock(nn.Module):
    expansion = 1#该参数的含义是：残差结构中主分支采用卷积核个数是否发生变化
                 #由于18和34层的第一层和第二层卷积结构的卷积核个数不变，这里expansion置1
 

    # 1） 定义初始函数

    #这里定义了残差所需要的一系列层结构
    def __init__(self, in_channel, out_channel, stride=1, downsample=None, **kwargs):# 参数downsample表示虚线那个（降维作用） #stride为1时高宽不变相当于18和34版的实线部分的操作，stride为2时对应虚线部分的残差结构
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel,
                               kernel_size=3, stride=stride, padding=1, bias=False)
                               #batch normalization的偏置为0，所以这里的bias=False
        self.bn1 = nn.BatchNorm2d(out_channel)#self.bn1的输入矩阵的深度是self.conv1输出矩阵的深度out_channel
        self.relu = nn.ReLU()#定义激活函数

        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.downsample = downsample


    # 2） 定义正向传播过程

    def forward(self, x):
        identity = x#捷径那个分支上的输出值
        if self.downsample is not None:#如果没有输入下采样函数
            identity = self.downsample(x)#就对应实线（18和34版）的残差结构

        #主支线上的输出
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity#将第二层的输出加上捷径分支的输出后再进入relu激活函数
        out = self.relu(out)

        return out




#这是50，101，152层残差结构
class Bottleneck(nn.Module):
    """
    注意：原论文中，在虚线残差结构的主分支上，第一个1x1卷积层的步距是2，第二个3x3卷积层步距是1。
    但在pytorch官方实现过程中是第一个1x1卷积层的步距是1，第二个3x3卷积层步距是2，
    这么做的好处是能够在top1上提升大概0.5%的准确率。
    可参考Resnet v1.5 https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch
    """
    expansion = 4#第三层卷积核个数是第一（二）层的4倍（第1、2层卷积核个数是相同的）


    # 1） 定义初始化函数
    def __init__(self, in_channel, out_channel, stride=1, downsample=None,
                 groups=1, width_per_group=64):
        super(Bottleneck, self).__init__()

        width = int(out_channel * (width_per_group / 64.)) * groups

        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=width,
                               kernel_size=1, stride=1, bias=False)  # squeeze channels  #这里的out_channel指的是第二（一）层的out_channel
        self.bn1 = nn.BatchNorm2d(width)
        # -----------------------------------------
        self.conv2 = nn.Conv2d(in_channels=width, out_channels=width, groups=groups,
                               kernel_size=3, stride=stride, bias=False, padding=1)
        self.bn2 = nn.BatchNorm2d(width)
        # -----------------------------------------
        self.conv3 = nn.Conv2d(in_channels=width, out_channels=out_channel*self.expansion,
                               kernel_size=1, stride=1, bias=False)  # unsqueeze channels
        self.bn3 = nn.BatchNorm2d(out_channel*self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample


     # 2） 定义正向传播过程
    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += identity
        out = self.relu(out)

        return out

#定义整个ResNet网络
class ResNet(nn.Module):

    def __init__(self,
                 block,
                 blocks_num,
                 num_classes=6,#1000,
                 include_top=True,
                 groups=1,
                 width_per_group=64):#block指的是残差结构，num_classes指训练集的分类个数
        super(ResNet, self).__init__()
        self.include_top = include_top
        self.in_channel = 64

        self.groups = groups
        self.width_per_group = width_per_group
#--------------------------这个部分建议反复看，编程思维值得学习！-----------------------------
        self.conv1 = nn.Conv2d(3, self.in_channel, kernel_size=7, stride=2,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channel)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, blocks_num[0])#conv2_x
        self.layer2 = self._make_layer(block, 128, blocks_num[1], stride=2)#conv3_x
        self.layer3 = self._make_layer(block, 256, blocks_num[2], stride=2)#conv4_x
        self.layer4 = self._make_layer(block, 512, blocks_num[3], stride=2)#conv5_x
        if self.include_top:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # output size = (1, 1) #自适应平均池化下采样
            self.fc = nn.Linear(512 * block.expansion, num_classes)

        #对卷积层进行初始化操作
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _make_layer(self, block, channel, block_num, stride=1):#channel指残差结构中卷积层1所使用卷积核的个数 #block_num指该层一共用了多少个残差结构
        downsample = None
        if stride != 1 or self.in_channel != channel * block.expansion:#判断是50、101、152版将跳过此处
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel, channel * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channel * block.expansion))
#----------------------------------------------------------------------------------
        layers = []
        layers.append(block(self.in_channel,
                            channel,
                            downsample=downsample,
                            stride=stride,
                            groups=self.groups,
                            width_per_group=self.width_per_group))#将第一层残差结构添加进去
        self.in_channel = channel * block.expansion

        for _ in range(1, block_num):#将剩下的实线残差结构加进去，因为无论是哪个版本，conv3到conv5所用的残差结构都是实线版
            layers.append(block(self.in_channel,
                                channel,
                                groups=self.groups,
                                width_per_group=self.width_per_group))#channel指残差结构主分支上第一层卷积的卷积核个数

        return nn.Sequential(*layers)#将列表转换成非关键字参数传入nn.Sequential函数，实现将各层组合在一起并返回



#定义正向传播过程
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)#conv2_x
        x = self.layer2(x)#conv3_x
        x = self.layer3(x)#conv4_x
        x = self.layer4(x)#conv5_x

        if self.include_top:
            x = self.avgpool(x)#平均池化下采样
            x = torch.flatten(x, 1)#展平
            x = self.fc(x)#全连接

        return x#ResNet整个网络的输出


def resnet34(num_classes=1000, include_top=True):#def resnet34(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet34-333f7ec4.pth
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet50(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet50-19c8e357.pth
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet101(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet101-5d3b4d8f.pth
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, include_top=include_top)


def resnext50_32x4d(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnext50_32x4d-7cdf4587.pth
    groups = 32
    width_per_group = 4
    return ResNet(Bottleneck, [3, 4, 6, 3],
                  num_classes=num_classes,
                  include_top=include_top,
                  groups=groups,
                  width_per_group=width_per_group)


def resnext101_32x8d(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnext101_32x8d-8ba56ff5.pth
    groups = 32
    width_per_group = 8
    return ResNet(Bottleneck, [3, 4, 23, 3],
                  num_classes=num_classes,
                  include_top=include_top,
                  groups=groups,
                  width_per_group=width_per_group)
