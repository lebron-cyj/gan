
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torch.autograd import Variable
from torch.nn import Softmax
import functools
from torch.nn import init

def encoder(gpu_ids=[]):
    decoder = None
    decoder = Decoder()
    if len(gpu_ids) > 0:
        decoder.cuda(gpu_ids[0])
    return decoder

def encoder_B2A(gpu_ids=[]):
    """创建从HE染色到多光谱的生成器（输出8通道）"""
    decoder = None
    decoder = Decoder_B2A()
    if len(gpu_ids) > 0:
        decoder.cuda(gpu_ids[0])
    return decoder

def encoder_3ch(gpu_ids=[]):
    """创建接受3通道输入并输出3通道的生成器 - 使用ResNet架构"""
    decoder = None
    decoder = Decoder_3ch(gpu_ids=gpu_ids)
    if len(gpu_ids) > 0:
        decoder.cuda(gpu_ids[0])
    return decoder
def decode(gpu_ids=[]):
     decoder = None
     decoder = Discriminator(gpu_ids=gpu_ids)
     if len(gpu_ids) > 0:
         decoder.cuda(gpu_ids[0])
     return decoder
class ConvBlock(nn.Module):
    def __init__(self,in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
        self.relu = nn.PReLU()
        self.bn = nn.InstanceNorm2d(out_channels)
    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)
        return out

class ConvBlock_downsample(nn.Module):
    def __init__(self,in_channels, out_channels):
        super(ConvBlock_downsample, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, padding_mode='replicate')
        self.relu = nn.PReLU()
        self.bn = nn.InstanceNorm2d(out_channels)
    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)
        return out
class ConvBlock_Res(nn.Module):
    def __init__(self,in_channels, out_channels,div,reduction):
        super(ConvBlock_Res, self).__init__()
        self.conv1 = ConvBlock(in_channels,in_channels)
        self.conv2 = ConvBlock(in_channels, in_channels)

        #self.conv3 = ConvBlock(in_channels*4, in_channels*4)
        self.conv_down = ConvBlock_downsample(in_channels, out_channels)
    def forward(self, x):
        out1 = self.conv1(x)
        out2 = self.conv2(out1)
        #out3 = self.conv3(out2)
        out4 = self.conv_down(out2)
        return out4
    
class ConvBlock_Up_Res(nn.Module):
    def __init__(self,in_channels, out_channels):
        super(ConvBlock_Up_Res, self).__init__()
        self.conv1 = ConvBlock(in_channels,in_channels)
        self.conv2 = ConvBlock(in_channels*2, out_channels)
    def forward(self, x):
        out1 = self.conv1(x)
        out1 = torch.cat([out1,x],1)
        out2 = self.conv2(out1)
        return out2

class ConvBlock_fusion(nn.Module):
    def __init__(self,in_channels, out_channels):
        super(ConvBlock_fusion, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
        self.relu = nn.PReLU()
        self.relu1 = nn.PReLU()
        self.bn = nn.InstanceNorm2d(in_channels)
        self.bn1 = nn.InstanceNorm2d(out_channels)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
        self.conv3 = ConvBlock(in_channels, out_channels)
    def forward(self, x):
        out1 = self.conv1(x)
        out1 = self.bn(out1)
        out1 = self.relu(out1)
        fusion = self.conv2(out1)
        fusion = self.bn1(fusion)
        fusion = self.relu1(fusion)
        fusion = self.conv3(fusion)
        return fusion
class ConvBlock_fusion_out(nn.Module):
    def __init__(self,in_channels, out_channels):
        super(ConvBlock_fusion_out, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
        self.tanh = nn.PReLU()
        self.relu = nn.PReLU()
        self.bn = nn.InstanceNorm2d(in_channels)
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
    def forward(self, x):
        out1 = self.conv1(x)
        out1 = self.bn(out1)
        out1 = self.relu(out1)
        fusion = self.conv2(out1)
        return fusion
class CustomUpsampleLayer(nn.Module):
    def __init__(self, target_size = (1600,1600)):
        super(CustomUpsampleLayer,self).__init__()
        self.target_size = target_size
    def forward(self,x):
        return F.interpolate(x, size = self.target_size, mode='bicubic', align_corners = False)
    
class Decoder(nn.Module):
    def __init__(self, batch_size = 1):
        super(Decoder,self).__init__()

        self.conv_v_5 = ConvBlock_Res(8, 32,div=1,reduction=1)
        self.conv_v_6 = ConvBlock_Res(32, 64,div=2,reduction=2)
        self.conv_v_7 = ConvBlock_Res(64, 128,div=4,reduction=4)
        self.conv_v_8 = ConvBlock_Res(128,256,div=8,reduction=8)
        self.conv_v_9 = ConvBlock_Res(256,512,div=16,reduction=16)
        self.Upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv_up5 = ConvBlock_fusion(512, 256)
        self.conv_up6 = ConvBlock_fusion(256*2, 128)
        self.conv_up7 = ConvBlock_fusion(128*2, 64)
        self.conv_up8 = ConvBlock_fusion(64*2, 32)
        self.conv_up9 = ConvBlock_fusion_out(32*2, 3)
        # self.param_encoder = nn.Sequential(
        # nn.Linear(2*8, 1024),
        # nn.ReLU(),
        # nn.Linear(1024, 131072)
        # )
        # # 融合层
        # self.fc = nn.Linear(512 + 128, 1024)
        # self.output = nn.Linear(1024, 512)  # 假设输出是RGB图像的三个通道
    def forward(self, b1, b2, b3, b4, b5,b6,b7,b8, wavelength, aperture):
        # self.aperture = torch.tensor(aperture, dtype=torch.float32)
        # self.wavelength = torch.tensor(wavelength, dtype=torch.float32)
        # # self.aperture = torch.unsqueeze(self.aperture, 0)
        # # self.wavelength = torch.unsqueeze(self.wavelength, 0)
        # # print()
        # self.optic_params = torch.cat([self.aperture, self.wavelength], dim = 1)

        inp = torch.cat([b1, b2, b3, b4, b5,b6,b7,b8],1)
        v_1 = self.conv_v_5(inp)
        v_2 = self.conv_v_6(v_1)
        v_3 = self.conv_v_7(v_2)
        v_4 = self.conv_v_8(v_3)
        v_5 = self.conv_v_9(v_4)
        # param_features = self.param_encoder(self.optic_params)
        # param_features_expanded = param_features.unsqueeze(-1).unsqueeze(-1)  # 在最后两个维度上扩展
        # param_features_expanded = param_features_expanded.reshape(-1, 128, 32, 32)  # 根据 v_5 的形状进行扩展
        # combined = torch.cat((v_5, param_features_expanded), dim=1).reshape(1024,640)
        # combined = torch.relu(self.fc(combined))
        # inter_output = torch.sigmoid(self.output(combined)).reshape(1,512,32,32)
        
        r_gb_up_out1 = self.Upsample(v_5)
        r_gb_up_out1 = self.conv_up5(r_gb_up_out1)
        r_gb_up_out1 = torch.cat([r_gb_up_out1,v_4],1)
        r_gb_up_out2 = self.Upsample(r_gb_up_out1)
        r_gb_up_out2 = self.conv_up6(r_gb_up_out2)
        r_gb_up_out2 = torch.cat([r_gb_up_out2, v_3],1)
        r_gb_up_out3 = self.Upsample(r_gb_up_out2)
        r_gb_up_out3 = self.conv_up7(r_gb_up_out3)
        r_gb_up_out3 = torch.cat([r_gb_up_out3,v_2],1)
        r_gb_up_out4 = self.Upsample(r_gb_up_out3)
        r_gb_up_out4 = self.conv_up8(r_gb_up_out4)
        r_gb_up_out4 = torch.cat([r_gb_up_out4,v_1], 1)
        r_gb_up_out5 = self.Upsample(r_gb_up_out4)
        result = self.conv_up9(r_gb_up_out5)
        return result

class Decoder_B2A(nn.Module):
    """从HE染色(3通道)生成多光谱图像(8通道)的生成器"""
    def __init__(self, batch_size = 1):
        super(Decoder_B2A,self).__init__()

        # 输入是8通道（3通道扩展+5个全0通道），但实际有效信息只有3通道
        self.conv_v_5 = ConvBlock_Res(8, 32,div=1,reduction=1)
        self.conv_v_6 = ConvBlock_Res(32, 64,div=2,reduction=2)
        self.conv_v_7 = ConvBlock_Res(64, 128,div=4,reduction=4)
        self.conv_v_8 = ConvBlock_Res(128,256,div=8,reduction=8)
        self.conv_v_9 = ConvBlock_Res(256,512,div=16,reduction=16)
        self.Upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv_up5 = ConvBlock_fusion(512, 256)
        self.conv_up6 = ConvBlock_fusion(256*2, 128)
        self.conv_up7 = ConvBlock_fusion(128*2, 64)
        self.conv_up8 = ConvBlock_fusion(64*2, 32)
        # 输出8通道而不是3通道
        self.conv_up9 = ConvBlock_fusion_out(32*2, 8)
        
    def forward(self, b1, b2, b3, b4, b5,b6,b7,b8, wavelength, aperture):
        inp = torch.cat([b1, b2, b3, b4, b5,b6,b7,b8],1)
        v_1 = self.conv_v_5(inp)
        v_2 = self.conv_v_6(v_1)
        v_3 = self.conv_v_7(v_2)
        v_4 = self.conv_v_8(v_3)
        v_5 = self.conv_v_9(v_4)
        
        r_gb_up_out1 = self.Upsample(v_5)
        r_gb_up_out1 = self.conv_up5(r_gb_up_out1)
        r_gb_up_out1 = torch.cat([r_gb_up_out1,v_4],1)
        r_gb_up_out2 = self.Upsample(r_gb_up_out1)
        r_gb_up_out2 = self.conv_up6(r_gb_up_out2)
        r_gb_up_out2 = torch.cat([r_gb_up_out2, v_3],1)
        r_gb_up_out3 = self.Upsample(r_gb_up_out2)
        r_gb_up_out3 = self.conv_up7(r_gb_up_out3)
        r_gb_up_out3 = torch.cat([r_gb_up_out3,v_2],1)
        r_gb_up_out4 = self.Upsample(r_gb_up_out3)
        r_gb_up_out4 = self.conv_up8(r_gb_up_out4)
        r_gb_up_out4 = torch.cat([r_gb_up_out4,v_1], 1)
        r_gb_up_out5 = self.Upsample(r_gb_up_out4)
        result = self.conv_up9(r_gb_up_out5)  # 输出8通道
        return result

class ResnetBlock(nn.Module):
    """ResNet块，用于生成器"""
    def __init__(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, use_dropout, use_bias)

    def build_conv_block(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias), norm_layer(dim), nn.ReLU(True)]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]

        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias), norm_layer(dim)]

        return nn.Sequential(*conv_block)

    def forward(self, x):
        out = x + self.conv_block(x)
        return out


class ResnetGenerator(nn.Module):
    """ResNet生成器，标准的CycleGAN生成器架构"""
    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=9, norm_layer=nn.InstanceNorm2d, 
                 use_dropout=False, padding_type='reflect', gpu_ids=[]):
        assert(n_blocks >= 0)
        super(ResnetGenerator, self).__init__()
        self.gpu_ids = gpu_ids
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=use_bias),
                 norm_layer(ngf),
                 nn.ReLU(True)]

        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2**i
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=use_bias),
                      norm_layer(ngf * mult * 2),
                      nn.ReLU(True)]

        mult = 2**n_downsampling
        for i in range(n_blocks):
            model += [ResnetBlock(ngf * mult, padding_type=padding_type, norm_layer=norm_layer, 
                                  use_dropout=use_dropout, use_bias=use_bias)]

        for i in range(n_downsampling):
            mult = 2**(n_downsampling - i)
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                         kernel_size=3, stride=2, padding=1, output_padding=1, bias=use_bias),
                      norm_layer(int(ngf * mult / 2)),
                      nn.ReLU(True)]
        model += [nn.ReflectionPad2d(3)]
        model += [nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0)]
        model += [nn.Tanh()]  # 使用tanh将输出限制在[-1, 1]

        self.model = nn.Sequential(*model)
        
        # 初始化权重
        self.init_weights()

    def init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.weight is not None:
                    init.normal_(m.weight.data, 0.0, 0.02)
                if m.bias is not None:
                    init.constant_(m.bias.data, 0.0)
            elif isinstance(m, nn.ConvTranspose2d):
                if m.weight is not None:
                    init.normal_(m.weight.data, 0.0, 0.02)
                if m.bias is not None:
                    init.constant_(m.bias.data, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None:
                    init.normal_(m.weight.data, 1.0, 0.02)
                if m.bias is not None:
                    init.constant_(m.bias.data, 0.0)

    def forward(self, input):
        if len(self.gpu_ids) and isinstance(input.data, torch.cuda.FloatTensor):
            return nn.parallel.data_parallel(self.model, input, self.gpu_ids)
        else:
            return self.model(input)


class Decoder_3ch(nn.Module):
    """接受3通道输入并输出3通道的生成器 - 使用ResNet架构"""
    def __init__(self, batch_size=1, gpu_ids=[]):
        super(Decoder_3ch, self).__init__()
        # 使用标准的ResNet生成器架构
        self.model = ResnetGenerator(input_nc=3, output_nc=3, ngf=64, n_blocks=9, 
                                     norm_layer=nn.InstanceNorm2d, gpu_ids=gpu_ids)
        
    def forward(self, input_tensor):
        """接受3通道输入tensor (B, 3, H, W)"""
        return self.model(input_tensor)
    
# class Coder(nn.Module):
#     def __init__(self, gpu = [] ):
#         super(Coder, self).__init__()
#         self.gpu_ids = gpu
#         self.model = Decoder(batch_size = 2)
#     def forward(self, b420, b460, b540, b660, b780,b860,b900,wavelength, aperture):
#         inp = torch.cat([b420, b460, b540, b660, b780,b860,b900],1)
#         output = nn.parallel.data_parallel(self.model, inp, self.gpu_ids)
#         return output
class NLayerDiscriminator(nn.Module):
    """PatchGAN判别器，标准的CycleGAN判别器架构"""
    def __init__(self, input_nc=3, ndf=64, n_layers=3, norm_layer=nn.InstanceNorm2d, 
                 use_sigmoid=False, gpu_ids=[], use_parallel=True):
        super(NLayerDiscriminator, self).__init__()
        self.gpu_ids = gpu_ids
        self.use_parallel = use_parallel
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        kw = 4
        padw = int(np.ceil((kw-1)/2))
        sequence = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, True)
        ]

        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                          kernel_size=kw, stride=2, padding=padw, bias=use_bias),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True)
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                      kernel_size=kw, stride=1, padding=padw, bias=use_bias),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True)
        ]

        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]

        if use_sigmoid:
            sequence += [nn.Sigmoid()]

        self.model = nn.Sequential(*sequence)
        
        # 初始化权重
        self.init_weights()

    def init_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.weight is not None:
                    init.normal_(m.weight.data, 0.0, 0.02)
                if m.bias is not None:
                    init.constant_(m.bias.data, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None:
                    init.normal_(m.weight.data, 1.0, 0.02)
                if m.bias is not None:
                    init.constant_(m.bias.data, 0.0)

    def forward(self, input):
        if len(self.gpu_ids) and isinstance(input.data, torch.cuda.FloatTensor) and self.use_parallel:
            return nn.parallel.data_parallel(self.model, input, self.gpu_ids)
        else:
            return self.model(input)


class Discriminator(nn.Module):
    """兼容旧接口的判别器包装器"""
    def __init__(self, input_nc=3, ndf=64, n_layers=3, norm_layer=nn.InstanceNorm2d, 
                 use_sigmoid=False, gpu_ids=[0], use_parallel=True):
        super(Discriminator, self).__init__()
        # 使用更深的判别器（n_layers=3对应70x70 PatchGAN）
        # 对于1024x1024图像，使用n_layers=4可以获得更好的效果
        self.model = NLayerDiscriminator(input_nc=input_nc, ndf=ndf, n_layers=4, 
                                        norm_layer=norm_layer, use_sigmoid=use_sigmoid, 
                                        gpu_ids=gpu_ids, use_parallel=use_parallel)
        self.gpu_ids = gpu_ids
        self.use_parallel = use_parallel

    def forward(self, input):
        return self.model(input)





