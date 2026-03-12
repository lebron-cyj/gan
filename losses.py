
import torch
import torch.nn as nn
from torch.nn import init
import functools
import torch.autograd as autograd
import numpy as np
import torchvision.models as models
from torch.autograd import Variable
import os
# 统一GPU配置 - 从配置文件读取
import gpu_config  # 这会自动设置 CUDA_VISIBLE_DEVICES
###############################################################################
# Functions
###############################################################################


        

class PerceptualLoss():
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        mean = np.array([.485, .456, .406])
        self.mean = torch.FloatTensor(mean[None, :, None, None]).cuda()
        std = np.array([.229, .224, .225])
        self.std = torch.FloatTensor(std[None, :, None, None]).cuda()
        #self.ssim = pytorch_ssim.SSIM()
        self.criterion = nn.L1Loss()
    def contentFunc(self):
        conv_3_2_layer = 14
        cnn = models.vgg19(pretrained=True).features
        cnn = cnn.cuda()
        model = nn.Sequential()
        model = model.cuda()
        for i, layer in enumerate(list(cnn)):
            print(str(i), layer)
            model.add_module(str(i), layer)
            if i == conv_3_2_layer:
                break
        return model

        
    def gram_matrix(self, input):
        a, b, c, d = input.size()
        features = input.view(a * b, c * d)  # resise F_XL into \hat F_XL
        G = torch.mm(features, features.t())  # compute the gram product
        return G.div(a * b * c * d)

    def normalize(self, x):
        x = x - self.mean
        x = x / self.std
        return x

    def forward(self, fakeIm, realIm):
        realIm = realIm.detach()
        # 确保fakeIm和realIm的尺寸一致
        if fakeIm.shape != realIm.shape:
            # 将fakeIm resize到realIm的尺寸
            fakeIm = torch.nn.functional.interpolate(fakeIm, size=(realIm.shape[2], realIm.shape[3]), 
                                                      mode='bilinear', align_corners=False)
        loss = self.criterion(realIm, fakeIm) 
        loss =  loss
        # 降低感知损失的权重，避免过度约束
        return loss  # 不再乘以10，让调用者控制权重

    
class GANLoss(nn.Module):
    def __init__(self, use_l1=False, target_real_label=1.0, target_fake_label=0.0, tensor=torch.FloatTensor):
        super(GANLoss, self).__init__()
        self.real_label = target_real_label
        self.fake_label = target_fake_label
        self.real_label_var = None
        self.fake_label_var = None
        self.Tensor = tensor
        self.target_tensor = None
        if use_l1:
            self.loss = nn.L1Loss()
        else:
            self.loss = nn.BCELoss()

    def get_target_tensor(self, input, target_is_real):
        if target_is_real:
            create_label = (self.real_label_var is None) or (self.real_label_var.numel() != input.numel())
            if create_label:
                real_tensor = self.Tensor(input.size()).fill_(self.real_label)
                self.real_label_var = Variable(real_tensor, requires_grad=False)
            self.target_tensor = self.real_label_var
        else:
            create_label = (self.fake_label_var is None) or (self.fake_label_var.numel() != input.numel())
            if create_label:
                fake_tensor = self.Tensor(input.size()).fill_(self.fake_label)
                self.fake_label_var = Variable(fake_tensor, requires_grad=False)
                self.target_tensor = self.fake_label_var
        return self.target_tensor

    def __call__(self, input, target_is_real):
        target_tensor = self.get_target_tensor(input, target_is_real)
        return self.loss(input, self.target_tensor)
class ESRGanLoss(nn.Module):
    def __init__(self,use_BCE = False):
        super(ESRGanLoss, self).__init__()
    def initialize(self, opt,tensor = torch.FloatTensor):
        self.criterionGAN = nn.BCEWithLogitsLoss()
    def get_g_loss(self, net, fakeB, realB, Tensor = torch.FloatTensor):
        self.pred_real = net.forward(realB.detach())
        self.pred_real = self.pred_real.detach()
        self.pred_fake = net.forward(fakeB)
        self.valid = Variable(Tensor(np.ones((self.pred_real.shape))),requires_grad = False).cuda()
        self.fake = Variable(Tensor(np.zeros((self.pred_fake.shape))),requires_grad = False).cuda()
        return (self.criterionGAN(self.pred_fake - self.pred_real.mean(0,keepdim=True),self.valid) + self.criterionGAN(self.pred_real - self.pred_fake.mean(0,keepdim=True),self.valid)) * 0.5
    def get_loss(self,net, fakeB, realB, Tensor = torch.FloatTensor):
        self.pred_real = net.forward(realB.detach())
        self.pred_real = self.pred_real.detach()
        self.pred_fake = net.forward(fakeB)
        self.valid = Variable(Tensor(np.ones((self.pred_real.shape))),requires_grad = False).cuda()
        #self.valid = self.valid.to(device=torch.device("cuda:2"))
        self.fake = Variable(Tensor(np.zeros((self.pred_fake.shape))),requires_grad = False).cuda()
        #self.fake = self.valid.to(device=torch.device("cuda:2"))
        self.loss_D_real = self.criterionGAN(self.pred_real - self.pred_fake.mean(0,keepdim=True), self.valid)      
        self.loss_D_fake = self.criterionGAN(self.pred_fake - self.pred_real.mean(0,keepdim=True), self.fake)
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        return self.loss_D
class DiscLoss():
    def name(self):
        return 'DiscLoss'

    def initialize(self, opt, tensor):
        self.criterionGAN = nn.L1Loss()


    def get_g_loss(self,net, fakeB, real):
        # First, G(A) should fake the discriminator
        pred_fake = net.forward(fakeB)
        self.valid = Variable(torch.FloatTensor(torch.ones((pred_fake.shape))),requires_grad = False).cuda()
        return self.criterionGAN(pred_fake, self.valid)

    def get_loss(self, net, fakeB, realB):
        # Fake
        # stop backprop to the generator by detaching fake_B
        # Generated Image Disc Output should be close to zero
        self.pred_fake = net.forward(fakeB.detach())
        self.pred_real = net.forward(realB)
        self.valid = Variable(torch.FloatTensor(torch.ones((self.pred_real.shape))),requires_grad = False).cuda()
        self.fake = Variable(torch.FloatTensor(torch.zeros((self.pred_fake.shape))),requires_grad = False).cuda()
        self.loss_D_fake = self.criterionGAN(self.pred_fake, self.fake)

        # Real
        self.loss_D_real = self.criterionGAN(self.pred_real, self.valid)

        # Combined loss
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        return self.loss_D


class LSGANLoss():
    """Least Squares GAN损失，更稳定的训练"""
    def name(self):
        return 'LSGANLoss'

    def initialize(self, opt, tensor):
        self.criterionGAN = nn.MSELoss()

    def get_g_loss(self, net, fakeB, real):
        # 生成器希望判别器将fakeB判断为真实（标签=1）
        pred_fake = net.forward(fakeB)
        self.valid = Variable(torch.FloatTensor(torch.ones((pred_fake.shape))), requires_grad=False).cuda()
        return self.criterionGAN(pred_fake, self.valid)

    def get_loss(self, net, fakeB, realB):
        # Fake: 希望判别器输出接近0
        self.pred_fake = net.forward(fakeB.detach())
        self.fake = Variable(torch.FloatTensor(torch.zeros((self.pred_fake.shape))), requires_grad=False).cuda()
        self.loss_D_fake = self.criterionGAN(self.pred_fake, self.fake)

        # Real: 希望判别器输出接近1
        self.pred_real = net.forward(realB)
        self.valid = Variable(torch.FloatTensor(torch.ones((self.pred_real.shape))), requires_grad=False).cuda()
        self.loss_D_real = self.criterionGAN(self.pred_real, self.valid)

        # Combined loss
        self.loss_D = (self.loss_D_fake + self.loss_D_real) * 0.5
        return self.loss_D


class DiscLossWGANGP(DiscLoss):
    def name(self):
        return 'DiscLossWGAN-GP'

    def initialize(self, opt, tensor):
        DiscLoss.initialize(self, opt, tensor)
        self.LAMBDA = 10

    def get_g_loss(self, net, fakeB):
        # First, G(A) should fake the discriminator
        self.D_fake = net.forward(fakeB)
        return -self.D_fake.mean()

    def calc_gradient_penalty(self, netD, real_data, fake_data):
        alpha = torch.rand(1, 1)
        alpha = alpha.expand(real_data.size())
        alpha = alpha.cuda()

        interpolates = alpha * real_data + ((1 - alpha) * fake_data)

        interpolates = interpolates.cuda()
        interpolates = Variable(interpolates, requires_grad=True)

        disc_interpolates = netD.forward(interpolates)

        gradients = autograd.grad(outputs=disc_interpolates, inputs=interpolates,
                                  grad_outputs=torch.ones(disc_interpolates.size()).cuda(), create_graph=True,
                                  retain_graph=True, only_inputs=True)[0]

        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * self.LAMBDA
        return gradient_penalty

    def get_loss(self, net, fakeB, realB):
        self.D_fake = net.forward(fakeB.detach())
        self.D_fake = self.D_fake.mean()

        # Real
        self.D_real = net.forward(realB)
        self.D_real = self.D_real.mean()
        # Combined loss
        #self.loss_D = self.D_fake - self.D_real

        ##new D loss
        self.one =  y = torch.ones_like(self.D_fake).cuda()
        self.loss_D = (self.D_fake-self.one)**2 + (self.D_real)**2

        gradient_penalty = self.calc_gradient_penalty(net, realB.data, fakeB.data)
        return self.loss_D + gradient_penalty
def init_loss(opt, tensor):
    disc_loss = None
    content_loss = None

    if opt.model == 'content_gan':
        content_loss = PerceptualLoss() 

    else:
        raise ValueError("Model [%s] not recognized." % opt.model)

    if opt.gan_type == 'wgan-gp':
        disc_loss = DiscLossWGANGP() #
    elif opt.gan_type == 'gan':
        disc_loss = DiscLoss()
    elif opt.gan_type == 'lsgan':
        disc_loss = LSGANLoss()  # 使用LSGAN损失
    elif opt.gan_type == 'esrgan':
        disc_loss = ESRGanLoss()
    else:
        raise ValueError("GAN [%s] not recognized." % opt.gan_type)
    disc_loss.initialize(opt, tensor)
    return content_loss, disc_loss
