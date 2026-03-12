from .base_options import BaseOptions


class TrainOptions(BaseOptions):
	def initialize(self):
		BaseOptions.initialize(self)
		# ========== 项目根目录配置 ==========
		self.parser.add_argument('--project_root', type=str, default='/home/data4/FSA/kuaisu_4um12', help='项目根目录路径')
		
		# ========== 损失函数权重配置 ==========
		# GAN损失类型
		self.parser.add_argument('--gan_type', type=str, default='lsgan', help='GAN损失类型: lsgan (Least Squares GAN), gan (Vanilla GAN), wgan-gp (Wasserstein GAN with Gradient Penalty)')
		
		# GAN损失权重
		self.parser.add_argument('--gan_weight', type=float, default=1.0, help='weight for GAN loss (adversarial loss for generators)')
		
		# 循环一致性损失权重
		self.parser.add_argument('--lambda_A', type=float, default=1.0, help='weight for cycle loss (A -> B -> A)')
		self.parser.add_argument('--lambda_B', type=float, default=1.0, help='weight for cycle loss (B -> A -> B)')
		
		# 身份损失权重
		self.parser.add_argument('--identity', type=float, default=1.0, help='weight for identity loss. Setting identity other than 1 has an effect of scaling the weight of the identity mapping loss. For example, if the weight of the identity loss should be 10 times smaller than the weight of the reconstruction loss, please set identity = 0.1')
		
		# 感知损失权重
		self.parser.add_argument('--perceptual_weight', type=float, default=1.0, help='weight for perceptual loss (VGG feature similarity)')
		
		# ========== 训练参数 ==========
		self.parser.add_argument('--display_freq', type=int, default=100, help='frequency of showing training results on screen')
		self.parser.add_argument('--print_freq', type=int, default=100, help='frequency of showing training results on console')
		self.parser.add_argument('--save_latest_freq', type=int, default=10, help='frequency of saving the latest results')
		self.parser.add_argument('--save_epoch_freq', type=int, default=10, help='frequency of saving checkpoints at the end of epochs')
		self.parser.add_argument('--continue_train', action='store_true',help='continue training: load the latest model')
		self.parser.add_argument('--epoch_count', type=int, default=1, help='the starting epoch count, we save the model by <epoch_count>, <epoch_count>+<save_latest_freq>, ...')
		self.parser.add_argument('--phase', type=str, default='train', help='train, val, test, etc')
		self.parser.add_argument('--which_epoch', type=str, default='latestpre', help='200 after which epoch to load? set to latest to use latest cached model')
		self.parser.add_argument('--niter', type=int, default=1050, help='# of iter at starting learning rate')
		self.parser.add_argument('--niter_decay', type=int, default=150, help='# of iter to linearly decay learning rate to zero')
		self.parser.add_argument('--beta1', type=float, default=0.9, help='momentum term of adam')
		self.parser.add_argument('--lr', type=float, default=0.0002, help='initial learning rate for adam')
		self.parser.add_argument('--pool_size', type=int, default=50, help='the size of image buffer that stores previously generated images')
		self.parser.add_argument('--no_html', action='store_true', help='do not save intermediate training results to [opt.checkpoints_dir]/[opt.name]/web/')
		self.isTrain = True
        
