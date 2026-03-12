from __future__ import print_function
import torch
import numpy as np
from PIL import Image
import inspect, re
import numpy as np
import os
import collections
import matplotlib.pyplot as plt

# Converts a Tensor into a Numpy array
# |imtype|: the desired type of the converted numpy array
def tensor2im_gra(gra_v=[], gra_ir=[], IR=[],V=[], fake=[],fake_gra=[], real=[]):
    gra_v = gra_v.cpu().float().numpy()
    gra_ir = gra_ir.cpu().float().numpy()
    IF = IR.cpu().float().numpy()
    Visib = V.cpu().float().numpy()
    result = fake.cpu().float().numpy()
    result_gra = fake_gra.cpu().float().numpy()
    ground = real.cpu().float().numpy()
    
    gra_v = (np.transpose(gra_v, (0, 2, 3, 1)))
    gra_ir = (np.transpose(gra_ir, (0, 2, 3, 1)))
    IF = (np.transpose(IF, (0, 2, 3, 1)))
    Visib = (np.transpose(Visib, (0, 2, 3, 1)))
    result = (np.transpose(result, (0, 2, 3, 1)))
    result_gra = (np.transpose(result_gra, (0, 2, 3, 1)))
    ground = (np.transpose(ground, (0, 2, 3, 1)))
    return gra_v, gra_ir, IF, Visib, result, result_gra, ground
def tensor2im( b420, b460, b540, b660, b780,b860,b900,b8, result, real_rgb):
   
    b420 = b420.cpu().float().numpy()
    b460 = b460.cpu().float().numpy()
    b540 = b540.cpu().float().numpy()
    b660 = b660.cpu().float().numpy()
    b780 = b780.cpu().float().numpy()
    b860 = b860.cpu().float().numpy()  
    b900 = b900.cpu().float().numpy()
    b8 = b8.cpu().float().numpy()
    result = result.cpu().float().numpy()
    ground = real_rgb.cpu().float().numpy()


    b420 = (np.transpose(b420, (0, 2, 3, 1)))
    b460 = (np.transpose(b460, (0, 2, 3, 1)))
    b540 = (np.transpose(b540, (0, 2, 3, 1)))
    b660 = (np.transpose(b660, (0, 2, 3, 1)))
    b780 = (np.transpose(b780, (0, 2, 3, 1)))
    b860 = (np.transpose(b860, (0, 2, 3, 1)))
    b900 = (np.transpose(b900, (0, 2, 3, 1)))
    b8 = (np.transpose(b8, (0, 2, 3, 1)))
    result = (np.transpose(result, (0, 2, 3, 1)))
    ground = (np.transpose(ground, (0, 2, 3, 1)))
    return b420, b460, b540, b660, b780, b860, b900, b8,  result, ground

def diagnose_network(net, name='network'):
    mean = 0.0
    count = 0
    for param in net.parameters():
        if param.grad is not None:
            mean += torch.mean(torch.abs(param.grad.data))
            count += 1
    if count > 0:
        mean = mean / count
    print(name)
    print(mean)


def save_image(image_numpy, image_path):
    image_pil = None
    if image_numpy.shape[2] == 1:
        image_numpy = np.reshape(image_numpy, (image_numpy.shape[0],image_numpy.shape[1]))
        image_pil = Image.fromarray(image_numpy, 'L')
    else:
        image_numpy = image_numpy**(1/1.8)
        image_numpy = image_numpy*255.
        image_numpy = np.uint8(image_numpy)
        image_pil = Image.fromarray(image_numpy)
    image_pil.save(image_path)

def info(object, spacing=10, collapse=1):
    """Print methods and doc strings. Takes module, class, list, dictionary, or string."""
    methodList = [e for e in dir(object) if isinstance(getattr(object, e), collections.Callable)]
    processFunc = collapse and (lambda s: " ".join(s.split())) or (lambda s: s)
    print( "\n".join(["%s %s" % (method.ljust(spacing), processFunc(str(getattr(object, method).__doc__))) for method in methodList]) )

def varname(p):
    for line in inspect.getframeinfo(inspect.currentframe().f_back)[3]:
        m = re.search(r'\bvarname\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)', line)
        if m:
            return m.group(1)

def print_numpy(x, val=True, shp=False):
    x = x.astype(np.float64)
    if shp:
        print('shape,', x.shape)
    if val:
        x = x.flatten()
        print('mean = %3.3f, min = %3.3f, max = %3.3f, median = %3.3f, std=%3.3f' % (np.mean(x), np.min(x), np.max(x), np.median(x), np.std(x)))


def mkdirs(paths):
    if isinstance(paths, list) and not isinstance(paths, str):
        for path in paths:
            mkdir(path)
    else:
        mkdir(paths)

def mkdir(path):
    if not os.path.exists(path):
        os.makedirs(path)
