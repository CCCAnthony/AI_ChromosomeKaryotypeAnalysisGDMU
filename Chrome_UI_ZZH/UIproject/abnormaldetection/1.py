import argparse
import os
import cv2
import numpy as np
from glob import glob

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


from datasets.mvtec import MVTecDataset, load_gt
from evaluate import evaluate
from msda import *



path = '/home/hk/wangxin/anomaly/abnormaldetection/dataset/'

file_path = os.listdir(path)
print(file_path)
    
for imgs_path in file_path:
    img_path = os.path.join(path, imgs_path)
    print(img_path)
    imgs = os.listdir(img_path)
    for img in imgs:
        print(img)
        
 
 
