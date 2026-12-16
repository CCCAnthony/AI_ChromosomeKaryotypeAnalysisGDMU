# import argparse
# import os
import os.path

import cv2
import numpy as np
# from glob import glob

# import torch
# import torch.nn.functional as F
# from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from PIL import Image
# from datasets.mvtec import MVTecDataset, load_gt
# from evaluate import evaluate
from msda import *


class MSDA_pretraind(nn.Module):

    def __init__(self):
        super(MSDA_pretraind, self).__init__()
        net = torch.load(os.path.abspath('abnormaldetection/model_56_98.91141141141141.pth'),map_location='cuda:0')
        # ignore the last block and fc
        self.model = torch.nn.Sequential(*(list(net.children())[:-7]))

    def forward(self, x):
        res = []
        for name, module in self.model._modules.items():
            x = module(x)
            if name in ['4', '7', '11']:
                res.append(x)

        return res


class MSDA(nn.Module):
    def __init__(self):
        super(MSDA, self).__init__()
        net = densenet()
        # ignore the last block and fc
        self.model = torch.nn.Sequential(*(list(net.children())[:-7]))

    def forward(self, x):
        res = []
        for name, module in self.model._modules.items():
            x = module(x)
            if name in ['4', '7', '11']:
                res.append(x)

        return res


# np.random.seed(42)
# torch.cuda.manual_seed(42)
#
# # build model
# teacher = MSDA_pretraind()
# student = MSDA()
# teacher.to(device)
# student.to(device)
#
# # build datasets
# transform = transforms.Compose([
#     transforms.Resize([224, 224]),
#     transforms.RandomHorizontalFlip(p=0.5),
#     transforms.ToTensor(),
#     transforms.Normalize(mean=[0.5], std=[0.5])
# ])


def test(teacher, student, img):
    teacher.eval()
    student.eval()

    loss_map = np.zeros((64, 64))
    with torch.no_grad():
        t_feat = teacher(img)
        s_feat = student(img)

    score_map = 1.
    for j in range(len(t_feat)):
        t_feat[j] = F.normalize(t_feat[j], dim=1)
        s_feat[j] = F.normalize(s_feat[j], dim=1)
        sm = torch.sum((t_feat[j] - s_feat[j]) ** 2, 1, keepdim=True)
        sm = F.interpolate(sm, size=(64, 64), mode='bilinear', align_corners=False)
        # aggregate score map by element-wise product
        score_map = score_map * sm
    score_map = score_map.squeeze().cpu().numpy()
    score_map = cv2.resize(score_map, (224, 224))
    score = score_map.max(-1).max(-1)

    return score


def Abnormal_Detection():
    # choose GPU device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    np.random.seed(42)
    torch.cuda.manual_seed(42)

    # build model
    teacher = MSDA_pretraind()
    student = MSDA()
    teacher.to(device)
    student.to(device)

    # build datasets
    transform = transforms.Compose([
        transforms.Resize([224, 224]),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    path = f'{os.path.abspath(os.path.dirname(os.path.dirname(__file__)))}/out/'  # test image test
    #print(path)
    model_path = 'abnormaldetection/snapshots300/'

    files_path = os.listdir(path)
    #print(files_path)

    abd_list = []

    for file_path in files_path:
        print(file_path)
        imgs_path = os.path.join(path, file_path)  # 将测试图片路径
        # print(imgs_path)
        imgs = os.listdir(imgs_path)
        # print(len(imgs))

        for img in imgs:

            img_path = os.path.join(imgs_path, img)
            # print(imgs_path)
            img = Image.open(img_path).convert('RGB')
            img = transform(img)
            img = img.to(device)
            img = img.unsqueeze(0)

            threshold = [0.021659, 2.299051, 0.851934, 1.689825, 1.1388, 1.182549, 0.595278, 1.043113,
                         0.52147, 1.749649, 0.422901, 0.349433, 0.263848, 0.945457, 0.285938, 0.414063, 0.389915,
                         0.343082,
                         0.369178, 0.284838, 0.638977, 1.240589, 0.906409, 0.360512]

            model = torch.load(model_path + file_path + '/best.pth.tar',map_location='cuda:0')
            student.load_state_dict(model['state_dict'])
            score = test(teacher, student, img)

            if score > threshold[int(file_path)]:
                #print(img_path, "是异常的")
                context = f'{int(file_path)+1}号染色体' + '异常'
                abd_list.append(context)

            # else:
            #     # print(img_path, "是正常的")
            #     context = img_path.split('/')[-1] + '正常'
            #     abd_list.append(context)

    return abd_list


# adb_list = Abnormal_Detection()
# print(adb_list)
