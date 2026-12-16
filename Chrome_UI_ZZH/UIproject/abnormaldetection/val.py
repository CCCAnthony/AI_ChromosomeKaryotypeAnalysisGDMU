# Copyright (c) 2022 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

class MSDA_pretraind(nn.Module):

    def __init__(self):
        super(MSDA_pretraind, self).__init__()   
        net = torch.load('/home/hk/wangxin/anomaly/STFPM-Paddle-test/model_56_98.91141141141141.pth')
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
        
def main():
    parser = argparse.ArgumentParser(description="Anomaly Detection")
    # required training super-parameters
    parser.add_argument("--checkpoint", type=str, default=None, help="student checkpoint")
    parser.add_argument("--category", type=str, default='leather', help="category name for MvTec AD dataset")
    parser.add_argument("--epochs", type=int, default=100, help='number of epochs')
    parser.add_argument("--lr", type=float, default=0.4, help='learning rate')
    parser.add_argument("--momentum", type=float, default=0.9, help='momentum')
    parser.add_argument("--weight_decay", type=float, default=1e-4, help='weight_decay')
    parser.add_argument("--checkpoint_epoch", type=int, default=100, help="checkpoint resumed for testing (1-based)")
    parser.add_argument("--batch_size", type=int, default=32, help='batch size')
    parser.add_argument("--train_val", type=bool, default=True, help='train with val')
    parser.add_argument("--print_freq", type=int, default=2)
    parser.add_argument("--compute_pro", type=bool, default=False)
    parser.add_argument("--seed", type=int, default=42)

    # trivial parameters
    parser.add_argument("--result_path", type=str, default='results', help="save results")
    parser.add_argument("--save_fig", action='store_true', help="save images with anomaly score")
    parser.add_argument("--mvtec_ad", type=str, default='./data', help="MvTec-AD dataset path")
    parser.add_argument('--model_save_path', type=str, default='snapshots', help='path where student models are saved')

    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)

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

    test_neg_image_list = sorted(glob(os.path.join(args.mvtec_ad, args.category, 'test', 'good', '*.jpg')))
    test_pos_image_list = set(glob(os.path.join(args.mvtec_ad, args.category, 'test', '*', '*.jpg'))) - set(test_neg_image_list)
    test_pos_image_list = sorted(list(test_pos_image_list))
    test_neg_dataset = MVTecDataset(test_neg_image_list, transform=transform)
    test_pos_dataset = MVTecDataset(test_pos_image_list, transform=transform)
    test_neg_loader = DataLoader(test_neg_dataset, batch_size=1, shuffle=False, drop_last=False)
    test_pos_loader = DataLoader(test_pos_dataset, batch_size=1, shuffle=False, drop_last=False)

    saved_dict = torch.load(args.checkpoint)
    category = args.category
    #gt = load_gt(args.mvtec_ad, category)

    print('load ' + args.checkpoint)
    student.load_state_dict(saved_dict['state_dict'])

    pos = test(teacher, student, test_pos_loader)
    neg = test(teacher, student, test_neg_loader)
    #print('pos', pos, len(pos), pos.shape)

    scores = []
    for i in range(len(pos)):
        temp = cv2.resize(pos[i], (224, 224))
        scores.append(temp)
    for i in range(len(neg)):
        temp = cv2.resize(neg[i], (224, 224))
        scores.append(temp)

    scores = np.stack(scores)
    print(scores.shape)
    print(scores.max(-1).max(-1))
    
    
    #neg_gt = np.zeros((len(neg), 224, 224), dtype=np.bool_)
    #gt_pixel = np.concatenate((gt, neg_gt), 0)
    gt_image = np.concatenate((np.ones(pos.shape[0], dtype=np.bool_), np.zeros(neg.shape[0], dtype=np.bool_)), 0) # 打标签
    

    np.savetxt('300y_true24.txt', gt_image, fmt='%i')
    np.savetxt('300scores24.txt',  scores.max(-1).max(-1), fmt='%.6f')
    
    if args.compute_pro:
        pro = evaluate(gt_pixel, scores, metric='pro')
        auc_pixel = evaluate(gt_pixel.flatten(), scores.flatten(), metric='roc')
        auc_image_max = evaluate(gt_image, scores.max(-1).max(-1), metric='roc')
        print('Catergory: {:s}\tPixel-AUC: {:.6f}\tImage-AUC: {:.6f}\tPRO: {:.6f}'.format(category, auc_pixel, auc_image_max, pro))
        
        
    else:
        #auc_pixel = evaluate(gt_pixel.flatten(), scores.flatten(), metric='roc')
        auc_image_max, f1_score_max = evaluate(gt_image, scores.max(-1).max(-1), metric='roc')
        #print('Catergory: {:s}\tPixel-AUC: {:.6f}\tImage-AUC: {:.6f}'.format(category, auc_pixel, auc_image_max))
        print('Catergory: {:s}\tImage-AUC: {:.6f}\tF1_score: {:.6f}'.format(category, auc_image_max, f1_score_max))



def test(teacher, student, loader):
    teacher.eval()
    student.eval()
    loss_map = np.zeros((len(loader.dataset), 64, 64))
    i = 0
    for batch_data in loader:
        _, batch_img = batch_data
        batch_img = batch_img.to(device)
        with torch.no_grad():
            t_feat = teacher(batch_img)
            s_feat = student(batch_img)
        score_map = 1.
        for j in range(len(t_feat)):
            t_feat[j] = F.normalize(t_feat[j], dim=1)
            s_feat[j] = F.normalize(s_feat[j], dim=1)
            sm = torch.sum((t_feat[j] - s_feat[j]) ** 2, 1, keepdim=True)
            sm = F.interpolate(sm, size=(64, 64), mode='bilinear', align_corners=False)
            # aggregate score map by element-wise product
            score_map = score_map * sm
        loss_map[i: i + batch_img.shape[0]] = score_map.squeeze().cpu().numpy()
        #print('loss_map', loss_map, loss_map.shape)
        i += batch_img.shape[0]
    
    return loss_map


if __name__ == "__main__":
    main()
