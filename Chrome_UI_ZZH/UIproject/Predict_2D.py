from __future__ import print_function, division
import torch
from torchvision import transforms
import os
from PIL import Image

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')  # 判断是否有GPU

# 创建网络模型
# ResNet18


model = torch.load('./Weight/Model_8.pth')  # 加载模型

path_A = "./Processed_1/out_single_chromesome/"
save_path = './Processed_1/out_single_chromesome_rotate_180/'

imgs_A = os.listdir(path_A)
test_num = len(imgs_A)

for img_name_A in imgs_A:

    img_A = Image.open(path_A + img_name_A).convert('RGB')

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        # Normalize a tensor image with mean and standard variance
        transforms.Normalize(0.5, 0.5)  # ((0.5,), (0.5,)),
    ])

    img_A = test_transform(img_A)
    img_A = img_A.to(device)
    img_A = img_A.unsqueeze(0)
    outputs = model(img_A)  # 将图片输入到模型中
    _, predicted = outputs.max(1)

    pred_type = predicted.item()

    # print(img_name_A, 'pred_type:', pred_type)

    if str(pred_type) == '1':
        img = Image.open(path_A + img_name_A).convert('RGB')
        img = img.rotate(180)  # 旋转图片，参数为角度，逆时针为正方向
        img.save(save_path + img_name_A)
        # print('it is rotated', '\n')
    elif str(pred_type) == '0':
        img = Image.open(path_A + img_name_A).convert('RGB')
        img.save(save_path + img_name_A)
        # print('\n')
