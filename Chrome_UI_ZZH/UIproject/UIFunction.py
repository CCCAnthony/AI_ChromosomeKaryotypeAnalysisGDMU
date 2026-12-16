import os
import json

import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

from Model.model_1 import resnet101
from Model.model_2 import densenet121

import shutil

'''初步筛查功能能模块代码'''


# Python中的assert语句用于检查一个条件是否为真，如果条件为真，则程序继续执行，如果条件为假，则会引发AssertionError异常。
# assert语句的基本语法如下：
# assert condition, message
# 其中，condition是要检查的条件，通常是一个表达式或者布尔值。如果条件为真，则程序继续执行；如果条件为假，则会引发AssertionError异常，并且可选的message参数可以用于指定错误信息。
# x = 10
# assert x > 0, "x必须大于0"  # 条件为真，程序继续执行
#
# y = -5
# assert y > 0, "y必须大于0"  # 条件为假，抛出AssertionError异常，错误信息为"y必须大于0"

def PreliminaryScreening_AB(input_path):  # 去掉大的细胞核和明显杂质
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_transform = transforms.Compose(
        [transforms.Resize(256),
         transforms.CenterCrop(224),
         transforms.ToTensor(),
         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    # load image
    # 指向需要遍历预测的图像文件夹
    imgs_root = input_path  # "./data"
    assert os.path.exists(imgs_root), f"file: '{imgs_root}' dose not exist."
    for i in os.listdir(imgs_root):
        if i.endswith(".jpg"):
            # if i.endswith(".jpg"):
            img_path = os.path.join(imgs_root, i)  # "./data"
            assert os.path.exists(img_path), "file: '{}' dose not exist.".format(img_path)
            img = Image.open(img_path)
            plt.imshow(img)
            # [N, C, H, W]
            img = data_transform(img)
            # expand batch dimension
            img = torch.unsqueeze(img, dim=0)

            # read class_indict
            json_path = './Json/class_indices_1.json'
            assert os.path.exists(json_path), "file: '{}' dose not exist.".format(json_path)

            with open(json_path, "r") as f:
                class_indict = json.load(f)

            # create model
            model = resnet101(num_classes=2).to(device)
            # load model weights
            model_weight_path = "./Weight/1.pth"  # "./weights/model-700.pth"
            model.load_state_dict(torch.load(model_weight_path, map_location=device))
            model.eval()
            with torch.no_grad():
                # predict class
                output = torch.squeeze(model(img.to(device))).cpu()
                predict = torch.softmax(output, dim=0)
                predict_cla = torch.argmax(predict).numpy()

            root_path = './Processed_1'  # './class'#储存类别的文件夹路径
            new_path = os.path.join(root_path, class_indict[str(predict_cla)])
            # print(class_indict[str(predict_cla)])
            # print(new_path)
            shutil.copy(img_path, new_path)

            # print_res = "class: {}   prob: {:.3}".format(class_indict[str(predict_cla)],
            #                                             predict[predict_cla].numpy())
            # plt.title(print_res)
            # for i in range(len(predict)):
            #     print("class: {:10}   prob: {:.3}".format(class_indict[str(i)],
            #                                             predict[i].numpy()))
            #
            # plt.show()


def PreliminaryScreening_A():  # 筛查出明显的数目异常的图片
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_transform = transforms.Compose(
        [transforms.Resize(256),
         transforms.CenterCrop(224),
         transforms.ToTensor(),
         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    # load image
    # 指向需要遍历预测的图像文件夹
    imgs_root = "./Processed_1/AB_augmented"  # "./data"
    assert os.path.exists(imgs_root), f"file: '{imgs_root}' dose not exist."
    for i in os.listdir(imgs_root):
        if i.endswith(".jpg"):
            # if i.endswith(".jpg"):
            img_path = os.path.join(imgs_root, i)  # "./data"
            assert os.path.exists(img_path), "file: '{}' dose not exist.".format(img_path)
            img = Image.open(img_path)
            plt.imshow(img)
            # [N, C, H, W]
            img = data_transform(img)
            # expand batch dimension
            img = torch.unsqueeze(img, dim=0)

            # read class_indict
            json_path = './Json/class_indices_2.json'
            assert os.path.exists(json_path), "file: '{}' dose not exist.".format(json_path)

            with open(json_path, "r") as f:
                class_indict = json.load(f)

            # create model
            model = densenet121(num_classes=2).to(device)
            # load model weights
            model_weight_path = "./Weight/model-700.pth"
            model.load_state_dict(torch.load(model_weight_path, map_location=device))
            model.eval()
            with torch.no_grad():
                # predict class
                output = torch.squeeze(model(img.to(device))).cpu()
                predict = torch.softmax(output, dim=0)
                predict_cla = torch.argmax(predict).numpy()

            root_path = './Processed_1'  # './class'#储存类别的文件夹路径
            new_path = os.path.join(root_path, class_indict[str(predict_cla)])
            # print(class_indict[str(predict_cla)])
            # print(new_path)
            shutil.copy(img_path, new_path)

            # print_res = "class: {}   prob: {:.3}".format(class_indict[str(predict_cla)],
            #                                             predict[predict_cla].numpy())
            # plt.title(print_res)
            # for i in range(len(predict)):
            #     print("class: {:10}   prob: {:.3}".format(class_indict[str(i)],
            #                                             predict[i].numpy()))

            # plt.show()

    return str('finished')
