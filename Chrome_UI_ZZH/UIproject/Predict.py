from __future__ import print_function, division
from torchvision import datasets, transforms
from PIL import Image
from msda import *
import FunctionTools


def main_classify():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')  # 判断是否有GPU
    model = torch.load('./Weight/model_55_98.55385638297872.pth')  # 加载模型
    model = model.to(device)  # 模型放到GPU上
    model.eval()  # 把模型转为test模式

    # path = "./Processed_1/final/"
    path = "./Processed_1/out_single_chromesome_rotate_180/"

    imgs = os.listdir(path)

    test_num = len(imgs)
    for img_name in imgs:

        img = Image.open(path + img_name).convert('RGB')

        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation((10, 180)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            # Normalize a tensor image with mean and standard variance
            transforms.Normalize(0.5, 0.5)  # ((0.5,), (0.5,)),
        ])

        img = test_transform(img)
        img = img.to(device)
        img = img.unsqueeze(0)
        outputs = model(img)  # 将图片输入到模型中
        _, predicted = outputs.max(1)

        pred_type = predicted.item()

        print('pred_type:', pred_type)

        if str(pred_type) == '0':  # 染色体分类
            FunctionTools.save_image(path + img_name, './out/1' + '/' + img_name)
        elif str(pred_type) == '1':
            FunctionTools.save_image(path + img_name, './out/2' + '/' + img_name)
        elif str(pred_type) == '2':
            FunctionTools.save_image(path + img_name, './out/3' + '/' + img_name)
        elif str(pred_type) == '3':
            FunctionTools.save_image(path + img_name, './out/4' + '/' + img_name)
        elif str(pred_type) == '4':
            FunctionTools.save_image(path + img_name, './out/5' + '/' + img_name)
        elif str(pred_type) == '5':
            FunctionTools.save_image(path + img_name, './out/6' + '/' + img_name)
        elif str(pred_type) == '6':
            FunctionTools.save_image(path + img_name, './out/7' + '/' + img_name)
        elif str(pred_type) == '7':
            FunctionTools.save_image(path + img_name, './out/8' + '/' + img_name)
        elif str(pred_type) == '8':
            FunctionTools.save_image(path + img_name, './out/9' + '/' + img_name)
        elif str(pred_type) == '9':
            FunctionTools.save_image(path + img_name, './out/10' + '/' + img_name)
        elif str(pred_type) == '10':
            FunctionTools.save_image(path + img_name, './out/11' + '/' + img_name)
        elif str(pred_type) == '11':
            FunctionTools.save_image(path + img_name, './out/12' + '/' + img_name)
        elif str(pred_type) == '12':
            FunctionTools.save_image(path + img_name, './out/13' + '/' + img_name)
        elif str(pred_type) == '13':
            FunctionTools.save_image(path + img_name, './out/14' + '/' + img_name)
        elif str(pred_type) == '14':
            FunctionTools.save_image(path + img_name, './out/15' + '/' + img_name)
        elif str(pred_type) == '15':
            FunctionTools.save_image(path + img_name, './out/16' + '/' + img_name)
        elif str(pred_type) == '16':
            FunctionTools.save_image(path + img_name, './out/17' + '/' + img_name)
        elif str(pred_type) == '17':
            FunctionTools.save_image(path + img_name, './out/18' + '/' + img_name)
        elif str(pred_type) == '18':
            FunctionTools.save_image(path + img_name, './out/19' + '/' + img_name)
        elif str(pred_type) == '19':
            FunctionTools.save_image(path + img_name, './out/20' + '/' + img_name)
        elif str(pred_type) == '20':
            FunctionTools.save_image(path + img_name, './out/21' + '/' + img_name)
        elif str(pred_type) == '21':
            FunctionTools.save_image(path + img_name, './out/22' + '/' + img_name)
        elif str(pred_type) == '22':
            FunctionTools.save_image(path + img_name, './out/23' + '/' + img_name)
        elif str(pred_type) == '23':
            FunctionTools.save_image(path + img_name, './out/24' + '/' + img_name)

    basic_situation_number = []  # 返回数目异常的列表
    Sex = []  # 性别
    basic_situation_number_out = None # 输出

    for filename in os.listdir('./out/'):
        # print(filename, len(os.listdir('./out/' + filename)))
        if len(os.listdir('./out/' + filename)) != int(2):
            basic_situation_number.append(filename)  # 非2都视为不正常
            if filename == str(23) and len(os.listdir('./out/' + '23')) == int(1) \
                    and len(os.listdir('./out/' + '24')) == int(1):  # xy男性的情况 只是考虑23号
                basic_situation_number.remove('23')

            if filename == str(24) and len(os.listdir('./out/' + '24')) != int(0):  # y染色体 只是考虑24号 男性
                basic_situation_number.remove('24')
                Sex.append('男性')

            if filename == str(24) and len(os.listdir('./out/' + '24')) == int(0) \
                    and len(os.listdir('./out/' + '23')) != int(0):  # 女性
                basic_situation_number.remove('24')
                Sex.append('女性')

            # if filename == str(23) and len(os.listdir('./out/' + '24')) == int(0):
            #     Sex.append('Female')

            if len(basic_situation_number) == 0:
                basic_situation_number.append(str('数目正常'))
                basic_situation_number_out = basic_situation_number[0]
            else:
                basic_situation_number_out = str('{} 号 染色体异常'.format(basic_situation_number))

    # print(basic_situation_number, Sex)

    return basic_situation_number_out, Sex


