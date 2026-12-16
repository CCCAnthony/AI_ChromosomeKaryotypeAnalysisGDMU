from __future__ import print_function, division
from torchvision import datasets, transforms
from PIL import Image
from msda import *
import FunctionTools
from FunctionTools import del_file
import os
import subprocess
import shutil
from EDGE import GainImageEdge
import time

path_now = os.getcwd()


def save_image(image_path, save_path):  # 保存图片
    images = Image.open(image_path)
    images.save(save_path)


def main_classify(path):
    torch.cuda.empty_cache()  # 释放缓存
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')  # 判断是否有GPU
    model = torch.load('./Weight/model_55_98.55385638297872.pth')  # 加载模型
    model = model.to(device)  # 模型放到GPU上
    model.eval()  # 把模型转为test模式
    # path = "./Processed_1/final/"
    imgs = os.listdir(path)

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
            save_image(path + img_name, './WORKDIR/1' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/1' + '/' + img_name)
            if not os.path.exists('./WORKDIR/1' + '/' + '1a_' + img_name):
                os.rename('./WORKDIR/1' + '/' + img_name, './WORKDIR/1' + '/' + '1a_' + img_name)
            else:
                os.rename('./WORKDIR/1' + '/' + img_name, './WORKDIR/1' + '/' + '1b_' + img_name)

        elif str(pred_type) == '1':
            save_image(path + img_name, './WORKDIR/2' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/2' + '/' + img_name)
            if not os.path.exists('./WORKDIR/2' + '/' + '2a_' + img_name):
                os.rename('./WORKDIR/2' + '/' + img_name, './WORKDIR/2' + '/' + '2a_' + img_name)
            else:
                os.rename('./WORKDIR/2' + '/' + img_name, './WORKDIR/2' + '/' + '2b_' + img_name)

        elif str(pred_type) == '2':
            save_image(path + img_name, './WORKDIR/3' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/3' + '/' + img_name)
            if not os.path.exists('./WORKDIR/3' + '/' + '3a_' + img_name):
                os.rename('./WORKDIR/3' + '/' + img_name, './WORKDIR/3' + '/' + '3a_' + img_name)
            else:
                os.rename('./WORKDIR/3' + '/' + img_name, './WORKDIR/3' + '/' + '3b_' + img_name)

        elif str(pred_type) == '3':
            save_image(path + img_name, './WORKDIR/4' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/4' + '/' + img_name)
            if not os.path.exists('./WORKDIR/4' + '/' + '4a_' + img_name):
                os.rename('./WORKDIR/4' + '/' + img_name, './WORKDIR/4' + '/' + '4a_' + img_name)
            else:
                os.rename('./WORKDIR/4' + '/' + img_name, './WORKDIR/4' + '/' + '4b_' + img_name)

        elif str(pred_type) == '4':
            save_image(path + img_name, './WORKDIR/5' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/5' + '/' + img_name)
            if not os.path.exists('./WORKDIR/5' + '/' + '5a_' + img_name):
                os.rename('./WORKDIR/5' + '/' + img_name, './WORKDIR/5' + '/' + '5a_' + img_name)
            else:
                os.rename('./WORKDIR/5' + '/' + img_name, './WORKDIR/5' + '/' + '5b_' + img_name)

        elif str(pred_type) == '5':
            save_image(path + img_name, './WORKDIR/6' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/6' + '/' + img_name)
            if not os.path.exists('./WORKDIR/6' + '/' + '6a_' + img_name):
                os.rename('./WORKDIR/6' + '/' + img_name, './WORKDIR/6' + '/' + '6a_' + img_name)
            else:
                os.rename('./WORKDIR/6' + '/' + img_name, './WORKDIR/6' + '/' + '6b_' + img_name)

        elif str(pred_type) == '6':
            save_image(path + img_name, './WORKDIR/7' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/7' + '/' + img_name)
            if not os.path.exists('./WORKDIR/7' + '/' + '7a_' + img_name):
                os.rename('./WORKDIR/7' + '/' + img_name, './WORKDIR/7' + '/' + '7a_' + img_name)
            else:
                os.rename('./WORKDIR/7' + '/' + img_name, './WORKDIR/7' + '/' + '7b_' + img_name)

        elif str(pred_type) == '7':
            save_image(path + img_name, './WORKDIR/8' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/8' + '/' + img_name)
            if not os.path.exists('./WORKDIR/8' + '/' + '8a_' + img_name):
                os.rename('./WORKDIR/8' + '/' + img_name, './WORKDIR/8' + '/' + '8a_' + img_name)
            else:
                os.rename('./WORKDIR/8' + '/' + img_name, './WORKDIR/8' + '/' + '8b_' + img_name)

        elif str(pred_type) == '8':
            save_image(path + img_name, './WORKDIR/9' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/9' + '/' + img_name)
            if not os.path.exists('./WORKDIR/9' + '/' + '9a_' + img_name):
                os.rename('./WORKDIR/9' + '/' + img_name, './WORKDIR/9' + '/' + '9a_' + img_name)
            else:
                os.rename('./WORKDIR/9' + '/' + img_name, './WORKDIR/9' + '/' + '9b_' + img_name)

        elif str(pred_type) == '9':
            save_image(path + img_name, './WORKDIR/10' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/10' + '/' + img_name)
            if not os.path.exists('./WORKDIR/10' + '/' + '10a_' + img_name):
                os.rename('./WORKDIR/10' + '/' + img_name, './WORKDIR/10' + '/' + '10a_' + img_name)
            else:
                os.rename('./WORKDIR/10' + '/' + img_name, './WORKDIR/10' + '/' + '10b_' + img_name)

        elif str(pred_type) == '10':
            save_image(path + img_name, './WORKDIR/11' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/11' + '/' + img_name)
            if not os.path.exists('./WORKDIR/11' + '/' + '11a_' + img_name):
                os.rename('./WORKDIR/11' + '/' + img_name, './WORKDIR/11' + '/' + '11a_' + img_name)
            else:
                os.rename('./WORKDIR/11' + '/' + img_name, './WORKDIR/11' + '/' + '11b_' + img_name)

        elif str(pred_type) == '11':
            save_image(path + img_name, './WORKDIR/12' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/12' + '/' + img_name)
            if not os.path.exists('./WORKDIR/12' + '/' + '12a_' + img_name):
                os.rename('./WORKDIR/12' + '/' + img_name, './WORKDIR/12' + '/' + '12a_' + img_name)
            else:
                os.rename('./WORKDIR/12' + '/' + img_name, './WORKDIR/12' + '/' + '12b_' + img_name)

        elif str(pred_type) == '12':
            save_image(path + img_name, './WORKDIR/13' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/13' + '/' + img_name)
            if not os.path.exists('./WORKDIR/13' + '/' + '13a_' + img_name):
                os.rename('./WORKDIR/13' + '/' + img_name, './WORKDIR/13' + '/' + '13a_' + img_name)
            else:
                os.rename('./WORKDIR/13' + '/' + img_name, './WORKDIR/13' + '/' + '13b_' + img_name)

        elif str(pred_type) == '13':
            save_image(path + img_name, './WORKDIR/14' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/14' + '/' + img_name)
            if not os.path.exists('./WORKDIR/14' + '/' + '14a_' + img_name):
                os.rename('./WORKDIR/14' + '/' + img_name, './WORKDIR/14' + '/' + '14a_' + img_name)
            else:
                os.rename('./WORKDIR/14' + '/' + img_name, './WORKDIR/14' + '/' + '14b_' + img_name)

        elif str(pred_type) == '14':
            save_image(path + img_name, './WORKDIR/15' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/15' + '/' + img_name)
            if not os.path.exists('./WORKDIR/15' + '/' + '15a_' + img_name):
                os.rename('./WORKDIR/15' + '/' + img_name, './WORKDIR/15' + '/' + '15a_' + img_name)
            else:
                os.rename('./WORKDIR/15' + '/' + img_name, './WORKDIR/15' + '/' + '15b_' + img_name)

        elif str(pred_type) == '15':
            save_image(path + img_name, './WORKDIR/16' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/16' + '/' + img_name)
            if not os.path.exists('./WORKDIR/16' + '/' + '16a_' + img_name):
                os.rename('./WORKDIR/16' + '/' + img_name, './WORKDIR/16' + '/' + '16a_' + img_name)
            else:
                os.rename('./WORKDIR/16' + '/' + img_name, './WORKDIR/16' + '/' + '16b_' + img_name)

        elif str(pred_type) == '16':
            save_image(path + img_name, './WORKDIR/17' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/17' + '/' + img_name)
            if not os.path.exists('./WORKDIR/17' + '/' + '17a_' + img_name):
                os.rename('./WORKDIR/17' + '/' + img_name, './WORKDIR/17' + '/' + '17a_' + img_name)
            else:
                os.rename('./WORKDIR/17' + '/' + img_name, './WORKDIR/17' + '/' + '17b_' + img_name)

        elif str(pred_type) == '17':
            save_image(path + img_name, './WORKDIR/18' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/18' + '/' + img_name)
            if not os.path.exists('./WORKDIR/18' + '/' + '18a_' + img_name):
                os.rename('./WORKDIR/18' + '/' + img_name, './WORKDIR/18' + '/' + '18a_' + img_name)
            else:
                os.rename('./WORKDIR/18' + '/' + img_name, './WORKDIR/18' + '/' + '18b_' + img_name)

        elif str(pred_type) == '18':
            save_image(path + img_name, './WORKDIR/19' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/19' + '/' + img_name)
            if not os.path.exists('./WORKDIR/19' + '/' + '19a_' + img_name):
                os.rename('./WORKDIR/19' + '/' + img_name, './WORKDIR/19' + '/' + '19a_' + img_name)
            else:
                os.rename('./WORKDIR/19' + '/' + img_name, './WORKDIR/19' + '/' + '19b_' + img_name)

        elif str(pred_type) == '19':
            save_image(path + img_name, './WORKDIR/20' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/20' + '/' + img_name)
            if not os.path.exists('./WORKDIR/20' + '/' + '20a_' + img_name):
                os.rename('./WORKDIR/20' + '/' + img_name, './WORKDIR/20' + '/' + '20a_' + img_name)
            else:
                os.rename('./WORKDIR/20' + '/' + img_name, './WORKDIR/20' + '/' + '20b_' + img_name)

        elif str(pred_type) == '20':
            save_image(path + img_name, './WORKDIR/21' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/21' + '/' + img_name)
            if not os.path.exists('./WORKDIR/21' + '/' + '21a_' + img_name):
                os.rename('./WORKDIR/21' + '/' + img_name, './WORKDIR/21' + '/' + '21a_' + img_name)
            else:
                os.rename('./WORKDIR/21' + '/' + img_name, './WORKDIR/21' + '/' + '21b_' + img_name)

        elif str(pred_type) == '21':
            save_image(path + img_name, './WORKDIR/22' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/22' + '/' + img_name)
            if not os.path.exists('./WORKDIR/22' + '/' + '22a_' + img_name):
                os.rename('./WORKDIR/22' + '/' + img_name, './WORKDIR/22' + '/' + '22a_' + img_name)
            else:
                os.rename('./WORKDIR/22' + '/' + img_name, './WORKDIR/22' + '/' + '22b_' + img_name)

        elif str(pred_type) == '22':
            save_image(path + img_name, './WORKDIR/23' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/23' + '/' + img_name)
            if not os.path.exists('./WORKDIR/23' + '/' + '23a_' + img_name):
                os.rename('./WORKDIR/23' + '/' + img_name, './WORKDIR/23' + '/' + 'X1_' + img_name)
            else:
                os.rename('./WORKDIR/23' + '/' + img_name, './WORKDIR/23' + '/' + 'X2_' + img_name)

        elif str(pred_type) == '23':
            save_image(path + img_name, './WORKDIR/24' + '/' + img_name)
            FunctionTools.save_image(path + img_name, './out/24' + '/' + img_name)
            if not os.path.exists('./WORKDIR/24' + '/' + '_24' + img_name):
                os.rename('./WORKDIR/24' + '/' + img_name, './WORKDIR/24' + '/' + 'Y_' + img_name)
            else:
                os.rename('./WORKDIR/24' + '/' + img_name, './WORKDIR/24' + '/' + 'Y_' + img_name)


def Debrring():
    torch.cuda.empty_cache()  # 释放缓存
    subprocess.Popen(["python", os.path.abspath('demo.py')]).wait()


def QuBeijing():
    torch.cuda.empty_cache()  # 释放缓存
    subprocess.Popen(["python", os.path.abspath('image_demo.py')]).wait()
    subprocess.Popen(["python", os.path.abspath('A_imgprocess.py')]).wait()


def CountChromesome():
    torch.cuda.empty_cache()  # 释放缓存
    subprocess.Popen(["python", os.path.abspath('GainFilenameToTxt.py')]).wait()  # 获取测试集图片的名称成.txt
    print('1')
    os.chdir('./OBBDetection')  # 进入工目录
    torch.cuda.empty_cache()  # 释放缓存
    subprocess.Popen(["python", 'tools/test.py', '--format-only', '--options', 'save_dir=../Weight/out.pkl']).wait()
    print('2')  # 输出权重
    os.chdir(path_now)  # 返回UI所在的工作目录
    os.chdir('./OBBDetection')  # 再次进入工作目录
    torch.cuda.empty_cache()  # 释放缓存
    subprocess.Popen(["python", os.path.abspath('visBox_fromPkl.py')]).wait()  # 根据输出权重去旋转
    print('3')
    subprocess.Popen(["python", os.path.abspath('create_location_txt.py')]).wait()  # 得到斜框检测位置坐标的txt

    os.chdir(path_now)

    print('4')
    os.chdir(path_now)  # 返回原本工作目录防止bug
    # 输出mask并分割成单条染色体
    os.chdir('./6_backbone')
    subprocess.Popen(["python", os.path.abspath('demo.py')]).wait()  # 生成mask
    print('5')
    os.chdir(path_now)
    subprocess.Popen(["python", os.path.abspath('6_seg.py')]).wait()
    print('6')


def ChromesomeClassify(path):
    torch.cuda.empty_cache()  # 释放缓存
    # subprocess.Popen(["python", os.path.abspath('Predict.py')]).wait()  # 预测24
    main_classify(path)  # 预测24


def Each_Image_Process(img_path, filename):
    torch.cuda.empty_cache()  # 释放缓存
    print(filename)
    FunctionTools.REMOVE_ALL('./Processed_1')  # 清理文件夹
    shutil.copy(img_path, './Processed_1/A_TO_DO')
    shutil.copy(img_path, './WORKDIR/{}'.format(filename.split('.')[0]))  # 原图
    os.rename('./WORKDIR/{}/{}'.format(filename.split('.')[0], filename),
              './WORKDIR/{}/{}'.format(filename.split('.')[0], '原图' + filename))  # 改名
    print('对比度调节')
    torch.cuda.empty_cache()  # 释放缓存
    Debrring()
    print('去背景')
    torch.cuda.empty_cache()  # 释放缓存

    # QuBeijing()
    shutil.copy('./Processed_1/deblurring/{}'.format(filename), './Processed_1/deblurring_TO_DO')
    subprocess.Popen(["python", os.path.abspath('image_demo.py')]).wait()

    subprocess.Popen(["python", os.path.abspath('A_imgprocess.py')]).wait()
    shutil.copy('./Processed_1/test-JPEGImages/{}'.format(filename),
                './WORKDIR/{}'.format(filename.split('.')[0]))
    # 去背景的图片
    os.rename('./WORKDIR/{}/{}'.format(filename.split('.')[0], filename),
              './WORKDIR/{}/{}'.format(filename.split('.')[0], '去背景图' + filename))
    shutil.copy('./Processed_1/test-JPEGImages/{}'.format(filename), './5_WP/test-JPEGImages')
    FunctionTools.Clear_Folder('./5_WP/test-JPEGImages')
    shutil.copy('./Processed_1/test-JPEGImages/{}'.format(filename), './5_WP/test-JPEGImages')

    torch.cuda.empty_cache()  # 释放缓存

    CountChromesome()  # 染色体分割

    del_file('./out')
    del_file('./out_1')
    del_file('./Processed_1/out_single_chromesome')
    del_file('./Processed_1/out_single_chromesome_rotate_180')

    subprocess.Popen(["python", os.path.abspath('vertical0710.py')]).wait()  # 先垂直
    print('垂直化')
    subprocess.Popen(["python", os.path.abspath('Predict_2D.py')]).wait()  # 正立 倒立旋转

    path_n = './WORKDIR/{}/Chromesomes'.format(filename.split('.')[0])
    path_m = './out'
    if not os.path.exists(path_n):
        os.mkdir(path_n)

    # shutil.copytree('./Processed_1/out_single_chromesome_rotate_180',
    #                 './WORKDIR/{}/Chromesomes/'.format(filename.split('.')[0]))  # 单条染色体文件夹

    print('正立 倒立旋转')
    torch.cuda.empty_cache()  # 释放缓存

    # ChromesomeClassify('./Processed_1/out_single_chromesome_rotate_180/')  # 分类
    # FunctionTools.copy_folder_content_path(path_m, path_n)  # 分类好的图片
    # subprocess.Popen(["python", os.path.abspath('1_VHseg0728.py')]).wait()  # 输出核型图 腐蚀边缘
    # subprocess.Popen(["python", os.path.abspath('2_report0728.py')]).wait()  #

    ##shutil.copy('./HeXingFenXiTu/1.jpg', './WORKDIR/{}'.format(filename.split('.')[0]))  # 标准核型图

    # 描边
    root = os.path.abspath('5_WP')  # 修改为你对应的文件路径
    image = root + '/QuBeiJing_image/{}'.format(filename)  # 注意使用png图(jpg图片会转换成png图)
    save_image = root + '/' + 'CHROMESOME_EDGE/image.png'

    path1 = os.path.abspath('Processed_1/img_out')  # mask图转移
    path2 = os.path.abspath('5_WP/img_mask')
    FunctionTools.CopyPictureToPath(path1, path2)

    path3 = os.path.abspath('Processed_1/test-JPEGImages')  # 去背景图转移
    path4 = os.path.abspath('5_WP/QuBeiJing_image')
    FunctionTools.CopyPictureToPath(path3, path4)
    GainImageEdge(root, image, save_image, 123)
    shutil.copy(save_image, './WORKDIR/{}'.format(filename.split('.')[0]))

    # 保存坐标，保存每一条染色体的边缘
    path5 = os.path.abspath('Chrome_UI_ZZH/UIproject/5_WP/img_edge')
    path6 = os.path.abspath('Chrome_UI_ZZH/UIproject/5_WP/img_edge')
    FunctionTools.CopyPictureToPath(path5, path6)
    path7 = os.path.abspath('Chrome_UI_ZZH/UIproject/5_WP/img_edge')
    path8 = os.path.abspath('Chrome_UI_ZZH/UIproject/5_WP/img_edge')
    FunctionTools.CopyPictureToPath(path7, path8)

    print('清理文件夹')
    FunctionTools.REMOVE_ALL('./Processed_1')  # 清理文件夹
    FunctionTools.REMOVE_ALL('./out')
    FunctionTools.REMOVE_ALL('./out_1')
    FunctionTools.Clear_Folder('./HeXingFenXiTu')
    FunctionTools.Clear_Folder('./5_WP/test-JPEGImages')

    FunctionTools.Clear_Folder('./5_WP/gray_image_1')
    FunctionTools.Clear_Folder('./5_WP/gray_image_2')
    FunctionTools.Clear_Folder('./5_WP/CHROMESOME_EDGE')
    FunctionTools.Clear_Folder('./5_WP/img_mask')
    FunctionTools.Clear_Folder('./5_WP/QuBeiJing_image')
    FunctionTools.Clear_Folder('./5_WP/img_edge')

    print('完成')


# print('开始重命名，图片的输入文件夹：{}'.format(input_path))

# FunctionTools.REMOVE_ALL('./WORKDIR')
# FunctionTools.Clear_Folder('./5_WP/test-JPEGImages')
# os.chdir(input_path)
# for filename in os.listdir(input_path):
#    if filename.endswith('.jpg'):
#        new_name = new_name + 1
#        new_name_a = 'img_' + str(new_name)
#        os.rename(input_path + '/' + '/' + filename,
#                 str(input_path + '/' + new_name_a + '.jpg'))
#       print('{} is renamed as {}'.format(input_path + '/' + filename,
#                                          str(input_path + '/' + new_name_a + '.jpg')))
#       new_name = int(new_name)
#
#   elif filename.endswith('.png'):
#        new_name = new_name + 1
#        new_name_a = 'img_' + str(new_name)
#       os.rename(input_path + '/' + '/' + filename,
#                  str(input_path + '/' + new_name_a + '.jpg'))
#        print('{} is renamed as {}'.format(input_path + '/' + filename,
#                                           str(input_path + '/' + '/' + new_name_a + '.jpg')))
#        new_name = int(new_name)
#
# os.chdir(path_now)

if __name__ == '__main__':
    input_path = os.path.abspath('../A')  # 输入
    new_name = 0

    FunctionTools.REMOVE_ALL('./Processed_1')  # 清理文件夹
    FunctionTools.REMOVE_ALL('./out')
    FunctionTools.REMOVE_ALL('./out_1')
    FunctionTools.Clear_Folder('./HeXingFenXiTu')
    FunctionTools.Clear_Folder('./5_WP/test-JPEGImages')
    FunctionTools.Clear_Folder('./5_WP/gray_image_1')
    FunctionTools.Clear_Folder('./5_WP/gray_image_2')
    FunctionTools.Clear_Folder('./5_WP/CHROMESOME_EDGE')
    FunctionTools.Clear_Folder('./5_WP/img_mask')
    FunctionTools.Clear_Folder('./5_WP/QuBeiJing_image')
    FunctionTools.Clear_Folder('./5_WP/img_edge')

    fail_name_list = []  # 处理失败的图像

    for filename in os.listdir(input_path):  # 一张张地处理
        print('处理{}中'.format(filename))
        image_path = os.path.abspath(input_path + '/' + filename)
        save_path = './WORKDIR/{}'.format(filename.split('.')[0]) # 得改 坐标文件
        save_path= # 边缘图

        if not os.path.exists(save_path):
            os.makedirs(save_path)
            print('创建文件夹{}，开始处理....'.format(save_path))
            try:
                Each_Image_Process(image_path, filename)
            except:
                fail_name_list.append(filename)
                print('{}处理失败'.format(filename))
                continue

        # if not os.path.exists(save_path + '/' + 'Chromesomes'):
        #     os.makedirs(save_path + '/' + 'Chromesomes')
        #     print('创建文件夹{}'.format(save_path + '/' + 'Chromesomes'))

        torch.cuda.empty_cache()  # 释放缓存

    print(fail_name_list)
