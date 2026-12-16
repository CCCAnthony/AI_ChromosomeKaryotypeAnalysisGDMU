from __future__ import print_function, division

import os.path
import sys
import platform
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import tkinter as tk
import datetime
import shutil
import signal
import subprocess
import cv2
from torchvision import transforms
from PIL import Image
from msda1 import *
from EDGE import GainImageEdge
from tkinter import filedialog
from abnormaldetection import predict1 as abd

# import blzl
# import demo, demo_batch_processed  # 对比度调节
# import image_demo, image_demo_batch_processed  # 去基底
# import A_imgprocess, A_imgprocess_batch_processed # 去基底
# import GainFilenameToTxt  # 染色体分割计数
# from OBBDetection.tools import test

path_now = os.getcwd()
platform = platform.platform().lower()


def DisplayImage(path):
    # 读取图像
    image = mpimg.imread(path)

    # 展示图像
    plt.imshow(image, cmap='gray')
    plt.axis('off')
    plt.title(path.split('/')[-1])
    plt.show()

    # image = cv2.imread(path)
    # cv2.imshow('image',image)

    ## 读取图像
    # image = Image.open(path).convert('RGB')
    # image.show()


# 染色体分类
def main_classify():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 判断是否有GPU
    print('--load weight')
    weight_path = os.path.abspath('./Weight/chrome_classifition.pth')
    print('--f{}'.format(weight_path))
    model = torch.load(weight_path, map_location='cuda:0')  # 加载模型
    print('--finished')
    model = model.to(device)  # 模型放到GPU上
    model.eval()  # 把模型转为test模式

    # path = "./Processed_1/final/"
    path = "./Processed_1/out_single_chromesome_rotate_180/"

    imgs = os.listdir(path)

    for img_name in imgs:

        img = Image.open(path + img_name).convert('RGB')
        # print('--transformer')
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation((10, 180)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ToTensor(),
            # Normalize a tensor image with mean and standard variance
            transforms.Normalize(0.5, 0.5)  # ((0.5,), (0.5,)),
        ])

        # print('--predict')
        img = test_transform(img)
        img = img.to(device)
        img = img.unsqueeze(0)
        outputs = model(img)  # 将图片输入到模型中
        _, predicted = outputs.max(1)

        pred_type = predicted.item()

        # print('--pred_type:', pred_type)

        if str(pred_type) == '0':  # 染色体分类 分类、异常检测的索引是0-23， 而出报告的索引是1-24
            save_image(path + img_name, './out/0' + '/' + img_name)  #
            save_image(path + img_name, './out_1/1' + '/' + img_name)
        elif str(pred_type) == '1':
            save_image(path + img_name, './out/1' + '/' + img_name)
            save_image(path + img_name, './out_1/2' + '/' + img_name)
        elif str(pred_type) == '2':
            save_image(path + img_name, './out/2' + '/' + img_name)
            save_image(path + img_name, './out_1/3' + '/' + img_name)
        elif str(pred_type) == '3':
            save_image(path + img_name, './out/3' + '/' + img_name)
            save_image(path + img_name, './out_1/4' + '/' + img_name)
        elif str(pred_type) == '4':
            save_image(path + img_name, './out/4' + '/' + img_name)
            save_image(path + img_name, './out_1/5' + '/' + img_name)
        elif str(pred_type) == '5':
            save_image(path + img_name, './out/5' + '/' + img_name)
            save_image(path + img_name, './out_1/6' + '/' + img_name)
        elif str(pred_type) == '6':
            save_image(path + img_name, './out/6' + '/' + img_name)
            save_image(path + img_name, './out_1/7' + '/' + img_name)
        elif str(pred_type) == '7':
            save_image(path + img_name, './out/7' + '/' + img_name)
            save_image(path + img_name, './out_1/8' + '/' + img_name)
        elif str(pred_type) == '8':
            save_image(path + img_name, './out/8' + '/' + img_name)
            save_image(path + img_name, './out_1/9' + '/' + img_name)
        elif str(pred_type) == '9':
            save_image(path + img_name, './out/9' + '/' + img_name)
            save_image(path + img_name, './out_1/10' + '/' + img_name)
        elif str(pred_type) == '10':
            save_image(path + img_name, './out/10' + '/' + img_name)
            save_image(path + img_name, './out_1/11' + '/' + img_name)
        elif str(pred_type) == '11':
            save_image(path + img_name, './out/11' + '/' + img_name)
            save_image(path + img_name, './out_1/12' + '/' + img_name)
        elif str(pred_type) == '12':
            save_image(path + img_name, './out/12' + '/' + img_name)
            save_image(path + img_name, './out_1/13' + '/' + img_name)
        elif str(pred_type) == '13':
            save_image(path + img_name, './out/13' + '/' + img_name)
            save_image(path + img_name, './out_1/14' + '/' + img_name)
        elif str(pred_type) == '14':
            save_image(path + img_name, './out/14' + '/' + img_name)
            save_image(path + img_name, './out_1/15' + '/' + img_name)
        elif str(pred_type) == '15':
            save_image(path + img_name, './out/15' + '/' + img_name)
            save_image(path + img_name, './out_1/16' + '/' + img_name)
        elif str(pred_type) == '16':
            save_image(path + img_name, './out/16' + '/' + img_name)
            save_image(path + img_name, './out_1/17' + '/' + img_name)
        elif str(pred_type) == '17':
            save_image(path + img_name, './out/17' + '/' + img_name)
            save_image(path + img_name, './out_1/18' + '/' + img_name)
        elif str(pred_type) == '18':
            save_image(path + img_name, './out/18' + '/' + img_name)
            save_image(path + img_name, './out_1/19' + '/' + img_name)
        elif str(pred_type) == '19':
            save_image(path + img_name, './out/19' + '/' + img_name)
            save_image(path + img_name, './out_1/20' + '/' + img_name)
        elif str(pred_type) == '20':
            save_image(path + img_name, './out/20' + '/' + img_name)
            save_image(path + img_name, './out_1/21' + '/' + img_name)
        elif str(pred_type) == '21':
            save_image(path + img_name, './out/21' + '/' + img_name)
            save_image(path + img_name, './out_1/22' + '/' + img_name)
        elif str(pred_type) == '22':
            save_image(path + img_name, './out/22' + '/' + img_name)
            save_image(path + img_name, './out_1/23' + '/' + img_name)
        elif str(pred_type) == '23':
            save_image(path + img_name, './out/23' + '/' + img_name)
            save_image(path + img_name, './out_1/24' + '/' + img_name)

    basic_situation_number = []  # 返回数目异常的列表
    Sex = []  # 性别
    basic_situation_number_out = None  # 输出

    for filename in os.listdir('./out_1/'):
        if len(os.listdir('./out_1/' + filename)) != int(2):
            basic_situation_number.append(filename)  # 非2都视为不正常
            if filename == str(23) and len(os.listdir('./out_1/' + '23')) == int(1) \
                    and len(os.listdir('./out_1/' + '24')) == int(1):  # xy男性的情况 只是考虑23号
                basic_situation_number.remove('23')

            if filename == str(24) and len(os.listdir('./out_1/' + '24')) != int(0):  # y染色体 只是考虑24号 男性
                basic_situation_number.remove('24')
                Sex.append('男性')

            if filename == str(24) and len(os.listdir('./out_1/' + '24')) == int(0) \
                    and len(os.listdir('./out_1/' + '23')) != int(0):  # 女性
                basic_situation_number.remove('24')
                Sex.append('女性')

            if len(basic_situation_number) == 0:  # list
                basic_situation_number.append(str('数目正常'))
                basic_situation_number_out = basic_situation_number[0]
            else:  # 针对异常的情况
                if '23' in basic_situation_number:
                    basic_situation_number.remove('23')
                    basic_situation_number.append('X')
                    print(basic_situation_number)
                elif '24' in basic_situation_number:
                    basic_situation_number.remove('24')
                    basic_situation_number.append('Y')
                    print(basic_situation_number)
                else:
                    pass

                basic_situation_number_out = str('染色体缺失:{}'.format(basic_situation_number))

    # print(basic_situation_number, Sex)

    return basic_situation_number_out, Sex  # 染色体


def save_image(image_path, save_path):  # 保存图片
    images = Image.open(image_path)
    images.save(save_path)


def Clear_Folder(image_path):  # 删除指定路径的文件夹
    shutil.rmtree(image_path)  # 删除文件夹中的所有内容
    os.mkdir(image_path)  # 创建一个空文件夹


def REMOVE_ALL(path):
    all_files = os.listdir(path)
    for filename in all_files:
        Clear_Folder(path + '/' + filename)


def del_file(path):  # 递归删除
    ls = os.listdir(path)
    for i in ls:
        c_path = os.path.join(path, i)
        if os.path.isdir(c_path):
            del_file(c_path)
        else:
            os.remove(c_path)


def Debrring():  # 对比度调节（单图）
    os.chdir(path_now)

    # demo.main()
    ## parser.add_argument('--input_dir', default='./Processed_1/A_TO_DO/', type=str, help='Input images')
    ## parser.add_argument('--result_dir', default='./Processed_1/deblurring/', type=str, help='Directory for results')

    # try:
    #     for filename in os.listdir('./Processed_1/A_TO_DO/'):
    #         image = os.path.join('./Processed_1/A_TO_DO/',filename)
    #         image = cv2.imread(image)
    #         smoothed_image = cv2.GaussianBlur(image, (5, 5), 0)
    #         save = os.path.join('./Processed_1/deblurring/',filename)
    #         cv2.imwrite(save,smoothed_image)
    # except:
    #     print('error')

    try:
        subprocess.Popen(["python", os.path.abspath('demo.py')]).wait()
    except:
        print('error')
    #
    return str('finished')


def Debrring_Batch_Processed():  # 对比度调节 （多图）
    os.chdir(path_now)
    # demo_batch_processed.main()
    # try:
    #     subprocess.Popen(["python", os.path.abspath('demo_batch_processed.py')]).wait()
    # except:
    #     print('error')
    try:
        assert len(os.listdir('./Processed_1/Demo_Batch_Processed/')) != 0, "dir is empty"
        for filename in os.listdir('./Processed_1/Demo_Batch_Processed/'):
            image = os.path.join('./Processed_1/Demo_Batch_Processed/', filename)
            image = cv2.imread(image)
            smoothed_image = cv2.GaussianBlur(image, (5, 5), 0)
            save = os.path.join('./Processed_1/deblurring/', filename)
            cv2.imwrite(save, smoothed_image)
    except:
        print('error')

    return str('finished')


def QuBeiJing():  # 去背景 （单图）
    os.chdir(path_now)
    # image_demo.main()
    # A_imgprocess.main()
    subprocess.Popen(["python", os.path.abspath('image_demo.py')]).wait()
    subprocess.Popen(["python", os.path.abspath('A_imgprocess.py')]).wait()

    return str('finished')


def QuBeiJing_Batch_Processed():  # 去背景 （多图）
    os.chdir(path_now)
    # image_demo_batch_processed.main()
    # A_imgprocess_batch_processed.main()
    subprocess.Popen(["python", os.path.abspath('image_demo_batch_processed.py')]).wait()
    subprocess.Popen(["python", os.path.abspath('A_imgprocess_batch_processed.py')]).wait()

    return str('finished')


def CountChomesome_single():  # 染色体计数
    REMOVE_ALL(os.path.abspath('./out'))
    REMOVE_ALL(os.path.abspath('./out_1'))
    REMOVE_ALL(os.path.abspath('./out_2'))
    # 获取当前工作目录
    os.chdir(path_now)
    # GainFilenameToTxt.main()
    subprocess.Popen(["python", os.path.abspath('GainFilenameToTxt.py')]).wait()  # 获取测试集图片的名称成.txt
    os.chdir('./OBBDetection')  # 进入工目录
    subprocess.Popen(
        ["python", 'tools/test.py', '--format-only', '--options', 'save_dir=../Weight/out.pkl']).wait()  # 得到输出权重
    os.chdir(path_now)  # 返回UI所在的工作目录
    os.chdir('./OBBDetection')  # 再次进入工作目录
    subprocess.Popen(["python", os.path.abspath('visBox_fromPkl.py')]).wait()  # 根据输出权重去旋转
    subprocess.Popen(["python", os.path.abspath('create_location_txt.py')]).wait()  # 得到斜框检测位置坐标的txt
    os.chdir(path_now)  # 返回原本工作目录防止bug
    # 输出mask并分割成单条染色体
    os.chdir('./6_backbone')
    subprocess.Popen(["python", os.path.abspath('demo.py')]).wait()  # 生成mask
    os.chdir(path_now)
    subprocess.Popen(["python", os.path.abspath('6_seg.py')]).wait()

    return str('finished')


def OutPut_ChromosomeKaryotypr():
    os.chdir(path_now)
    # REMOVE_ALL(os.path.abspath('./out'))
    # REMOVE_ALL(os.path.abspath('./out_1'))

    # 确保文件夹是空的
    print('清理文件')
    del_file('./out')
    del_file('./out_1')
    del_file('./out_2')
    del_file('./Processed_1/out_single_chromesome')
    del_file('./Processed_1/out_single_chromesome_rotate_180')

    while True:
        if CountChromesomeNumber('./out/1') != 0:
            del_file('./out')
            del_file('./out_1')
            del_file('./out_2')
        elif CountChromesomeNumber('./out/1') == 0:
            break
        else:
            continue
    print('清理完成')

    # 染色体分类
    print('染色体分类')
    subprocess.Popen(["python", os.path.abspath('vertical0710.py')]).wait()  # 先垂直
    subprocess.Popen(["python", os.path.abspath('Predict_2D.py')]).wait()  # 正立 倒立旋转
    # subprocess.Popen(["python", os.path.abspath('Predict.py')]).wait()  # 预测24
    print('预测24类')
    basic_situation_number, Sex = main_classify()  # 预测24

    # 异常检测
    print('异常检测')
    abd_list = abd.Abnormal_Detection()

    # 出报告
    print('出报告')
    subprocess.Popen(["python", os.path.abspath('1_VHseg0728.py')]).wait()  # 输出核型图 腐蚀边缘 out_1
    subprocess.Popen(["python", os.path.abspath('2_report0728.py')]).wait()  # out_2

    # 读取核型分析图
    print('读取读取核型分析图')
    DisplayImage(os.path.abspath("HeXingFenXiTu/1.jpg"))

    return str('finished'), basic_situation_number, Sex, abd_list  # 返回染色体数目异常，性别，异常检测结果


def ChromosomeStrokeEditing():  # 人工手动标记
    loading_C = subprocess.Popen('python MessageAboutLoading.py', shell=True,
                                 stdout=subprocess.PIPE,
                                 bufsize=1, preexec_fn=os.setsid)

    os.chdir(path_now + '/' + 'ISAT/')
    subprocess.Popen(['python', 'main.py']).wait()
    whetherfinished_A = 'finished'
    while True:
        if whetherfinished_A == 'finished':
            loading_C.terminate()
            loading_C.wait()
            os.killpg(loading_C.pid, signal.SIGTERM)
            break
        else:
            continue


def Overview0fCases():  # 病历报告
    os.chdir(path_now)
    # blzl.main()
    subprocess.Popen(['python', 'Overview0fCases.py'])


# 判断系统是windows,还是linux
def get_platform():
    sys_platform = platform.platform().lower()
    if "windows" in sys_platform:
        print("Windows")
    elif "macos" in sys_platform:
        print("Mac os")
    elif "linux" in sys_platform:
        print("Linux")
    else:
        print("其他系统")

    return sys_platform


def FindAndOpenPath(path):  # 打开指定路径文件夹
    historypath = os.path.abspath(path)
    pf = get_platform()

    if pf == "linux":
        subprocess.Popen(['xdg-open', historypath])
    elif pf == "windows":
        subprocess.Popen(f'explorer "{historypath}"')
    elif pf == "macos":
        subprocess.Popen(["open", historypath])


def folder():  # 选择文件夹
    root = tk.Tk()
    root.withdraw()

    # 判断系统是windows,还是linux
    # sys_platform = get_platform()
    # folder_path = None
    # if sys_platform == "Linux":
    #     folder_path = filedialog.askopenfilenames(title='选择图像文件夹', initialdir=os.path.sep)
    # elif sys_platform == "Windows":
    #     folder_path = filedialog.askopenfilenames(title='选择图像文件夹', initialdir=os.path.altsep)

    folder_path = filedialog.askopenfilename(title='选择图像文件夹')

    image_folder = os.path.dirname(folder_path)

    images = []
    for filename in os.listdir(image_folder):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            images.append(filename)

    return folder_path, images


def Build_Folder():  # 创建文件夹
    date = datetime.datetime.now().strftime('%Y-%m-%d %a %B')
    dir = os.path.join('./history', '{}'.format(date))
    isExists = os.path.exists(dir)

    if not isExists:  # 如果不存在则创建，否则不做任何操作
        os.mkdir(dir)
        os.chmod(dir, 0o777)  # 写入权限

    os.chmod(dir, 0o777)
    return os.path.abspath(dir)


def Rotate_Image(image_path, save_path):  # 旋转
    img = Image.open(image_path)
    img = img.rotate(90)  # 旋转图片，参数为角度，逆时针为正方向
    img.save(save_path)


def enlarge(image_path, save_path):  # -------------------------------------------------------------------------------
    img = Image.open(image_path)
    w = img.width  # 图片的宽
    h = img.height  # 图片的高
    img = img.resize((2 * w, 2 * h))
    img.save(save_path)


def reduce(image_path, save_path):  # --------------------------------------------------------------------------------
    img = Image.open(image_path)
    w = img.width  # 图片的宽
    h = img.height  # 图片的高
    ow = int(w / 2)
    oh = int(h / 2)
    img = img.resize((ow, oh))
    img.save(save_path)


def Delete(image_path):  # 删除指定路径文件
    os.remove(image_path)


def InitiateTheProgram():  # 启动指定路径的程序
    subprocess.Popen(['python', 'mainproject_fullscreen.py'])

    return str('finished')


def CountChromesomeNumber(folder_path):  # 数文件夹内的文件数量
    # count = 0
    # for filename in os.listdir(folder_path):
    #     count = count + 1
    #
    # return count

    return len(os.listdir(folder_path))


def Create_Edge(filename):
    # 清理缓存
    Clear_Folder('./5_WP/gray_image_1')
    Clear_Folder('./5_WP/gray_image_2')
    Clear_Folder('./5_WP/CHROMESOME_EDGE')
    Clear_Folder('./5_WP/img_mask')
    Clear_Folder('./5_WP/QuBeiJing_image')
    Clear_Folder('./5_WP/img_edge')

    root = os.path.abspath('5_WP')  # 修改为你对应的文件路径
    image = root + '/QuBeiJing_image/{}'.format(filename)  # 注意使用png图(jpg图片会转换成png图)
    save_image = root + '/' + 'CHROMESOME_EDGE/image.png'

    path1 = os.path.abspath('Processed_1/img_out')  # mask图转移
    path2 = os.path.abspath('5_WP/img_mask')
    CopyPictureToPath(path1, path2)

    path3 = os.path.abspath('Processed_1/test-JPEGImages')  # 去背景图转移
    path4 = os.path.abspath('5_WP/QuBeiJing_image')
    CopyPictureToPath(path3, path4)

    GainImageEdge(root, image, save_image, 123)  # 描边 123 是一个阈值，像素值0-255，低于123设置为0，高于123 设置为255，目的是二值化
    # shutil.copy(save_image, './WORKDIR/{}'.format(filename.split('.')[0]))

    return str('finished')


def CopyPictureToPath(input_path, save_path):  # 复制图片到指定的文件夹，用于批量操作
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    for filename in os.listdir(input_path):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            save_image(input_path + '/' + filename, save_path + '/' + filename)


def copy_folder_content_path(source_folder, destination_folder):
    # 检查源文件夹是否存在
    if not os.path.exists(source_folder):
        # print(f"源文件夹 '{source_folder}' 不存在")
        return

    # 创建目标文件夹
    os.makedirs(destination_folder, exist_ok=True)

    # 复制文件夹下的所有内容到目标文件夹
    for item in os.listdir(source_folder):
        source = os.path.join(source_folder, item)
        destination = os.path.join(destination_folder, item)
        if os.path.isdir(source):
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)
