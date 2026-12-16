import numpy as np
import random
import os


def MKD(path):  # 判断目录是否存在，若不存在则新建目录,各级目录一起创建，返回当前以下全部路径
    if not os.path.exists(path):
        os.makedirs(path)  #
    return path


def GetFileList(path, file_type):  # 获取文件夹下所有file_type后缀的文件名字，含后缀名
    filelist = []
    for filename in os.listdir(path):
        if os.path.splitext(filename)[1] == file_type:
            filelist.append(filename)
    return filelist


def CountFiles(path, file_type):  # 统计目录下的txt文件个数
    count = 0
    for root, dirname, filenames in os.walk(path):
        for filename in filenames:
            if os.path.splitext(filename)[1] == file_type:
                count += 1
    return count


def GetPathList(path):  # 获取文件夹下所有的子目录
    cate = []
    for x in os.listdir(path):
        if os.path.isdir(path + x):
            cate.append(x)
    return cate
