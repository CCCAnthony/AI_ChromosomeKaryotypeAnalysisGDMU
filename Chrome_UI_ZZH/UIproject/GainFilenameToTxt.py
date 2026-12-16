import os
import sys


def Result_save(name, path):  # 保存输出结果
    dir_path = path
    full_path = dir_path + name + '.txt'
    file = open(full_path, 'w')

    return file


def find_picture(path):
    picture_list = []
    for filename in os.listdir(path):
        if filename.endswith('.jpg') or filename.endswith('.bmp') or filename.endswith('.png'):
            picture_list.append(os.path.splitext(filename)[0])

    return picture_list


def main():
    Picture_input_path = './5_WP/test-JPEGImages/'
    path1 = './5_WP/test-ImageSets/'
    filename = 'test_0.9'
    filelist = find_picture(Picture_input_path)

    # Result_save(filename, Picture_input_path)
    output = sys.stdout
    outputfile = open(path1 + filename + '.txt', 'w')
    sys.stdout = outputfile

    for item in filelist:
        print(item)

main()