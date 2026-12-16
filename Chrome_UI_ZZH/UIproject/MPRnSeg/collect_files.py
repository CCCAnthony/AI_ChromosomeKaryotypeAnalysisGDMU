import os
import shutil


def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"Directory created: {path}")
    else:
        print(f"Directory already exists: {path}")


def transport_image(s_path, d_folder):
    # 复制图片到目标文件夹
    shutil.copy(s_path, d_folder)
    print(f"图片已复制到: {d_folder}")
    pass


if __name__ == '__main__':
    path0 = os.path.abspath('./encoded_data')  # 编码后原始数据路径
    path1 = os.path.abspath('./cache1/img')  # 去噪后的图片路径
    path2 = os.path.abspath('./final_data')  # 去背景后的图片路径
    path4 = os.path.abspath('./数据集合')  # 语义分割后的图片路径

    for filename in os.listdir(path0):
        dir_name = os.path.splitext(filename)[0]
        make_dir(os.path.join(path4, dir_name))  # 创建数据集合文件夹

        transport_image(os.path.join(path0, filename), os.path.join(path4, dir_name))  # 传输编码后的图片
        os.rename(os.path.join(path4,dir_name, filename),
                  os.path.join(path4, dir_name, '原图' + filename))  # 重命名编码后的图片

        transport_image(os.path.join(path1, filename), os.path.join(path4, dir_name))  # 传输去噪后的图片
        os.rename(os.path.join(path4,dir_name, filename),
                  os.path.join(path4, dir_name, '去噪后' + filename))

        transport_image(os.path.join(path2, filename), os.path.join(path4, dir_name))  # 传输去背景后的图片
        os.rename(os.path.join(path4, dir_name, filename),
                  os.path.join(path4, dir_name, '去背景后' + filename))

        print("\n{}的所有图片传输完成".format(filename))
