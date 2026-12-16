import subprocess
import os
import shutil
import torch


# 给图片改名作好编号
def setting(s_path, d_path):
    encode_num = 0
    for filename in os.listdir(os.path.abspath(s_path)):
        encode_num += 1
        try:
            if filename.endswith('.jpg') or filename.endswith('.png'):
                new_name = str(encode_num) + '.jpg'
                os.rename(os.path.join(s_path, filename), os.path.join(d_path, new_name))
                print('文件重命名成功,{}->{}'.format(filename, new_name))
        except:
            print('文件重命名失败,{}可能存在重名'.format(filename))
            continue

    print('图片重命名完成')


# 传输图片到指定文件夹
def transport_image(s_path, d_folder):
    # 检查目标文件夹是否存在，如果不存在则创建
    if not os.path.exists(d_folder):
        os.makedirs(d_folder)

    # 复制图片到目标文件夹
    shutil.copy(s_path, d_folder)
    print(f"图片已复制到: {d_folder}")
    pass


def delete(path):
    try:
        # 删除指定的图片
        os.remove(path)
        print(f"图片已删除: {path}")
    except FileNotFoundError:
        print("文件未找到。")
    except PermissionError:
        print("没有权限删除文件。")
    except Exception as e:
        print(f"发生错误: {e}")


def Resolutation(image):  # cache1 去噪后的图片
    # 准备去噪
    try:
        subprocess.Popen(["python",
                          '../demo_batch_processed.py',
                          '--input_dir', './cache1/tmp',
                          '--result_dir', './cache1/img',
                          ]).wait()
        print('{}去噪成功'.format(image))
    except:
        print('{}去噪失败'.format(image))
        pass


def semanticSeg(image):  # cache2 语义分割后的图片
    try:
        subprocess.Popen(["python",
                          '../image_demo.py',
                          '--input_dir', './cache2/tmp/',
                          '--out-file', './cache2/mask',
                          '--config', 'Segformers.py',
                          '--checkpoint', '../work_dirs/segformer_mit-b3_8x1_1024x1024_160k_cityscapes/iter_157000.pth'
                          ]).wait()
        print('{}语义分割成功'.format(image))
    except:
        print('语义分割失败')
        pass


if __name__ == "__main__":
    # 设置路径
    s_folder = os.path.abspath('./data')  # 原始染色图数据
    d_folder = os.path.abspath('encoded_data')  # 编码后的数据
    # Processed_1/result_mask # 存放扣图mask
    # final_data # 存放最终dip结果
    # 数据集合 # 最终整理好的结果

    # 改名编码
    setting(s_folder, d_folder)

    # 逐张处理
    print('逐张处理')
    for filename in os.listdir(d_folder):
        if filename.endswith('.jpg'):
            # 去噪模块
            transport_image(os.path.join(d_folder, filename), './cache1/tmp')  # 传输图片到缓存文件夹
            torch.cuda.empty_cache()  # 释放VRAM
            Resolutation(filename)  # 去噪
            delete(os.path.join('./cache1/tmp', filename))  # 删除缓存文件夹中的图片

            # 语义分割模块
            transport_image(os.path.join('./cache1/img', filename), './cache2/tmp')
            semanticSeg(filename)  # 语义分割
            delete(os.path.join('./cache2/tmp', filename))

    # mask抠图
    print('开始抠图')
    subprocess.Popen(["python",
                      'imgprocess.py'
                      ])

    # 整理文件
    subprocess.Popen([
        "python",
        'collect_files.py'
    ])

    print('处理完成')

