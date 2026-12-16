from PIL import Image

# 读取图像
image_path = 'image.jpg'  # 第一幅图像的路径
mask_path = 'image_mask.jpg'    # 第二幅图像（掩码）的路径

image = Image.open(image_path).convert('L')  # 转换为灰度图
mask = Image.open(mask_path).convert('L')    # 转换为灰度图

# 确保掩码是二进制图像（0和255）
mask = mask.point(lambda p: p > 128 and 255)  # 将掩码转换为黑白

# 将图像和掩码逐像素相乘
result_image = Image.new('L', image.size)
for x in range(image.width):
    for y in range(image.height):
        pixel_value = image.getpixel((x, y)) * (mask.getpixel((x, y)) / 255)
        result_image.putpixel((x, y), int(pixel_value))

# 保存结果图像
result_image.save('image_seg.jpg')

# print("图像相乘已完成，结果已保存为 'image_seg.jpg'！")