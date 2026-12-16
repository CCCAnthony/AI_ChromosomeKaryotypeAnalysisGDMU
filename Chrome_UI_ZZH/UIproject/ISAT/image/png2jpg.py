from PIL import Image

# 打开 PNG 图片
png_image = Image.open('image.png')

# 将 PNG 转换为 JPG
jpg_image = png_image.convert('RGB')

# 保存为 JPG 格式
jpg_image.save('image.jpg', 'JPEG')