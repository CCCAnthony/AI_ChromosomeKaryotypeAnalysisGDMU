import json
from PIL import Image, ImageDraw

# 读取 JSON 数据
with open('image.json', 'r') as f:
    data = json.load(f)

# 获取图像信息和路径
image_path = data['info']['folder'] + '/' + data['info']['name']
image = Image.open(image_path)

# 创建一个用于绘制的对象
draw = ImageDraw.Draw(image)

# 提取对象的 ROI 区域
for obj in data['objects']:
    segmentation = obj['segmentation']

    # 将分割点转换为元组列表
    points = [(x, y) for x, y in segmentation]

    # 绘制 ROI 区域
    draw.polygon(points, outline='red', fill=None)

# 保存带有 ROI 区域的图像
output_path = 'image_roi.jpg'
image.save(output_path)

print(f"ROI 区域已绘制并保存为 {output_path}！")