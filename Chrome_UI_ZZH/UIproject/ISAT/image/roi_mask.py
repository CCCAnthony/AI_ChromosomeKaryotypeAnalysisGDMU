import json
from PIL import Image, ImageDraw

# 读取 JSON 数据
with open('image.json', 'r') as f:
    data = json.load(f)

# 获取图像信息和路径
image_path = data['info']['folder'] + '/' + data['info']['name']
image = Image.open(image_path)

# 创建一个白色背景的图像
output_image = Image.new('RGB', (data['info']['width'], data['info']['height']), 'black')
draw = ImageDraw.Draw(output_image)

# 提取对象的 ROI 区域
for obj in data['objects']:
    segmentation = obj['segmentation']

    # 将分割点转换为元组列表
    points = [(x, y) for x, y in segmentation]

    # 绘制 ROI 区域
    draw.polygon(points, fill='white')  # 用红色填充 ROI 区域

# 保存提取的图像
output_path = 'image_mask.jpg'
output_image.save(output_path)

print(f"提取的 ROI 区域已保存为 {output_path}！")