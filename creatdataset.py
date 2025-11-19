import os
import cv2
import numpy as np
from utils import *

# 设置文件夹路径


rgb_folder1 = "dataset1/train" 
rgb_folder2 = "dataset1/test"
v_channel_folder = "dataset1/hsv"  

edge_folder = "dataset1/label/mask"   # 要进行边缘检测的文件夹，使用label来进行边缘检测
edges_output_folder = "dataset1/label/edge"   # 保存边缘检测结果的文件夹

# 创建输出文件夹（若不存在）
os.makedirs(v_channel_folder, exist_ok=True)
os.makedirs(edges_output_folder, exist_ok=True)


# 处理 RGB 图片，转换为 HSV 并提取 V 通道
for filename in os.listdir(rgb_folder1):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
        # 读取 RGB 图片
        img_path = os.path.join(rgb_folder1, filename)
        img_rgb = cv2.imread(img_path)

        # 转换为 HSV 格式
        img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2HSV)

        # 提取 V 通道
        h, s, v = cv2.split(img_hsv)

        # 保存 V 通道
        v_path = os.path.join(v_channel_folder, filename.split('.')[0]+'.png')
        cv2.imwrite(v_path, v)
        print(f"保存 V 通道: {v_path}")

for filename in os.listdir(rgb_folder2):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
        # 读取 RGB 图片
        img_path = os.path.join(rgb_folder2, filename)
        img_rgb = cv2.imread(img_path)

        # 转换为 HSV 格式
        img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2HSV)

        # 提取 V 通道
        h, s, v = cv2.split(img_hsv)

        # 保存 V 通道
        v_path = os.path.join(v_channel_folder, filename.split('.')[0]+'.png')
        cv2.imwrite(v_path, v)
        print(f"保存 V 通道: {v_path}")

# 处理边缘检测
# for filename in os.listdir(edge_folder):
#     if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
#         # 读取图像
#         img_path = os.path.join(edge_folder, filename)
#         img = keep_image_size_open(img_path)
#         img = np.array(img)

#         # 使用 Canny 边缘检测
#         edges = cv2.Canny(img, 100, 200)

#         # 保存边缘检测结果
#         edges_path = os.path.join(edges_output_folder, filename.split('.')[0]+'.png')
#         cv2.imwrite(edges_path, edges)
#         print(f"保存边缘检测图像: {edges_path}")