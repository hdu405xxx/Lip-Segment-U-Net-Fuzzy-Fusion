import os
import re
import shutil  # 可选，用于备份或保存修改前的文件

# 文件夹路径
folder_a = "dataset/train"  # 文件夹 A 路径
folder_b = "dataset/label/mask"  # 文件夹 B 路径

# 正则模式，用于匹配文件名中的前后缀。
prefix = "edges_"
suffix = ".jpg_labelTrainIds"
pattern = rf"^(.*?){suffix}\.(jpg|png|jpeg|bmp)$"  # 可根据实际图片格式调整

# 遍历文件夹 B 的文件并重命名
for filename_b in os.listdir(folder_b):
    match = re.match(pattern, filename_b)
    if match:
        core_name = match.group(1)  # 提取核心文件名部分
        ext = match.group(2)  # 提取扩展名
        new_filename = f"{core_name}.png"  # 生成新的文件名

        # 检查文件夹 A 中是否有相同的核心文件名
        
        old_path = os.path.join(folder_b, filename_b)
        new_path = os.path.join(folder_b, new_filename)
        os.rename(old_path, new_path)
        print(f"重命名文件 {filename_b} 为 {new_filename}")

print("重命名完成。")