import cv2
import os
import glob

def adaptive_canny(channel):
    otsu_ret, _ = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lower_thresh = 0.5 * otsu_ret
    upper_thresh = otsu_ret
    # 应用 Canny 边缘检测
    edges = cv2.Canny(channel, lower_thresh, upper_thresh)
    return edges


# 设置输入文件夹和输出文件夹根目录路径
input_folder = 'dataset2/test'   # 请替换为你的图像文件夹路径
output_root = 'edgeset2'       # 请替换为保存结果的根文件夹路径
save = 'hsv/2'

# 为 HSV 和 Lab 结果创建独立的子文件夹
output_folder_hsv = os.path.join(output_root, 'HSV_edges')
output_folder_lab = os.path.join(output_root, 'Lab_edges')

os.makedirs(output_folder_hsv, exist_ok=True)
os.makedirs(output_folder_lab, exist_ok=True)

# 获取所有常见格式的图像文件路径
image_paths = glob.glob(os.path.join(input_folder, '*.*'))

# 设置 Canny 边缘检测的阈值参数（可根据需要调整）
threshold1 = 100
threshold2 = 200

for image_path in image_paths:
    # 读取图像（OpenCV 默认读取为 BGR 格式）
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取：{image_path}")
        continue

    # 转换到 HSV 和 Lab 颜色空间
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 分离 HSV 通道
    h, s, v = cv2.split(hsv_image)
    # 分离 Lab 通道
    l, a, b = cv2.split(lab_image)

    # 对每个通道分别进行 Canny 边缘检测
    # edges_h = adaptive_canny(h)
    # edges_s = adaptive_canny(s)
    # edges_v = adaptive_canny(v)

    # edges_l = adaptive_canny(l)
    # edges_a = adaptive_canny(a)
    # edges_b = adaptive_canny(b)

    # 构造输出文件名
    base_name = os.path.basename(image_path)
    name, ext = os.path.splitext(base_name)

    # # 保存 HSV 通道的边缘检测结果到 HSV_edges 文件夹
    # cv2.imwrite(os.path.join(output_folder_hsv, f'{name}_edges_H{ext}'), edges_h)
    # cv2.imwrite(os.path.join(output_folder_hsv, f'{name}_edges_S{ext}'), edges_s)
    # cv2.imwrite(os.path.join(output_folder_hsv, f'{name}_edges_V{ext}'), edges_v)
    cv2.imwrite(os.path.join(save, f'{name}.png'), v)

    # # 保存 Lab 通道的边缘检测结果到 Lab_edges 文件夹
    # cv2.imwrite(os.path.join(output_folder_lab, f'{name}_edges_L{ext}'), edges_l)
    # cv2.imwrite(os.path.join(output_folder_lab, f'{name}_edges_a{ext}'), edges_a)
    # cv2.imwrite(os.path.join(output_folder_lab, f'{name}_edges_b{ext}'), edges_b)


    print(f"处理完成：{base_name}")

print("所有图像已处理完成！")