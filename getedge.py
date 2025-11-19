import cv2
import os
import glob
import numpy as np

def canny_with_otsu(channel):
    """
    对单通道图像使用 Otsu 算法计算阈值，
    并以该阈值作为 Canny 的上阈值，下阈值取其一半。
    """
    otsu_ret, _ = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    lower_thresh = 0.5 * otsu_ret
    upper_thresh = otsu_ret
    edges = cv2.Canny(channel, lower_thresh, upper_thresh)
    return edges

def compute_metrics(pred, label):
    """
    计算 recall 和 precision
    """
    pred_bin = pred > 0
    label_bin = label > 0

    TP = np.logical_and(pred_bin, label_bin).sum()
    FN = np.logical_and(~pred_bin, label_bin).sum()
    FP = np.logical_and(pred_bin, ~label_bin).sum()

    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0

    return recall, precision

# 设置文件夹路径
input_folder = 'dataset1/train'             # 原始图像文件夹
ground_truth_folder = 'edgemask/1'   # 边缘分割标签文件夹

# 获取所有图像路径
image_paths = glob.glob(os.path.join(input_folder, '*.*'))

# 用于累计每个通道的 recall
sum_metrics = {
    'H': {'recall': 0, 'precision': 0},
    'S': {'recall': 0, 'precision': 0},
    'V': {'recall': 0, 'precision': 0},
    'L': {'recall': 0, 'precision': 0},
    'a': {'recall': 0, 'precision': 0},
    'b': {'recall': 0, 'precision': 0},
}
count = 0

for image_path in image_paths:
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取：{image_path}")
        continue

    base_name = os.path.basename(image_path)
    label_path = os.path.join(ground_truth_folder, base_name.split('.')[0]+'.png')
    label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
    if label is None:
        print(f"未找到对应标签：{label_path}")
        continue

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    h, s, v = cv2.split(hsv)
    l, a, b = cv2.split(lab)

    # 每通道边缘
    edges = {
        'H': canny_with_otsu(h),
        'S': canny_with_otsu(s),
        'V': canny_with_otsu(v),
        'L': canny_with_otsu(l),
        'a': canny_with_otsu(a),
        'b': canny_with_otsu(b),
    }

    # 计算 recall 和 precision
    for channel in edges:
        recall, precision = compute_metrics(edges[channel], label)
        sum_metrics[channel]['recall'] += recall
        sum_metrics[channel]['precision'] += precision

    count += 1
    print(f"图像 {base_name} 已处理")

# 输出平均值
if count > 0:
    print("\n=== 所有图像平均指标 ===")
    for ch in ['H', 'S', 'V', 'L', 'a', 'b']:
        r = sum_metrics[ch]['recall'] / count
        p = sum_metrics[ch]['precision'] / count
        print(f"{ch} 通道 - Recall: {r:.4f}, Precision: {p:.4f}")

    avg_recall_hsv = np.mean([sum_metrics[c]['recall'] / count for c in ['H', 'S', 'V']])
    avg_prec_hsv = np.mean([sum_metrics[c]['precision'] / count for c in ['H', 'S', 'V']])

    avg_recall_lab = np.mean([sum_metrics[c]['recall'] / count for c in ['L', 'a', 'b']])
    avg_prec_lab = np.mean([sum_metrics[c]['precision'] / count for c in ['L', 'a', 'b']])

    print(f"\nHSV 平均 Recall: {avg_recall_hsv:.4f}, Precision: {avg_prec_hsv:.4f}")
    print(f"Lab 平均 Recall: {avg_recall_lab:.4f}, Precision: {avg_prec_lab:.4f}")
else:
    print("未处理任何图像")