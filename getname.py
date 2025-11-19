import os

def save_image_names_to_txt(folder_path, output_file):
    try:
        # 获取文件夹中所有文件的名字
        file_names = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]
        
        # 过滤图片文件（扩展名可以根据需要调整）
        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')
        image_files = [f for f in file_names if f.lower().endswith(image_extensions)]
        
        # 将图片文件名写入到 txt 文件中
        with open(output_file, 'w', encoding='utf-8') as txt_file:
            for image_file in image_files:
                txt_file.write(image_file + '\n')
        
        print(f"成功将 {len(image_files)} 个图片文件名保存到 {output_file}")
    except Exception as e:
        print(f"发生错误: {e}")

# 示例用法
folder_path = 'dataset2/test'
output_file = 'test.txt'
save_image_names_to_txt(folder_path, output_file)

folder_path = 'dataset2/train'
output_file = 'train.txt'
save_image_names_to_txt(folder_path, output_file)