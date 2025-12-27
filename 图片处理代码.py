import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 设置 Matplotlib 以支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class ImageProcessor:
    """
    图像处理类：封装直方图均衡化与Canny边缘检测。
    满足模块化设计要求，支持方法链调用。
    """

    def __init__(self):
        self.img_color = None
        self.img_gray = None
        self.img_equalized = None
        self.img_canny = None
        self.current_name = ""

    def load(self, path):
        """加载原始彩色图像并生成灰度副本用于算法处理"""
        if not os.path.exists(path):
            print(f"文件未找到: {path}")
            return self
        # 读取原始彩色图像用于展示
        self.img_color = cv2.imread(path)
        # 将BGR转为RGB供matplotlib正常显示颜色
        self.img_color = cv2.cvtColor(self.img_color, cv2.COLOR_BGR2RGB)
        # 转换为灰度图用于算法实现
        self.img_gray = cv2.cvtColor(self.img_color, cv2.COLOR_RGB2GRAY)
        self.current_name = os.path.basename(path)
        return self

    def equalize(self):
        """实现直方图均衡化算法"""
        if self.img_gray is not None:
            self.img_equalized = cv2.equalizeHist(self.img_gray)
        return self

    def canny(self, low=50, high=150):
        """使用Canny边缘检测算法提取图像轮廓"""
        if self.img_gray is not None:
            # 预处理：高斯滤波降噪
            blurred = cv2.GaussianBlur(self.img_gray, (5, 5), 0)
            self.img_canny = cv2.Canny(blurred, low, high)
        return self

    def get_psnr(self):
        """计算图像处理前后的峰值信噪比(PSNR)"""
        if self.img_gray is None or self.img_equalized is None:
            return 0.0
        mse = np.mean((self.img_gray.astype(float) - self.img_equalized.astype(float)) ** 2)
        if mse == 0: return 100
        # PSNR 计算公式
        return 20 * np.log10(255.0 / np.sqrt(mse))

    def show_all(self):
        """可视化演示：生成中间结果对比图"""
        if self.img_color is None: return self

        plt.figure(figsize=(15, 5))

        # 1. 原始图像（保留所有色彩因素）
        plt.subplot(1, 3, 1)
        plt.imshow(self.img_color)
        plt.title(f"原始彩色图像: {self.current_name}")
        plt.axis('off')

        # 2. 直方图均衡化结果（显示对比度增强效果）
        plt.subplot(1, 3, 2)
        plt.imshow(self.img_equalized, cmap='gray')
        psnr_val = self.get_psnr()
        plt.title(f"直方图均衡化 (PSNR: {psnr_val:.2f}dB)")
        plt.axis('off')

        # 3. Canny 边缘检测（提取轮廓结果）
        plt.subplot(1, 3, 3)
        plt.imshow(self.img_canny, cmap='gray')
        plt.title("Canny 边缘检测轮廓")
        plt.axis('off')

        plt.tight_layout()
        plt.show()
        return self


# ==========================================
# 主程序：执行图像处理任务
# ==========================================
if __name__ == "__main__":
    # 需要处理的图片文件列表
    image_files = ["1.webp", "2.webp", "3.webp", "4.jfif", "face.jfif", "flower.webp"]

    # 实例化处理类
    processor = ImageProcessor()

    for file in image_files:
        print(f"正在处理并演示: {file}")
        # 链式调用：加载 -> 均衡化 -> 边缘检测 -> 交互式展示
        (processor.load(file)
         .equalize()
         .canny(80, 160)
         .show_all())