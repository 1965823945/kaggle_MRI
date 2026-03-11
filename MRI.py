import os
from glob import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
import elasticdeform

import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, concatenate, 
    Conv2DTranspose, Activation, BatchNormalization,
    Multiply, Add, GlobalAveragePooling2D, Dense, Reshape
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adamax

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
sns.set_style('darkgrid')

# ============================================
# 第一部分：数据准备（与原版相同）
# ============================================
root = '/kaggle/input/lgg-mri-segmentation/kaggle_3m'
paths_mask = glob(f'{root}/*/*_mask*')
paths_imgs = [x.replace('_mask', '') for x in paths_mask]

df = pd.DataFrame({'images': paths_imgs, 'masks': paths_mask})
df_trn, df_tmp = train_test_split(df, test_size=0.2, random_state=42)
df_vld, df_tst = train_test_split(df_tmp, test_size=0.5, random_state=42)

print(f"训练集: {len(df_trn)} 张")
print(f"验证集: {len(df_vld)} 张")
print(f"测试集: {len(df_tst)} 张")

img_shape = (128, 128, 1)
batch_size = 32

# ============================================
# 第二部分：改进的数据增强（新增）
# 新增：弹性形变 + CLAHE局部对比度增强
# ============================================
def apply_clahe(img):
    """
    CLAHE局部对比度增强
    原理：MRI图像对比度低，肿瘤和正常组织灰度差异小
    CLAHE在局部区域内增强对比度，让肿瘤边界更明显
    """
    img_uint8 = (img * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_uint8)
    return enhanced.astype(np.float32) / 255.0

def apply_elastic_deform(img, mask):
    """
    弹性形变
    原理：模拟不同患者脑部结构的形态差异
    对图像和mask施加相同的随机变形，保证标注仍然正确
    sigma控制变形强度，points控制变形网格密度
    """
    [img_def, mask_def] = elasticdeform.deform_random_grid(
        [img.squeeze(), mask.squeeze()],
        sigma=5,
        points=3,
        order=[3, 0]  # 图像用三次插值保持平滑，mask用最近邻保持二值
    )
    return img_def[..., np.newaxis], mask_def[..., np.newaxis]

def apply_random_rotation(img, mask):
    """随机旋转"""
    angle = np.random.uniform(-30, 30)
    M = cv2.getRotationMatrix2D((64, 64), angle, 1)
    img_rot = cv2.warpAffine(img.squeeze(), M, (128, 128))
    mask_rot = cv2.warpAffine(mask.squeeze(), M, (128, 128), flags=cv2.INTER_NEAREST)
    return img_rot[..., np.newaxis], mask_rot[..., np.newaxis]

def apply_random_brightness(img):
    """随机亮度调整"""
    factor = np.random.uniform(0.8, 1.2)
    img = img * factor
    return np.clip(img, 0, 1)

def gen_create(df, batch_size=32, augment=False):
    """
    改进的数据生成器
    augment=True时对训练数据进行增强
    augment=False时只做归一化（用于验证集和测试集）
    """
    images = df['images'].values
    masks = df['masks'].values
    
    while True:
        images, masks = shuffle(images, masks, random_state=None)
        
        for start in range(0, len(images), batch_size):
            end = min(start + batch_size, len(images))
            batch_imgs = []
            batch_masks = []
            
            for i in range(start, end):
                # 读取图像和mask（灰度图）
                img = cv2.imread(images[i], 0)
                msk = cv2.imread(masks[i], 0)
                
                # resize到128x128
                img = cv2.resize(img, (128, 128))
                msk = cv2.resize(msk, (128, 128))
                
                # 归一化到[0,1]
                img = img.astype(np.float32) / 255.0
                msk = msk.astype(np.float32) / 255.0
                
                # mask二值化
                msk[msk >= 0.5] = 1.0
                msk[msk < 0.5] = 0.0
                
                # 添加通道维度 (128,128) -> (128,128,1)
                img = img[..., np.newaxis]
                msk = msk[..., np.newaxis]
                
                if augment:
                    # CLAHE局部对比度增强（50%概率）
                    if np.random.random() > 0.5:
                        img = apply_clahe(img.squeeze())[..., np.newaxis]
                    
                    # 弹性形变（50%概率）
                    if np.random.random() > 0.5:
                        img, msk = apply_elastic_deform(img, msk)
                    
                    # 随机翻转（50%概率）
                    if np.random.random() > 0.5:
                        img = np.fliplr(img).copy()
                        msk = np.fliplr(msk).copy()
                    if np.random.random() > 0.5:
                        img = np.flipud(img).copy()
                        msk = np.flipud(msk).copy()
                    
                    # 随机旋转（50%概率）
                    if np.random.random() > 0.5:
                        img, msk = apply_random_rotation(img, msk)
                    
                    # 随机亮度（50%概率）
                    if np.random.random() > 0.5:
                        img = apply_random_brightness(img)
                    
                    # 确保mask仍然是二值的
                    msk[msk >= 0.5] = 1.0
                    msk[msk < 0.5] = 0.0
                
                batch_imgs.append(img)
                batch_masks.append(msk)
            
            yield np.array(batch_imgs), np.array(batch_masks)

gen_trn = gen_create(df_trn, batch_size=batch_size, augment=True)
gen_vld = gen_create(df_vld, batch_size=batch_size, augment=False)
gen_tst = gen_create(df_tst, batch_size=batch_size, augment=False)

# ============================================
# 第三部分：改进的U-Net模型（新增Attention Gate）
# ============================================
def attention_gate(x, g, inter_channels):
    """
    Attention Gate（注意力门控）
    
    原理：
    标准U-Net的跳跃连接直接把编码器特征拼接到解码器
    问题是编码器特征包含很多无关信息（比如正常脑组织）
    Attention Gate让模型学会"关注"重要区域（比如肿瘤）
    抑制不相关的特征响应
    
    参数：
    x: 编码器的特征（包含空间细节）
    g: 解码器的特征（包含语义信息）
    inter_channels: 中间层通道数
    """
    # 对编码器特征做1x1卷积降维
    theta_x = Conv2D(inter_channels, (1, 1), padding='same')(x)
    # 对解码器特征做1x1卷积降维
    phi_g = Conv2D(inter_channels, (1, 1), padding='same')(g)
    # 相加后通过ReLU和Sigmoid生成注意力权重
    add_xg = Add()([theta_x, phi_g])
    act = Activation('relu')(add_xg)
    psi = Conv2D(1, (1, 1), padding='same')(act)
    attention_weights = Activation('sigmoid')(psi)
    # 用注意力权重加权编码器特征
    out = Multiply()([x, attention_weights])
    return out

def conv_block(x, filters):
    """
    卷积块：Conv -> BN -> ReLU -> Conv -> BN -> ReLU
    每个卷积块包含两次卷积，每次后面跟BN和ReLU
    """
    x = Conv2D(filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x

def attention_unet():
    """
    Attention U-Net
    
    相比标准U-Net的改进：
    1. 每个卷积块后加入BatchNormalization（稳定训练，防止过拟合）
    2. 跳跃连接处加入Attention Gate（让模型关注肿瘤区域）
    3. 结构更清晰，每层filter数递增（64->128->256->512->1024）
    """
    inputs = Input(img_shape)
    
    # ---- 编码器（下采样）----
    # 每一层：卷积块 -> 保存特征 -> 池化缩小
    e1 = conv_block(inputs, 64)    # 128x128x64
    p1 = MaxPooling2D((2, 2))(e1)  # 64x64x64
    
    e2 = conv_block(p1, 128)       # 64x64x128
    p2 = MaxPooling2D((2, 2))(e2)  # 32x32x128
    
    e3 = conv_block(p2, 256)       # 32x32x256
    p3 = MaxPooling2D((2, 2))(e3)  # 16x16x256
    
    e4 = conv_block(p3, 512)       # 16x16x512
    p4 = MaxPooling2D((2, 2))(e4)  # 8x8x512
    
    # ---- 瓶颈层 ----
    bridge = conv_block(p4, 1024)  # 8x8x1024
    
    # ---- 解码器（上采样）----
    # 每一层：上采样 -> Attention Gate过滤编码器特征 -> 拼接 -> 卷积块
    
    u4 = Conv2DTranspose(512, (2, 2), strides=(2, 2), padding='same')(bridge)  # 16x16x512
    a4 = attention_gate(e4, u4, 256)  # 对e4做注意力过滤
    u4 = concatenate([u4, a4])        # 拼接
    d4 = conv_block(u4, 512)          # 16x16x512
    
    u3 = Conv2DTranspose(256, (2, 2), strides=(2, 2), padding='same')(d4)  # 32x32x256
    a3 = attention_gate(e3, u3, 128)
    u3 = concatenate([u3, a3])
    d3 = conv_block(u3, 256)          # 32x32x256
    
    u2 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(d3)  # 64x64x128
    a2 = attention_gate(e2, u2, 64)
    u2 = concatenate([u2, a2])
    d2 = conv_block(u2, 128)          # 64x64x128
    
    u1 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(d2)  # 128x128x64
    a1 = attention_gate(e1, u1, 32)
    u1 = concatenate([u1, a1])
    d1 = conv_block(u1, 64)           # 128x128x64
    
    # 输出层：1x1卷积 + Sigmoid，输出每个像素是肿瘤的概率
    outputs = Conv2D(1, (1, 1), activation='sigmoid')(d1)
    
    return Model(inputs=inputs, outputs=outputs)

# ============================================
# 第四部分：损失函数和评估指标（与原版相同）
# ============================================
def dice_coef(y_true, y_pred, smooth=100):
    """Dice系数：衡量预测和真实mask的重叠度，越接近1越好"""
    y_true_flat = K.flatten(y_true)
    y_pred_flat = K.flatten(y_pred)
    intersect = K.sum(y_true_flat * y_pred_flat)
    union = K.sum(y_true_flat) + K.sum(y_pred_flat)
    return (2 * intersect + smooth) / (union + smooth)

def dice_loss(y_true, y_pred, smooth=100):
    """Dice Loss：1 - Dice系数，用于处理类别不平衡问题"""
    return -dice_coef(y_true, y_pred, smooth)

def iou(y_true, y_pred, smooth=100):
    """IoU（交并比）：另一个衡量分割质量的指标"""
    intersect = K.sum(y_true * y_pred)
    summ = K.sum(y_true + y_pred)
    return (intersect + smooth) / (summ - intersect + smooth)

# ============================================
# 第五部分：编译和训练
# ============================================
model = attention_unet()
model.compile(
    optimizer=Adamax(learning_rate=1e-3),
    loss=dice_loss,
    metrics=['accuracy', iou, dice_coef]
)
model.summary()

# 回调函数
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

# 训练
hist = model.fit(
    gen_trn,
    epochs=50,
    verbose=1,
    validation_data=gen_vld,
    steps_per_epoch=len(df_trn) // batch_size,
    validation_steps=len(df_vld) // batch_size,
    callbacks=[reduce_lr, early_stop]
)

# ============================================
# 第六部分：可视化训练过程
# ============================================
def plot_metric(hist, trn_metric, vld_metric, condition):
    trn = hist.history[trn_metric]
    vld = hist.history[vld_metric]
    vld_idx = condition(vld)
    vld_best = vld[vld_idx]
    epochs = list(range(1, len(trn) + 1))
    
    plt.plot(epochs, trn, 'r-', label=f'Train {trn_metric}', linewidth=2)
    plt.plot(epochs, vld, 'g--', label=f'Val {vld_metric}', linewidth=2)
    plt.scatter(vld_idx + 1, vld_best, s=150, c='black', marker='o',
                label=f'Best epoch = {vld_idx + 1}')
    plt.title(f'Training & Validation {trn_metric}')
    plt.xlabel('Epochs')
    plt.ylabel(trn_metric)
    plt.legend()

plt.figure(figsize=(12, 10))
plt.subplot(2, 2, 1)
plot_metric(hist, 'accuracy', 'val_accuracy', np.argmax)
plt.subplot(2, 2, 2)
plot_metric(hist, 'loss', 'val_loss', np.argmin)
plt.subplot(2, 2, 3)
plot_metric(hist, 'iou', 'val_iou', np.argmax)
plt.subplot(2, 2, 4)
plot_metric(hist, 'dice_coef', 'val_dice_coef', np.argmax)
plt.tight_layout()
plt.savefig('training_metrics.png', dpi=150)
plt.show()

# ============================================
# 第七部分：后处理模块（新增）
# 包含：连通域分析、体积量化、报告生成
# ============================================
def post_process(pred_mask, pixel_spacing=1.0):
    """
    后处理模块
    
    功能：
    1. 连通域分析：去掉小的噪声区域，只保留最大的肿瘤区域
    2. 体积量化：计算肿瘤面积和估算体积
    3. 位置分析：确定肿瘤在图像中的位置
    
    参数：
    pred_mask: 模型预测的mask (128x128)
    pixel_spacing: 每个像素对应的实际尺寸(mm)，默认1.0
    """
    # 二值化
    binary_mask = (pred_mask.squeeze() > 0.5).astype(np.uint8)
    
    # 连通域分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    
    # 如果没有检测到肿瘤
    if num_labels <= 1:
        return {
            'tumor_detected': False,
            'cleaned_mask': np.zeros_like(binary_mask),
            'tumor_area_pixels': 0,
            'tumor_area_mm2': 0,
            'tumor_center': None,
            'num_components': 0
        }
    
    # 去掉背景（label=0），找到最大的连通域
    # stats格式：[x, y, width, height, area]
    component_areas = stats[1:, cv2.CC_STAT_AREA]  # 跳过背景
    largest_idx = np.argmax(component_areas) + 1     # +1因为跳过了背景
    
    # 只保留最大连通域，去掉小噪声
    cleaned_mask = np.zeros_like(binary_mask)
    cleaned_mask[labels == largest_idx] = 1
    
    # 计算肿瘤面积
    tumor_area_pixels = int(np.sum(cleaned_mask))
    tumor_area_mm2 = tumor_area_pixels * (pixel_spacing ** 2)
    
    # 肿瘤中心位置
    tumor_center = centroids[largest_idx]
    
    # 肿瘤边界框
    x = stats[largest_idx, cv2.CC_STAT_LEFT]
    y = stats[largest_idx, cv2.CC_STAT_TOP]
    w = stats[largest_idx, cv2.CC_STAT_WIDTH]
    h = stats[largest_idx, cv2.CC_STAT_HEIGHT]
    
    return {
        'tumor_detected': True,
        'cleaned_mask': cleaned_mask,
        'tumor_area_pixels': tumor_area_pixels,
        'tumor_area_mm2': round(tumor_area_mm2, 2),
        'tumor_center': (round(tumor_center[0], 1), round(tumor_center[1], 1)),
        'bounding_box': (x, y, w, h),
        'num_components_before_cleaning': num_labels - 1,
        'confidence': round(float(np.mean(pred_mask.squeeze()[cleaned_mask == 1])), 3)
    }

def generate_report(results_list):
    """
    生成肿瘤量化报告
    
    输入：多张切片的分析结果列表
    输出：汇总报告
    """
    detected = [r for r in results_list if r['tumor_detected']]
    
    report = {
        'total_slices': len(results_list),
        'slices_with_tumor': len(detected),
        'total_tumor_area_pixels': sum(r['tumor_area_pixels'] for r in detected),
        'avg_tumor_area_pixels': round(np.mean([r['tumor_area_pixels'] for r in detected]), 1) if detected else 0,
        'max_tumor_area_pixels': max([r['tumor_area_pixels'] for r in detected]) if detected else 0,
        'avg_confidence': round(np.mean([r['confidence'] for r in detected]), 3) if detected else 0
    }
    
    print("=" * 50)
    print("       脑部MRI肿瘤分割量化报告")
    print("=" * 50)
    print(f"  分析切片总数:        {report['total_slices']}")
    print(f"  检测到肿瘤的切片数:  {report['slices_with_tumor']}")
    print(f"  肿瘤总面积(像素):    {report['total_tumor_area_pixels']}")
    print(f"  平均肿瘤面积(像素):  {report['avg_tumor_area_pixels']}")
    print(f"  最大肿瘤面积(像素):  {report['max_tumor_area_pixels']}")
    print(f"  平均预测置信度:      {report['avg_confidence']}")
    print("=" * 50)
    
    return report

# ============================================
# 第八部分：测试 + 后处理 + 可视化
# ============================================
results_list = []

# 随机选20张测试图片进行分析
test_indices = np.random.choice(len(df_tst), size=min(20, len(df_tst)), replace=False)

for idx in test_indices:
    # 读取原图和真实mask
    img = cv2.imread(df_tst['images'].iloc[idx], 0)
    true_mask = cv2.imread(df_tst['masks'].iloc[idx], 0)
    
    img_resized = cv2.resize(img, (128, 128))
    true_mask_resized = cv2.resize(true_mask, (128, 128))
    
    # 预处理
    img_input = img_resized.astype(np.float32) / 255.0
    img_input = img_input[np.newaxis, :, :, np.newaxis]
    
    # 模型预测
    pred_mask = model.predict(img_input, verbose=0)
    
    # 后处理
    result = post_process(pred_mask)
    results_list.append(result)
    
    # 可视化（只展示检测到肿瘤的）
    if result['tumor_detected']:
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        axes[0].imshow(img_resized, cmap='gray')
        axes[0].set_title('Original MRI')
        axes[0].axis('off')
        
        axes[1].imshow(true_mask_resized, cmap='gray')
        axes[1].set_title('Ground Truth')
        axes[1].axis('off')
        
        axes[2].imshow(pred_mask.squeeze() > 0.5, cmap='gray')
        axes[2].set_title('Raw Prediction')
        axes[2].axis('off')
        
        axes[3].imshow(result['cleaned_mask'], cmap='gray')
        # 画边界框
        bbox = result['bounding_box']
        rect = plt.Rectangle((bbox[0], bbox[1]), bbox[2], bbox[3],
                            linewidth=2, edgecolor='red', facecolor='none')
        axes[3].add_patch(rect)
        axes[3].set_title(f"Post-processed\nArea: {result['tumor_area_pixels']}px")
        axes[3].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        print(f"  肿瘤面积: {result['tumor_area_pixels']} pixels")
        print(f"  肿瘤中心: {result['tumor_center']}")
        print(f"  预测置信度: {result['confidence']}")
        print()

# 生成汇总报告
report = generate_report(results_list)

# ============================================
# 第九部分：3D可视化（新增）
# 简单的3D肿瘤重建展示
# ============================================
def visualize_3d_tumor(df_test, model, num_slices=30):
    """
    3D肿瘤可视化
    
    原理：把多张切片的分割结果堆叠起来
    用matplotlib的3D散点图展示肿瘤的空间分布
    """
    all_masks = []
    
    indices = np.random.choice(len(df_test), size=min(num_slices, len(df_test)), replace=False)
    indices = np.sort(indices)
    
    for idx in indices:
        img = cv2.imread(df_test['images'].iloc[idx], 0)
        img = cv2.resize(img, (128, 128))
        img = img.astype(np.float32) / 255.0
        img = img[np.newaxis, :, :, np.newaxis]
        
        pred = model.predict(img, verbose=0)
        pred_binary = (pred.squeeze() > 0.5).astype(np.uint8)
        all_masks.append(pred_binary)
    
    # 堆叠成3D体积
    volume = np.stack(all_masks, axis=0)  # (num_slices, 128, 128)
    
    # 获取肿瘤体素坐标
    z, y, x = np.where(volume == 1)
    
    if len(x) == 0:
        print("未检测到肿瘤区域，无法生成3D可视化")
        return
    
    # 3D散点图
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 降采样显示（太多点会很慢）
    max_points = 2000
    if len(x) > max_points:
        sample_idx = np.random.choice(len(x), max_points, replace=False)
        x, y, z = x[sample_idx], y[sample_idx], z[sample_idx]
    
    ax.scatter(x, y, z, c=z, cmap='Reds', alpha=0.6, s=1)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Slice')
    ax.set_title('3D Tumor Reconstruction')
    
    plt.savefig('3d_tumor.png', dpi=150)
    plt.show()
    
    print(f"总肿瘤体素数: {np.sum(volume)}")
    print(f"分析切片数: {len(all_masks)}")

visualize_3d_tumor(df_tst, model)

# ============================================
# 第十部分：保存模型
# ============================================
model.save('attention_unet_brain_mri.h5')
print("模型已保存: attention_unet_brain_mri.h5")