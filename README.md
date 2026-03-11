# Brain MRI Segmentation using Attention U-Net

这个项目使用 **Attention U-Net** 对脑部 MRI 图像进行肿瘤分割。代码最初在 Kaggle 上编写，并针对脑部肿瘤分割任务进行了多项优化。

## 项目特点

1.  **改进的数据增强**：
    *   **弹性形变 (Elastic Deformation)**：模拟不同患者脑部结构的形态差异。
    *   **CLAHE 局部对比度增强**：提高 MRI 图像中肿瘤与正常组织的对比度。
    *   *随机旋转、翻转、亮度调整*等常规增强手段。

2.  **Attention U-Net 架构**：
    *   在标准 U-Net 的跳跃连接处引入 **Attention Gate（注意力门控）**，引导模型关注肿瘤区域，抑制无关特征。
    *   每个卷积块后加入 **BatchNormalization**，提高训练稳定性。

3.  **完善的后处理与分析**：
    *   **连通域分析**：去除预测中的噪声，保留最大的肿瘤区域。
    *   **肿瘤量化报告**：自动计算肿瘤像素面积、中心位置，并生成汇总报告。
    *   **3D 可视化**：将多层切片的分割结果堆叠，生成肿瘤的 3D 重建展示。

## 环境要求

项目运行所需的库可以通过以下命令安装：

```bash
pip install -r requirements.txt
```

## 数据集

本项目使用的是 Kaggle 上的 [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) 数据集。

如果你在本地运行，需要修改 `MRI.py` 中的 `root` 路径：

```python
root = '/path/to/your/dataset/kaggle_3m'
```

## 使用方法

直接运行主脚本即可开始训练和评估：

```bash
python MRI.py
```

训练完成后，会生成：
*   `training_metrics.png`：训练过程中的各项指标图表。
*   `3d_tumor.png`：肿瘤的 3D 重建图。
*   `attention_unet_brain_mri.h5`：保存的模型权重。

## 模型架构示意

模型采用 Encoder-Decoder 结构，在 Decoder 的每一层上采样后，通过 Attention Gate 结合 Encoder 的对应层特征，从而实现精准分割。

---
*本项目由 [luwentao0115](https://www.kaggle.com/code/luwentao0115/2025-04-19/edit) 开发并在 Kaggle 上运行通过。*
