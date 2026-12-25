[English](./README.md) | 简体中文

# SesameX Model Zoo

适用平台为 **NX-3000-D008-M**、**NX-5000-D016-M** 和 **NX-7100-D032-L**。

**版本** [VERSION](./VERSION) · **变更记录** [CHANGELOG.md](./CHANGELOG.md)

SesameX Model Zoo 提供视觉、机器人控制、语音与多模态模型的部署示例。
每个模型系列由独立的 GitHub 仓库维护，包含模型转换说明、预编译模型、推理示例和评测报告。

```text
选择模型 → 查看 Sample 简介 → 获取模型仓库 → 板端推理 → 性能与精度验证
```

## 支持平台

| 平台 | 说明 |
|---|---|
| NX-5000-D016-M | 模型包位于各模型仓库的 `model/c1200/`。 |
| NX-3000-D008-M | 模型包位于各模型仓库的 `model/a1000/`。 |
| NX-7100-D032-L | 模型包位于各模型仓库的 `model/a2000l/`。 |

## 仓库结构

```text
sesamex-model-zoo/
├── samples/vision/        # 视觉模型，每个系列一个目录
├── samples/robotics/      # 机器人控制
├── samples/embodied/      # 语音与多模态模型
├── utils/py_utils/        # Python 示例的模型与测试数据路径工具
├── utils/tools/           # 环境配置与模型索引生成工具
├── datasets/              # 数据集准备说明与脚本
├── docs/                  # 发布说明、模型清单与评测数据
├── pybsnn/                # NX-3000-D008-M 和 NX-5000-D016-M 各自的 Python 安装包
└── init_env.sh            # 板端 PyBSNN 安装脚本
```

## 模型索引

测试采用 BSTNNX 8.3.1、libbsnnrt 0.13.0 和 Batch 1。图像尺寸按高 × 宽排列。
FPS 由 C++ 同步推理耗时折算，仅计 `bsnn_run` 和 `bsnn_wait`。多包模型按各包时延各计一次后求和，不含重复调用、段间处理和 CPU 前后处理。

NX-7100-D032-L 采用 bst_ai_tools 2.2.0（FP16）和 libbsnnrt v1.5.7，FPS 为 `bsnn-sampbench` 纯推理吞吐（硬件管线并行度 4；`yolov13` 为 1）。精度和测法不同（NX-7100-D032-L 为 FP16，其余以 INT8 为主），NX-7100-D032-L 列不能与另两列直接比较。输入尺寸或权重不同的同名模型分行列出，括号注明版本；“—”表示该平台没有此规格。`hgnetv2` 的 NX-7100-D032-L 数值来自 Paddle 诊断版本的板端实测。

<!-- index:start -->

共 51 个模型系列、267 个模型规格。点击 Sample 查看简介并进入对应的 GitHub 仓库。

### 视觉类

| 模型 | Sample | 任务 | 输入 (H×W) | NX-7100-D032-L (FPS) | NX-5000-D016-M (FPS) | NX-3000-D008-M (FPS) |
|---|---|---|---|---:|---:|---:|
| faster_rcnn_R_50_C4_1x | [faster_rcnn](./samples/vision/faster_rcnn) | 目标检测 | 640×640 | — | 63.60 | 39.57 |
| faster_rcnn_R_50_C4_3x | [faster_rcnn](./samples/vision/faster_rcnn) | 目标检测 | 640×640 | — | 63.83 | 39.87 |
| faster_rcnn_R_50_DC5_1x | [faster_rcnn](./samples/vision/faster_rcnn) | 目标检测 | 640×640 | — | 24.48 | 15.81 |
| faster_rcnn_R_50_DC5_3x | [faster_rcnn](./samples/vision/faster_rcnn) | 目标检测 | 640×640 | — | 24.49 | 15.81 |
| faster_rcnn_R_50_FPN_1x | [faster_rcnn](./samples/vision/faster_rcnn) | 目标检测 | 640×640 | — | 44.77 | 27.01 |
| faster_rcnn_R_50_FPN_3x | [faster_rcnn](./samples/vision/faster_rcnn) | 目标检测 | 640×640 | — | 44.75 | 26.94 |
| faster_rcnn_R_101_C4_3x | [faster_rcnn](./samples/vision/faster_rcnn) | 目标检测 | 640×640 | — | 38.40 | 23.86 |
| faster_rcnn_R_101_DC5_3x | [faster_rcnn](./samples/vision/faster_rcnn) | 目标检测 | 640×640 | — | 19.52 | 12.48 |
| faster_rcnn_R_101_FPN_3x | [faster_rcnn](./samples/vision/faster_rcnn) | 目标检测 | 640×640 | — | 30.47 | 18.48 |
| faster_rcnn_X_101_32x8d_FPN_3x | [faster_rcnn](./samples/vision/faster_rcnn) | 目标检测 | 640×640 | — | 21.72 | 13.29 |
| fcos-resnet50-det | [fcos](./samples/vision/fcos) | 目标检测 | 640×640 | — | 19.82 | 13.01 |
| rtdetr_r18vd | [rtdetr](./samples/vision/rtdetr) | 目标检测 | 640×640 | — | 83.97 | 54.17 |
| yolov5n-det | [yolov5](./samples/vision/yolov5) | 目标检测 | 640×640 | — | 101.58 | 45.10 |
| yolov5s-det | [yolov5](./samples/vision/yolov5) | 目标检测 | 640×640 | 1054.95 | 72.25 | 36.84 |
| yolov5m-det (BST ReLU) | [yolov5](./samples/vision/yolov5) | 目标检测 | 640×640 | — | 145.54 | 87.35 |
| yolov5m-det | [yolov5](./samples/vision/yolov5) | 目标检测 | 640×640 | 518.60 | — | — |
| yolov5l-det | [yolov5](./samples/vision/yolov5) | 目标检测 | 640×640 | 272.97 | 27.18 | 16.06 |
| yolov5x-det | [yolov5](./samples/vision/yolov5) | 目标检测 | 640×640 | 143.23 | — | — |
| yolov8n-det (SiLU) | [yolov8](./samples/vision/yolov8) | 目标检测 | 640×640 | 1084.60 | 120.19 | 51.65 |
| yolov8s-det (SiLU) | [yolov8](./samples/vision/yolov8) | 目标检测 | 640×640 | 683.53 | 85.84 | 42.80 |
| yolov8m-det (SiLU) | [yolov8](./samples/vision/yolov8) | 目标检测 | 640×640 | 343.29 | 50.58 | 26.49 |
| yolov8l-det (SiLU) | [yolov8](./samples/vision/yolov8) | 目标检测 | 640×640 | 193.57 | 34.92 | 18.83 |
| yolov8x-det (SiLU) | [yolov8](./samples/vision/yolov8) | 目标检测 | 640×640 | 127.76 | 25.28 | 14.09 |
| yolov8n-det (BST ReLU) | [yolov8_bst_modified](./samples/vision/yolov8_bst_modified) | 目标检测 | 640×640 | — | 428.25 | 227.53 |
| yolov9t-det | [yolov9](./samples/vision/yolov9) | 目标检测 | 640×640 | 773.40 | 65.18 | 28.24 |
| yolov9s-det | [yolov9](./samples/vision/yolov9) | 目标检测 | 640×640 | 589.62 | 54.12 | 25.60 |
| yolov9m-det | [yolov9](./samples/vision/yolov9) | 目标检测 | 640×640 | 326.80 | 36.72 | 19.50 |
| yolov9c-det | [yolov9](./samples/vision/yolov9) | 目标检测 | 640×640 | 271.30 | 35.10 | 18.71 |
| yolov9e-det | [yolov9](./samples/vision/yolov9) | 目标检测 | 640×640 | 90.43 | 15.55 | 7.74 |
| yolov10n-det (BST ReLU6) | [yolov10](./samples/vision/yolov10) | 目标检测 | 640×640 | — | 296.24 | 169.08 |
| yolov10n-det | [yolov10](./samples/vision/yolov10) | 目标检测 | 640×640 | 823.72 | — | — |
| yolov10s-det | [yolov10](./samples/vision/yolov10) | 目标检测 | 640×640 | 576.37 | 66.56 | 37.27 |
| yolov10m-det | [yolov10](./samples/vision/yolov10) | 目标检测 | 640×640 | 345.78 | 30.20 | 18.80 |
| yolov10b-det | [yolov10](./samples/vision/yolov10) | 目标检测 | 640×640 | 267.95 | 28.63 | 17.27 |
| yolov10l-det | [yolov10](./samples/vision/yolov10) | 目标检测 | 640×640 | 217.25 | 22.69 | 13.62 |
| yolov10x-det | [yolov10](./samples/vision/yolov10) | 目标检测 | 640×640 | 162.63 | 16.23 | 10.45 |
| yolov11n-det (BST ReLU6) | [yolo11](./samples/vision/yolo11) | 目标检测 | 640×640 | — | 308.20 | 169.26 |
| yolov11n-det | [yolo11](./samples/vision/yolo11) | 目标检测 | 640×640 | 1051.52 | — | — |
| yolov11s-det | [yolo11](./samples/vision/yolo11) | 目标检测 | 640×640 | 678.89 | 67.04 | 37.38 |
| yolov11m-det | [yolo11](./samples/vision/yolo11) | 目标检测 | 640×640 | 358.17 | 40.71 | 23.03 |
| yolov11l-det | [yolo11](./samples/vision/yolo11) | 目标检测 | 640×640 | 280.35 | 21.84 | 12.09 |
| yolov11x-det | [yolo11](./samples/vision/yolo11) | 目标检测 | 640×640 | 133.78 | 13.91 | 8.61 |
| yolov12n-det (BST ReLU6) | [yolov12](./samples/vision/yolov12) | 目标检测 | 640×640 | — | 42.72 | 34.39 |
| yolov12n-det | [yolov12](./samples/vision/yolov12) | 目标检测 | 640×640 | 606.06 | — | — |
| yolov12s-det | [yolov12](./samples/vision/yolov12) | 目标检测 | 640×640 | 422.12 | 20.03 | 13.07 |
| yolov12m-det | [yolov12](./samples/vision/yolov12) | 目标检测 | 640×640 | 249.56 | 10.77 | 7.13 |
| yolov12l-det | [yolov12](./samples/vision/yolov12) | 目标检测 | 640×640 | 157.83 | 6.05 | 4.04 |
| yolov12x-det | [yolov12](./samples/vision/yolov12) | 目标检测 | 640×640 | 84.50 | 4.10 | 2.45 |
| yolov13n-det | [yolov13](./samples/vision/yolov13) | 目标检测 | 640×640 | 201.23 | 27.08 | 14.82 |
| yolov13s-det | [yolov13](./samples/vision/yolov13) | 目标检测 | 640×640 | 164.19 | 15.87 | 8.37 |
| yolov13l-det | [yolov13](./samples/vision/yolov13) | 目标检测 | 640×640 | 35.90 | 5.36 | 3.11 |
| yolov13x-det | [yolov13](./samples/vision/yolov13) | 目标检测 | 640×640 | 24.21 | 3.79 | 2.06 |
| yolo26n-det (one2one) | [yolo26](./samples/vision/yolo26) | 目标检测 | 640×640 | — | 65.68 | 31.86 |
| yolo26n-det (one2many) | [yolo26](./samples/vision/yolo26) | 目标检测 | 640×640 | 1089.69 | — | — |
| yolo26s-det (one2one) | [yolo26](./samples/vision/yolo26) | 目标检测 | 640×640 | — | 47.76 | 26.66 |
| yolo26s-det (one2many) | [yolo26](./samples/vision/yolo26) | 目标检测 | 640×640 | 655.11 | — | — |
| yolo26m-det (one2one) | [yolo26](./samples/vision/yolo26) | 目标检测 | 640×640 | — | 29.34 | 16.87 |
| yolo26m-det (one2many) | [yolo26](./samples/vision/yolo26) | 目标检测 | 640×640 | 356.97 | — | — |
| yolo26l-det (one2one) | [yolo26](./samples/vision/yolo26) | 目标检测 | 640×640 | — | 21.73 | 11.42 |
| yolo26l-det (one2many) | [yolo26](./samples/vision/yolo26) | 目标检测 | 640×640 | 281.31 | — | — |
| yolo26x-det (one2one) | [yolo26](./samples/vision/yolo26) | 目标检测 | 640×640 | — | 14.17 | 8.06 |
| yolo26x-det (one2many) | [yolo26](./samples/vision/yolo26) | 目标检测 | 640×640 | 132.26 | — | — |
| yolo26n-obb | [yolo26](./samples/vision/yolo26) | 旋转框检测 | 1024×1024 | — | 27.54 | 12.82 |
| yolo26n-obb | [yolo26](./samples/vision/yolo26) | 旋转框检测 | 640×640 | 746.66 | — | — |
| yolo26s-obb | [yolo26](./samples/vision/yolo26) | 旋转框检测 | 1024×1024 | — | 18.23 | 9.93 |
| yolo26s-obb | [yolo26](./samples/vision/yolo26) | 旋转框检测 | 640×640 | 517.86 | — | — |
| yolo26m-obb | [yolo26](./samples/vision/yolo26) | 旋转框检测 | 1024×1024 | — | 12.16 | 6.56 |
| yolo26m-obb | [yolo26](./samples/vision/yolo26) | 旋转框检测 | 640×640 | 305.30 | — | — |
| yolo26l-obb | [yolo26](./samples/vision/yolo26) | 旋转框检测 | 1024×1024 | — | 8.79 | 4.54 |
| yolo26l-obb | [yolo26](./samples/vision/yolo26) | 旋转框检测 | 640×640 | 248.40 | — | — |
| yolo26x-obb | [yolo26](./samples/vision/yolo26) | 旋转框检测 | 1024×1024 | — | 5.45 | 3.34 |
| yolo26x-obb | [yolo26](./samples/vision/yolo26) | 旋转框检测 | 640×640 | 122.40 | — | — |
| edgenext_base | [edgenext](./samples/vision/edgenext) | 图像分类 | 256×256 | — | 19.54 | 13.48 |
| edgenext_small | [edgenext](./samples/vision/edgenext) | 图像分类 | 256×256 | 903.83 | 30.17 | 20.98 |
| edgenext_x_small | [edgenext](./samples/vision/edgenext) | 图像分类 | 256×256 | 992.53 | 35.04 | 23.76 |
| edgenext_xx_small | [edgenext](./samples/vision/edgenext) | 图像分类 | 256×256 | 1138.56 | 44.55 | 29.42 |
| fastvit_ma36 | [fastvit](./samples/vision/fastvit) | 图像分类（精度待优化） | 256×256 | 685.60 | 52.95 | 33.27 |
| fastvit_s12 | [fastvit](./samples/vision/fastvit) | 图像分类（精度待优化） | 256×256 | 2375.73 | 183.95 | 96.35 |
| fastvit_sa12 | [fastvit](./samples/vision/fastvit) | 图像分类（精度待优化） | 256×256 | 2041.97 | 145.14 | 82.25 |
| fastvit_sa24 | [fastvit](./samples/vision/fastvit) | 图像分类（精度待优化） | 256×256 | — | 89.48 | 55.16 |
| fastvit_sa36 | [fastvit](./samples/vision/fastvit) | 图像分类（精度待优化） | 256×256 | — | 64.70 | 41.51 |
| fastvit_t8 | [fastvit](./samples/vision/fastvit) | 图像分类（精度待优化） | 256×256 | 3178.05 | 252.62 | 120.90 |
| fastvit_t12 | [fastvit](./samples/vision/fastvit) | 图像分类（精度待优化） | 256×256 | — | 204.80 | 103.34 |
| googlenet | [googlenet](./samples/vision/googlenet) | 图像分类 | 224×224 | 2640.05 | 777.86 | 651.53 |
| hgnetv2-b0-cls | [hgnetv2](./samples/vision/hgnetv2) | 图像分类 | 224×224 | 3057.08 | 627.68 | 318.43 |
| hgnetv2-b1-cls | [hgnetv2](./samples/vision/hgnetv2) | 图像分类 | 224×224 | 2992.29 | 577.15 | 314.02 |
| hgnetv2-b2-cls | [hgnetv2](./samples/vision/hgnetv2) | 图像分类 | 224×224 | 2159.61 | 409.86 | 231.96 |
| hgnetv2-b3-cls | [hgnetv2](./samples/vision/hgnetv2) | 图像分类 | 224×224 | 1765.81 | 330.68 | 188.23 |
| hgnetv2-b4-cls | [hgnetv2](./samples/vision/hgnetv2) | 图像分类 | 224×224 | 1680.10 | 261.08 | 158.99 |
| hgnetv2-b5-cls | [hgnetv2](./samples/vision/hgnetv2) | 图像分类 | 224×224 | 816.83 | 149.04 | 91.19 |
| hgnetv2-b6-cls | [hgnetv2](./samples/vision/hgnetv2) | 图像分类 | 224×224 | 495.71 | 75.46 | 49.50 |
| mobilenetv1-cls | [mobilenetv1](./samples/vision/mobilenetv1) | 图像分类 | 224×224 | 4922.96 | 357.86 | 220.50 |
| mobilenetv1_100h.ra4_e3600_r224_in1k | [mobilenetv1](./samples/vision/mobilenetv1) | 图像分类 | 224×224 | 4651.16 | — | — |
| mobilenetv2-cls | [mobilenetv2](./samples/vision/mobilenetv2) | 图像分类 | 224×224 | — | 271.46 | 172.39 |
| mobilenetv2_100.ra_in1k | [mobilenetv2](./samples/vision/mobilenetv2) | 图像分类 | 224×224 | 4225.65 | — | — |
| mobilenetv2_110d.ra_in1k | [mobilenetv2](./samples/vision/mobilenetv2) | 图像分类 | 224×224 | 3575.90 | — | — |
| mobilenetv2_120d.ra_in1k | [mobilenetv2](./samples/vision/mobilenetv2) | 图像分类 | 224×224 | 2978.32 | — | — |
| mobilenetv2_140.ra_in1k | [mobilenetv2](./samples/vision/mobilenetv2) | 图像分类 | 224×224 | 3523.11 | — | — |
| mobilenetv3-large-cls | [mobilenetv3](./samples/vision/mobilenetv3) | 图像分类 | 224×224 | — | 298.87 | 191.64 |
| tf_mobilenetv3_large_075.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | 图像分类 | 224×224 | 2601.25 | — | — |
| tf_mobilenetv3_large_100.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | 图像分类 | 224×224 | 2485.03 | — | — |
| tf_mobilenetv3_large_minimal_100.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | 图像分类 | 224×224 | 4200.80 | — | — |
| tf_mobilenetv3_small_075.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | 图像分类 | 224×224 | 3166.96 | — | — |
| tf_mobilenetv3_small_100.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | 图像分类 | 224×224 | 3124.41 | — | — |
| tf_mobilenetv3_small_minimal_100.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | 图像分类 | 224×224 | 6177.42 | — | — |
| mobilenetv4-large-cls | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 384×384 | — | 175.47 | 113.18 |
| mobilenetv4-medium-cls | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 224×224 | — | 500.99 | 360.05 |
| mobilenetv4-small-cls | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 224×224 | — | 1129.51 | 819.66 |
| mobilenetv4_conv_large.e500_r256_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 256×256 | 1557.12 | — | — |
| mobilenetv4_conv_large.e600_r384_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 384×384 | 1094.91 | — | — |
| mobilenetv4_conv_medium.e500_r224_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 224×224 | 2661.56 | — | — |
| mobilenetv4_conv_medium.e500_r256_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 256×256 | 2598.82 | — | — |
| mobilenetv4_conv_small.e1200_r224_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 224×224 | 4690.21 | — | — |
| mobilenetv4_conv_small.e2400_r224_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 224×224 | 4918.60 | — | — |
| mobilenetv4_conv_small.e3600_r256_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 256×256 | 4636.28 | — | — |
| mobilenetv4_conv_small_050.e3000_r224_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | 图像分类 | 224×224 | 5337.03 | — | — |
| repghost_0_5x | [repghost](./samples/vision/repghost) | 图像分类 | 224×224 | — | 829.23 | 515.30 |
| repghost_0_8x | [repghost](./samples/vision/repghost) | 图像分类 | 224×224 | — | 732.60 | 469.19 |
| repghost_0_58x | [repghost](./samples/vision/repghost) | 图像分类 | 224×224 | — | 787.98 | 492.44 |
| repghost_1_0x | [repghost](./samples/vision/repghost) | 图像分类 | 224×224 | — | 677.91 | 436.12 |
| repghost_1_3x | [repghost](./samples/vision/repghost) | 图像分类 | 224×224 | — | 586.63 | 386.93 |
| repghost_1_5x | [repghost](./samples/vision/repghost) | 图像分类 | 224×224 | — | 527.54 | 349.09 |
| repghost_1_11x | [repghost](./samples/vision/repghost) | 图像分类 | 224×224 | — | 630.10 | 402.76 |
| repghost_2_0x | [repghost](./samples/vision/repghost) | 图像分类 | 224×224 | — | 451.27 | 308.08 |
| repvit_m0_9 | [repvit](./samples/vision/repvit) | 图像分类 | 224×224 | — | 292.39 | 194.25 |
| repvit_m1_0 | [repvit](./samples/vision/repvit) | 图像分类 | 224×224 | — | 249.26 | 174.47 |
| repvit_m1_1 | [repvit](./samples/vision/repvit) | 图像分类 | 224×224 | — | 253.41 | 173.63 |
| repvit_m1_5 | [repvit](./samples/vision/repvit) | 图像分类 | 224×224 | — | 150.48 | 105.56 |
| repvit_m2_3 | [repvit](./samples/vision/repvit) | 图像分类 | 224×224 | — | 100.48 | 69.58 |
| resnet18 | [resnet](./samples/vision/resnet) | 图像分类 | 224×224 | — | 817.96 | 510.21 |
| resnet18-cifar10 | [resnet](./samples/vision/resnet) | 图像分类 | 224×224 | — | 856.55 | 526.83 |
| resnet34 | [resnet](./samples/vision/resnet) | 图像分类 | 224×224 | — | 520.59 | 311.15 |
| resnet34-cifar10 | [resnet](./samples/vision/resnet) | 图像分类 | 224×224 | — | 534.13 | 317.98 |
| resnext50_32x4d_v1 | [resnext](./samples/vision/resnext) | 图像分类 | 224×224 | — | 396.06 | 253.21 |
| resnext50_32x4d_v2 | [resnext](./samples/vision/resnext) | 图像分类 | 224×224 | — | 396.57 | 253.04 |
| resnext101_32x8d | [resnext](./samples/vision/resnext) | 图像分类 | 224×224 | — | 142.26 | 80.15 |
| resnext101_64x4d | [resnext](./samples/vision/resnext) | 图像分类 | 224×224 | — | 147.16 | 82.70 |
| vit_base_patch16_224 (augreg2) | [vit](./samples/vision/vit) | 图像分类 | 224×224 | — | 14.50 | 9.87 |
| vit_base_patch16_224 | [vit](./samples/vision/vit) | 图像分类 | 224×224 | 586.51 | — | — |
| vit_large_patch16_224 | [vit](./samples/vision/vit) | 图像分类 | 224×224 | 197.33 | — | — |
| vit_small_patch16_224 | [vit](./samples/vision/vit) | 图像分类 | 224×224 | 1190.00 | — | — |
| vit_tiny_patch16_224 | [vit](./samples/vision/vit) | 图像分类 | 224×224 | 1679.73 | — | — |
| yolov8n-cls (SiLU) | [yolov8](./samples/vision/yolov8) | 图像分类 | 224×224 | — | 613.06 | 327.00 |
| yolov8n-cls (SiLU) | [yolov8](./samples/vision/yolov8) | 图像分类 | 640×640 | 2325.58 | — | — |
| yolov8s-cls (SiLU) | [yolov8](./samples/vision/yolov8) | 图像分类 | 224×224 | — | 482.47 | 277.73 |
| yolov8s-cls (SiLU) | [yolov8](./samples/vision/yolov8) | 图像分类 | 640×640 | 1464.13 | — | — |
| yolov8m-cls (SiLU) | [yolov8](./samples/vision/yolov8) | 图像分类 | 224×224 | — | 263.03 | 158.56 |
| yolov8m-cls (SiLU) | [yolov8](./samples/vision/yolov8) | 图像分类 | 640×640 | 636.13 | — | — |
| yolov8l-cls (SiLU) | [yolov8](./samples/vision/yolov8) | 图像分类 | 224×224 | — | 160.37 | 98.17 |
| yolov8l-cls (SiLU) | [yolov8](./samples/vision/yolov8) | 图像分类 | 640×640 | 314.76 | — | — |
| yolov8x-cls (SiLU) | [yolov8](./samples/vision/yolov8) | 图像分类 | 224×224 | — | 118.59 | 75.56 |
| yolov8x-cls (SiLU) | [yolov8](./samples/vision/yolov8) | 图像分类 | 640×640 | 203.54 | — | — |
| yolov11n-cls | [yolo11](./samples/vision/yolo11) | 图像分类 | 224×224 | — | 500.93 | 289.23 |
| yolov11n-cls | [yolo11](./samples/vision/yolo11) | 图像分类 | 640×640 | 1915.71 | — | — |
| yolov11s-cls | [yolo11](./samples/vision/yolo11) | 图像分类 | 224×224 | — | 395.99 | 242.13 |
| yolov11s-cls | [yolo11](./samples/vision/yolo11) | 图像分类 | 640×640 | 1209.19 | — | — |
| yolov11m-cls | [yolo11](./samples/vision/yolo11) | 图像分类 | 224×224 | — | 257.75 | 156.37 |
| yolov11m-cls | [yolo11](./samples/vision/yolo11) | 图像分类 | 640×640 | 644.33 | — | — |
| yolov11l-cls | [yolo11](./samples/vision/yolo11) | 图像分类 | 224×224 | — | 180.27 | 106.94 |
| yolov11l-cls | [yolo11](./samples/vision/yolo11) | 图像分类 | 640×640 | 493.83 | — | — |
| yolov11x-cls | [yolo11](./samples/vision/yolo11) | 图像分类 | 224×224 | — | 116.29 | 74.42 |
| yolov11x-cls | [yolo11](./samples/vision/yolo11) | 图像分类 | 640×640 | 217.63 | — | — |
| yolo26n-cls | [yolo26](./samples/vision/yolo26) | 图像分类 | 224×224 | — | 442.39 | 247.27 |
| yolo26n-cls | [yolo26](./samples/vision/yolo26) | 图像分类 | 640×640 | 2117.30 | — | — |
| yolo26s-cls | [yolo26](./samples/vision/yolo26) | 图像分类 | 224×224 | — | 349.45 | 211.39 |
| yolo26s-cls | [yolo26](./samples/vision/yolo26) | 图像分类 | 640×640 | 1251.85 | — | — |
| yolo26m-cls | [yolo26](./samples/vision/yolo26) | 图像分类 | 224×224 | — | 225.35 | 134.24 |
| yolo26m-cls | [yolo26](./samples/vision/yolo26) | 图像分类 | 640×640 | 654.87 | — | — |
| yolo26l-cls | [yolo26](./samples/vision/yolo26) | 图像分类 | 224×224 | — | 156.34 | 91.35 |
| yolo26l-cls | [yolo26](./samples/vision/yolo26) | 图像分类 | 640×640 | 499.13 | — | — |
| yolo26x-cls | [yolo26](./samples/vision/yolo26) | 图像分类 | 224×224 | — | 102.68 | 65.28 |
| yolo26x-cls | [yolo26](./samples/vision/yolo26) | 图像分类 | 640×640 | 217.93 | — | — |
| yolov8n-seg (SiLU) | [yolov8](./samples/vision/yolov8) | 实例分割 | 640×640 | 908.27 | 105.58 | 45.27 |
| yolov8s-seg (SiLU) | [yolov8](./samples/vision/yolov8) | 实例分割 | 640×640 | 539.67 | 74.83 | 36.87 |
| yolov8m-seg (SiLU) | [yolov8](./samples/vision/yolov8) | 实例分割 | 640×640 | 265.46 | 44.58 | 23.01 |
| yolov8l-seg (SiLU) | [yolov8](./samples/vision/yolov8) | 实例分割 | 640×640 | 150.31 | 30.75 | 16.35 |
| yolov8x-seg (SiLU) | [yolov8](./samples/vision/yolov8) | 实例分割 | 640×640 | 88.64 | 22.21 | 12.10 |
| yolov8n-seg (BST ReLU) | [yolov8_bst_modified](./samples/vision/yolov8_bst_modified) | 实例分割 | 640×640 | — | 402.80 | 217.75 |
| yolov9c-seg | [yolov9](./samples/vision/yolov9) | 实例分割 | 640×640 | 195.12 | 30.95 | 16.27 |
| yolov9e-seg | [yolov9](./samples/vision/yolov9) | 实例分割 | 640×640 | 79.18 | 14.62 | 7.27 |
| yolov11n-seg | [yolo11](./samples/vision/yolo11) | 实例分割 | 640×640 | 840.34 | 88.04 | 41.14 |
| yolov11s-seg | [yolo11](./samples/vision/yolo11) | 实例分割 | 640×640 | 519.48 | 60.15 | 32.80 |
| yolov11m-seg | [yolo11](./samples/vision/yolo11) | 实例分割 | 640×640 | 236.97 | 35.20 | 19.45 |
| yolov11l-seg | [yolo11](./samples/vision/yolo11) | 实例分割 | 640×640 | 199.04 | 20.15 | 11.02 |
| yolov11x-seg | [yolo11](./samples/vision/yolo11) | 实例分割 | 640×640 | 81.64 | 12.63 | 7.61 |
| yolo26n-seg | [yolo26](./samples/vision/yolo26) | 实例分割 | 640×640 | 867.39 | 63.17 | 29.31 |
| yolo26s-seg | [yolo26](./samples/vision/yolo26) | 实例分割 | 640×640 | 490.15 | 42.65 | 23.38 |
| yolo26m-seg | [yolo26](./samples/vision/yolo26) | 实例分割 | 640×640 | 218.50 | 26.65 | 14.81 |
| yolo26l-seg | [yolo26](./samples/vision/yolo26) | 实例分割 | 640×640 | 187.23 | 19.45 | 10.83 |
| yolo26x-seg | [yolo26](./samples/vision/yolo26) | 实例分割 | 640×640 | 74.40 | 12.43 | 7.43 |
| stdc | [stdc](./samples/vision/stdc) | 语义分割 | 480×640 | — | 264.92 | 165.20 |
| unet_512x512 | [unet_seg](./samples/vision/unet_seg) | 语义分割 | 512×512 | — | 35.07 | 22.73 |
| unet_512x1024 | [unet_seg](./samples/vision/unet_seg) | 语义分割 | 512×1024 | — | 18.67 | 10.80 |
| yolo26n-sem | [yolo26](./samples/vision/yolo26) | 语义分割 | 512×1024 | — | 75.69 | 31.83 |
| yolo26s-sem | [yolo26](./samples/vision/yolo26) | 语义分割 | 512×1024 | — | 51.14 | 25.69 |
| yolo26m-sem | [yolo26](./samples/vision/yolo26) | 语义分割 | 512×1024 | — | 31.25 | 16.08 |
| yolo26l-sem | [yolo26](./samples/vision/yolo26) | 语义分割 | 512×1024 | — | 21.72 | 10.75 |
| yolo26x-sem | [yolo26](./samples/vision/yolo26) | 语义分割 | 512×1024 | — | 13.52 | 8.08 |
| edge_sam | [edgesam](./samples/vision/edgesam) | 交互式分割 | 1024×1024 | — | 14.16 | 6.35 |
| edge_sam_3x | [edgesam](./samples/vision/edgesam) | 交互式分割 | 1024×1024 | — | 14.16 | 6.35 |
| yolov8n-pose (SiLU) | [yolov8](./samples/vision/yolov8) | 姿态估计 | 640×640 | 615.76 | 115.24 | 49.03 |
| yolov8s-pose (SiLU) | [yolov8](./samples/vision/yolov8) | 姿态估计 | 640×640 | 454.34 | 82.70 | 40.87 |
| yolov8m-pose (SiLU) | [yolov8](./samples/vision/yolov8) | 姿态估计 | 640×640 | 273.00 | 49.13 | 25.67 |
| yolov8l-pose (SiLU) | [yolov8](./samples/vision/yolov8) | 姿态估计 | 640×640 | 168.38 | 34.17 | 18.40 |
| yolov8x-pose (SiLU) | [yolov8](./samples/vision/yolov8) | 姿态估计 | 640×640 | 115.22 | 24.74 | 13.82 |
| yolov8n-pose (BST ReLU) | [yolov8_bst_modified](./samples/vision/yolov8_bst_modified) | 姿态估计 | 640×640 | — | 437.40 | 226.46 |
| yolov11n-pose | [yolo11](./samples/vision/yolo11) | 姿态估计 | 640×640 | 581.06 | 94.85 | 44.33 |
| yolov11s-pose | [yolo11](./samples/vision/yolo11) | 姿态估计 | 640×640 | 451.06 | 65.05 | 35.91 |
| yolov11m-pose | [yolo11](./samples/vision/yolo11) | 姿态估计 | 640×640 | 283.29 | 39.81 | 22.42 |
| yolov11l-pose | [yolo11](./samples/vision/yolo11) | 姿态估计 | 640×640 | 231.16 | 21.60 | 11.92 |
| yolov11x-pose | [yolo11](./samples/vision/yolo11) | 姿态估计 | 640×640 | 118.37 | 13.73 | 8.49 |
| yolo26n-pose | [yolo26](./samples/vision/yolo26) | 姿态估计 | 640×640 | 596.56 | 65.45 | 31.57 |
| yolo26s-pose | [yolo26](./samples/vision/yolo26) | 姿态估计 | 640×640 | 432.08 | 44.70 | 25.31 |
| yolo26m-pose | [yolo26](./samples/vision/yolo26) | 姿态估计 | 640×640 | 275.55 | 29.18 | 16.80 |
| yolo26l-pose | [yolo26](./samples/vision/yolo26) | 姿态估计 | 640×640 | 229.50 | 21.36 | 12.00 |
| yolo26x-pose | [yolo26](./samples/vision/yolo26) | 姿态估计 | 640×640 | 118.03 | 13.97 | 8.58 |
| MobileNet-GDConv-56 | [landmark](./samples/vision/landmark) | 人脸关键点 | 56×56 | — | 2811.52 | 1946.13 |
| MobileNet-GDConv-224 | [landmark](./samples/vision/landmark) | 人脸关键点 | 224×224 | — | 1779.93 | 1191.10 |
| depth-anything-v2-vits | [depth_anything_v2](./samples/vision/depth_anything_v2) | 深度估计 | 518×518 | — | 1.85 | 1.00 |
| yolo26n-depth | [yolo26](./samples/vision/yolo26) | 深度估计 | 640×640 | — | 35.68 | 20.22 |
| yolo26s-depth | [yolo26](./samples/vision/yolo26) | 深度估计 | 640×640 | — | 29.31 | 17.87 |
| yolo26m-depth | [yolo26](./samples/vision/yolo26) | 深度估计 | 640×640 | — | 22.38 | 13.51 |
| yolo26l-depth | [yolo26](./samples/vision/yolo26) | 深度估计 | 640×640 | — | 17.32 | 10.20 |
| yolo26x-depth | [yolo26](./samples/vision/yolo26) | 深度估计 | 640×640 | — | 12.33 | 7.70 |
| IGEV-Stereo | [igev](./samples/vision/igev) | 立体匹配 | 320×736 | — | 29.36 | 17.92 |
| LightStereo (OpenStereo-2) | [openstereo2](./samples/vision/openstereo2) | 立体匹配 | 544×960 | — | 13.77 | 5.35 |
| dinov2_vits14_518 | [dinov2](./samples/vision/dinov2) | 视觉特征提取 | 518×518 | 205.36 | — | — |
| dinov3-convnext-tiny | [dinov3](./samples/vision/dinov3) | 视觉特征提取 | 224×224 | — | 29.32 | 20.16 |
| dinov3-vits16 | [dinov3](./samples/vision/dinov3) | 视觉特征提取 | 224×224 | — | 15.96 | 12.15 |
| dinov3-vits16 | [dinov3](./samples/vision/dinov3) | 视觉特征提取 | 256×256 | 48.11 | — | — |
| dinov3-vits16-tokens | [dinov3](./samples/vision/dinov3) | 视觉特征提取 | 224×224 | — | 15.97 | 12.16 |
| vit_large_patch32_224 | [vit](./samples/vision/vit) | 视觉特征提取 | 224×224 | 288.32 | — | — |
| superpoint | [superpoint](./samples/vision/superpoint) | 局部特征提取 | 480×640 | — | 299.60 | 230.99 |
| lightglue | [lightglue](./samples/vision/lightglue) | 特征匹配 | 2 × 512 点 | — | 10.17 | 6.02 |
| superglue_indoor | [superglue](./samples/vision/superglue) | 特征匹配 | 2 × 512 点 | — | 7.42 | 5.75 |
| superglue_outdoor | [superglue](./samples/vision/superglue) | 特征匹配 | 2 × 512 点 | — | 7.43 | 5.76 |
| reid-mobilenetv2 | [reid](./samples/vision/reid) | 行人重识别 | 256×128 | — | 2169.86 | 1474.80 |
| reid-osnet | [reid](./samples/vision/reid) | 行人重识别 | 256×128 | — | 376.53 | 250.17 |
| reid-resnet50 | [reid](./samples/vision/reid) | 行人重识别 | 256×128 | — | 514.28 | 300.78 |
| resnet50-bot-reid | [reid](./samples/vision/reid) | 行人重识别 | 256×128 | — | 208.59 | 143.48 |
| condlanenet-resnet18-lane | [condlanenet](./samples/vision/condlanenet) | 车道线检测 | 320×800 | — | 255.42 | 132.45 |
| condlanenet-resnet34-lane | [condlanenet](./samples/vision/condlanenet) | 车道线检测 | 320×800 | — | 157.29 | 82.14 |
| condlanenet-resnet101-lane | [condlanenet](./samples/vision/condlanenet) | 车道线检测 | 320×800 | — | 43.58 | 28.17 |
| ppocrv6_small_det | [ppocrv6_small](./samples/vision/ppocrv6_small) | 文本检测 | 640×640 | — | 72.62 | 30.62 |
| ppocrv6_small_rec | [ppocrv6_small](./samples/vision/ppocrv6_small) | 文本识别 | 48×320 | — | 195.14 | 135.56 |
| bevdet_r50 | [bevdet](./samples/vision/bevdet) | 多相机 3D 检测 | 256×704 | — | 42.12 | 22.87 |
| bevformer_tiny | [bevformer](./samples/vision/bevformer) | 多相机 3D 检测 | 480×800 | — | 6.87 | 5.39 |
| fastbev_m0 | [fastbev](./samples/vision/fastbev) | 多相机 3D 检测 | 256×704 | — | 74.14 | 34.49 |
| fastbev_m1 | [fastbev](./samples/vision/fastbev) | 多相机 3D 检测 | 320×880 | — | 61.93 | 28.43 |
| fastbev_m2 | [fastbev](./samples/vision/fastbev) | 多相机 3D 检测 | 256×704 | — | 50.96 | 24.38 |
| fastbev_m4 | [fastbev](./samples/vision/fastbev) | 多相机 3D 检测 | 320×880 | — | 19.53 | 9.77 |
| fastbev_m5 | [fastbev](./samples/vision/fastbev) | 多相机 3D 检测 | 512×1408 | — | 14.25 | 7.35 |
| pointpillars | [pointpillars](./samples/vision/pointpillars) | 激光点云 3D 检测 | 1×6×400×352 | — | 211.62 | 144.65 |
| pointpillars_mmdet3d_3class | [pointpillars](./samples/vision/pointpillars) | 激光点云 3D 检测 | 1×64×496×432 | — | 134.04 | 89.35 |
| pointpillars_mmdet3d_car | [pointpillars](./samples/vision/pointpillars) | 激光点云 3D 检测 | 1×64×496×432 | — | 134.06 | 91.21 |
| flashocc_m0 | [flashocc](./samples/vision/flashocc) | 3D 占用预测 | 256×704 | — | 32.72 | 19.27 |
| flashocc_r50 | [flashocc](./samples/vision/flashocc) | 3D 占用预测 | 256×704 | — | 22.14 | 11.26 |
| maptrv2 | [maptrv2](./samples/vision/maptrv2) | 矢量化高精地图构建 | 480×800 | — | 8.71 | 5.03 |

### 机器人控制

| 模型 | Sample | 任务 | 输入 (H×W) | NX-5000-D016-M | NX-3000-D008-M |
|---|---|---|---|---:|---:|
| act-aloha-sim-transfer-cube-policy | [act](./samples/robotics/act) | 具身/运控策略 | 480×640 + 14D | 21.62 次/秒 | 24.84 次/秒 |
| np3o-go2-policy | [locomotion-np3o](./samples/robotics/locomotion-np3o) | 具身/运控策略 | 1×225×1×1 | 2425.65 次/秒 | 2055.67 次/秒 |

### 语音与多模态

| 模型 | Sample | 任务 | 输入 (H×W) | NX-5000-D016-M | NX-3000-D008-M |
|---|---|---|---|---:|---:|
| sensevoice-small | [sensevoice](./samples/embodied/sensevoice) | 语音识别（编码器） | 1×560×1×100 | 11.77 次/秒 | 7.85 次/秒 |
| en_US-lessac-medium | [pipertts](./samples/embodied/pipertts) | 语音合成（声码器） | 1×192×1×4 | 220.60 次/秒 | 183.13 次/秒 |
| zh_CN-chaowen-medium | [pipertts](./samples/embodied/pipertts) | 语音合成（声码器） | 1×192×1×4 | 220.41 次/秒 | 183.04 次/秒 |
| zh_CN-huayan-medium | [pipertts](./samples/embodied/pipertts) | 语音合成（声码器） | 1×192×1×4 | 220.47 次/秒 | 183.09 次/秒 |
| zh_CN-huayan-x_low | [pipertts](./samples/embodied/pipertts) | 语音合成（声码器） | 1×96×1×4 | 246.07 次/秒 | 208.18 次/秒 |
| zh_CN-xiao_ya-medium | [pipertts](./samples/embodied/pipertts) | 语音合成（声码器） | 1×192×1×4 | 220.40 次/秒 | 183.00 次/秒 |
| smolvla-base | [smolvla](./samples/embodied/smolvla) | 具身/运控策略 | 1×768×32×32 | 0.87 组/秒 | 0.58 组/秒 |

<!-- index:end -->

上表中 SenseVoice-Small 按 100 帧特征块计次，Piper TTS 按四帧声码器调用计次。SmolVLA 每组包含 10 个模型包各一次调用。双相机输入、10 步去噪时，每个动作块调用 NPU 39 次。稳态端到端耗时为 NX-5000-D016-M 每块 2.527 秒，NX-3000-D008-M 每块 4.603 秒。

### 语音模型端到端性能

模型常驻，预热一次后取三次测量的中位数。SenseVoice-Small 从读取 `zh.wav` 到输出转写文本，Piper TTS 从输入默认短句到生成音频波形。实时率（RTF）为处理耗时除以音频时长，越低越快。

<!-- speech:start -->

| 模型 / 音色 | NX-5000-D016-M | RTF | NX-3000-D008-M | RTF |
|---|---:|---:|---:|---:|
| `sensevoice-small` | 1.210 s | 0.215 | 3.298 s | 0.587 |
| `en_US-lessac-medium` | 0.311 s | 0.135 | 1.077 s | 0.465 |
| `zh_CN-chaowen-medium` | 0.358 s | 0.121 | 1.245 s | 0.422 |
| `zh_CN-huayan-medium` | 0.367 s | 0.141 | 1.252 s | 0.475 |
| `zh_CN-huayan-x_low` | 0.214 s | 0.086 | 0.703 s | 0.281 |
| `zh_CN-xiao_ya-medium` | 0.389 s | 0.124 | 1.356 s | 0.430 |

<!-- speech:end -->

## 快速开始

以 [YOLOv8](./samples/vision/yolov8) 为例，在已安装 Git LFS 的开发机上获取独立模型仓库。运行 Python 示例只需这个仓库。

```bash
git lfs install
git clone --branch bstnnx-8.3.1 https://github.com/bst-sesamex/sesamex-nx3-nx5-yolov8.git
cd sesamex-nx3-nx5-yolov8
git lfs pull
```

将完整的模型仓库复制到目标板，保留文件执行权限。板端需安装 libbsnnrt 0.13.0、匹配的 PyBSNN、NumPy 和 OpenCV。在模型仓库根目录执行以下命令。Python 示例自动识别板型。C++ 示例在 NX-5000-D016-M 上使用 `c1200`，在 NX-3000-D008-M 上使用 `a1000`。

```bash
(cd runtime/python && python3 pybsnn_demo.py)

CHIP=c1200
(cd runtime/cpp && bash run_demo.sh "$CHIP")
```

## Sample 结构

```text
samples/vision/yolov8/
└── README.md              # 模型简介及 GitHub 仓库链接
```

进入对应模型仓库后，在 `conversion/` 查看转换配置，在 `runtime/` 查看推理代码，在 `evaluator/` 和 `benchmarks/` 查看精度与性能报告。

## 依赖

- **BSNN runtime** 随板端系统镜像提供，示例使用 `libbsnnrt 0.13.0`。
- **PyBSNN** 安装包适用于 aarch64 平台的 CPython 3.10。请先安装 NumPy、OpenCV 和 pybind11。两个平台的安装包文件名相同，请按板型选择。
- **模型文件** 由各模型仓库提供。部分大文件需要 Git LFS。具体依赖以相应仓库的说明为准。

## 参与贡献

新增 Sample 和更新模型索引请参阅 [CONTRIBUTING.md](./CONTRIBUTING.md)。

## 许可

本项目沿用 [Apache License 2.0](./LICENSE)。各模型仓库、第三方软件及数据集遵循各自的许可条款。
