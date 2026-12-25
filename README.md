English | [简体中文](./README_cn.md)

# SesameX Model Zoo

Supported platforms: **NX-3000-D008-M**, **NX-5000-D016-M**, and **NX-7100-D032-L**.

**Version** [VERSION](./VERSION) · **Changelog** [CHANGELOG.md](./CHANGELOG.md)

SesameX Model Zoo provides deployment examples for vision, robotics, speech and multimodal models.
Each model family has a dedicated GitHub repository
with conversion instructions, compiled models, inference examples and evaluation reports.

```text
Select a model → Open its Sample → Clone the model repository → Run inference → Check performance and accuracy
```

## Supported platforms

| Platform | Notes |
|---|---|
| NX-5000-D016-M | Find compiled packages under `model/c1200/` in the model repository. |
| NX-3000-D008-M | Find compiled packages under `model/a1000/` in the model repository. |
| NX-7100-D032-L | Model packages are under `model/a2000l/` in each model repository. |

## Repository layout

```text
sesamex-model-zoo/
├── samples/vision/        # Vision samples, one directory per family
├── samples/robotics/      # Robot control policies
├── samples/embodied/      # Speech and multimodal models
├── utils/py_utils/        # Model and test data paths for Python demos
├── utils/tools/           # Environment setup and model indexing
├── datasets/              # Dataset instructions and preparation scripts
├── docs/                  # Release guide, model catalog and benchmark data
├── pybsnn/                # Separate NX-3000-D008-M and NX-5000-D016-M Python wheels
└── init_env.sh            # On-board PyBSNN installer
```

## Model index

The benchmarks use BSTNNX 8.3.1, libbsnnrt 0.13.0 and batch size 1. Image dimensions use height × width.
Equivalent FPS uses synchronous C++ `bsnn_run` and `bsnn_wait` timings. Split models count each package once,
excluding repeated calls, work between stages and CPU preprocessing and postprocessing.

NX-7100-D032-L uses bst_ai_tools 2.2.0 (FP16) and libbsnnrt v1.5.7. Its FPS is pure inference throughput from `bsnn-sampbench` (hardware pipeline depth 4; 1 for `yolov13`). Precision and method differ (NX-7100-D032-L is FP16, the others mostly INT8), so do not compare the NX-7100-D032-L column directly with the other two. Models that share a name but differ in input size or weights have separate rows, with the variant in parentheses; “—” means the platform has no such variant. The NX-7100-D032-L figures for `hgnetv2` come from board runs of the Paddle diagnostic build.

<!-- index:start -->

Browse 267 variants across 51 model families. Select a Sample for an introduction and a link to its GitHub repository.

### Vision

| Model | Sample | Task | Input (H×W) | NX-7100-D032-L (FPS) | NX-5000-D016-M (FPS) | NX-3000-D008-M (FPS) |
|---|---|---|---|---:|---:|---:|
| faster_rcnn_R_50_C4_1x | [faster_rcnn](./samples/vision/faster_rcnn) | Object detection | 640×640 | — | 63.60 | 39.57 |
| faster_rcnn_R_50_C4_3x | [faster_rcnn](./samples/vision/faster_rcnn) | Object detection | 640×640 | — | 63.83 | 39.87 |
| faster_rcnn_R_50_DC5_1x | [faster_rcnn](./samples/vision/faster_rcnn) | Object detection | 640×640 | — | 24.48 | 15.81 |
| faster_rcnn_R_50_DC5_3x | [faster_rcnn](./samples/vision/faster_rcnn) | Object detection | 640×640 | — | 24.49 | 15.81 |
| faster_rcnn_R_50_FPN_1x | [faster_rcnn](./samples/vision/faster_rcnn) | Object detection | 640×640 | — | 44.77 | 27.01 |
| faster_rcnn_R_50_FPN_3x | [faster_rcnn](./samples/vision/faster_rcnn) | Object detection | 640×640 | — | 44.75 | 26.94 |
| faster_rcnn_R_101_C4_3x | [faster_rcnn](./samples/vision/faster_rcnn) | Object detection | 640×640 | — | 38.40 | 23.86 |
| faster_rcnn_R_101_DC5_3x | [faster_rcnn](./samples/vision/faster_rcnn) | Object detection | 640×640 | — | 19.52 | 12.48 |
| faster_rcnn_R_101_FPN_3x | [faster_rcnn](./samples/vision/faster_rcnn) | Object detection | 640×640 | — | 30.47 | 18.48 |
| faster_rcnn_X_101_32x8d_FPN_3x | [faster_rcnn](./samples/vision/faster_rcnn) | Object detection | 640×640 | — | 21.72 | 13.29 |
| fcos-resnet50-det | [fcos](./samples/vision/fcos) | Object detection | 640×640 | — | 19.82 | 13.01 |
| rtdetr_r18vd | [rtdetr](./samples/vision/rtdetr) | Object detection | 640×640 | — | 83.97 | 54.17 |
| yolov5n-det | [yolov5](./samples/vision/yolov5) | Object detection | 640×640 | — | 101.58 | 45.10 |
| yolov5s-det | [yolov5](./samples/vision/yolov5) | Object detection | 640×640 | 1054.95 | 72.25 | 36.84 |
| yolov5m-det (BST ReLU) | [yolov5](./samples/vision/yolov5) | Object detection | 640×640 | — | 145.54 | 87.35 |
| yolov5m-det | [yolov5](./samples/vision/yolov5) | Object detection | 640×640 | 518.60 | — | — |
| yolov5l-det | [yolov5](./samples/vision/yolov5) | Object detection | 640×640 | 272.97 | 27.18 | 16.06 |
| yolov5x-det | [yolov5](./samples/vision/yolov5) | Object detection | 640×640 | 143.23 | — | — |
| yolov8n-det (SiLU) | [yolov8](./samples/vision/yolov8) | Object detection | 640×640 | 1084.60 | 120.19 | 51.65 |
| yolov8s-det (SiLU) | [yolov8](./samples/vision/yolov8) | Object detection | 640×640 | 683.53 | 85.84 | 42.80 |
| yolov8m-det (SiLU) | [yolov8](./samples/vision/yolov8) | Object detection | 640×640 | 343.29 | 50.58 | 26.49 |
| yolov8l-det (SiLU) | [yolov8](./samples/vision/yolov8) | Object detection | 640×640 | 193.57 | 34.92 | 18.83 |
| yolov8x-det (SiLU) | [yolov8](./samples/vision/yolov8) | Object detection | 640×640 | 127.76 | 25.28 | 14.09 |
| yolov8n-det (BST ReLU) | [yolov8_bst_modified](./samples/vision/yolov8_bst_modified) | Object detection | 640×640 | — | 428.25 | 227.53 |
| yolov9t-det | [yolov9](./samples/vision/yolov9) | Object detection | 640×640 | 773.40 | 65.18 | 28.24 |
| yolov9s-det | [yolov9](./samples/vision/yolov9) | Object detection | 640×640 | 589.62 | 54.12 | 25.60 |
| yolov9m-det | [yolov9](./samples/vision/yolov9) | Object detection | 640×640 | 326.80 | 36.72 | 19.50 |
| yolov9c-det | [yolov9](./samples/vision/yolov9) | Object detection | 640×640 | 271.30 | 35.10 | 18.71 |
| yolov9e-det | [yolov9](./samples/vision/yolov9) | Object detection | 640×640 | 90.43 | 15.55 | 7.74 |
| yolov10n-det (BST ReLU6) | [yolov10](./samples/vision/yolov10) | Object detection | 640×640 | — | 296.24 | 169.08 |
| yolov10n-det | [yolov10](./samples/vision/yolov10) | Object detection | 640×640 | 823.72 | — | — |
| yolov10s-det | [yolov10](./samples/vision/yolov10) | Object detection | 640×640 | 576.37 | 66.56 | 37.27 |
| yolov10m-det | [yolov10](./samples/vision/yolov10) | Object detection | 640×640 | 345.78 | 30.20 | 18.80 |
| yolov10b-det | [yolov10](./samples/vision/yolov10) | Object detection | 640×640 | 267.95 | 28.63 | 17.27 |
| yolov10l-det | [yolov10](./samples/vision/yolov10) | Object detection | 640×640 | 217.25 | 22.69 | 13.62 |
| yolov10x-det | [yolov10](./samples/vision/yolov10) | Object detection | 640×640 | 162.63 | 16.23 | 10.45 |
| yolov11n-det (BST ReLU6) | [yolo11](./samples/vision/yolo11) | Object detection | 640×640 | — | 308.20 | 169.26 |
| yolov11n-det | [yolo11](./samples/vision/yolo11) | Object detection | 640×640 | 1051.52 | — | — |
| yolov11s-det | [yolo11](./samples/vision/yolo11) | Object detection | 640×640 | 678.89 | 67.04 | 37.38 |
| yolov11m-det | [yolo11](./samples/vision/yolo11) | Object detection | 640×640 | 358.17 | 40.71 | 23.03 |
| yolov11l-det | [yolo11](./samples/vision/yolo11) | Object detection | 640×640 | 280.35 | 21.84 | 12.09 |
| yolov11x-det | [yolo11](./samples/vision/yolo11) | Object detection | 640×640 | 133.78 | 13.91 | 8.61 |
| yolov12n-det (BST ReLU6) | [yolov12](./samples/vision/yolov12) | Object detection | 640×640 | — | 42.72 | 34.39 |
| yolov12n-det | [yolov12](./samples/vision/yolov12) | Object detection | 640×640 | 606.06 | — | — |
| yolov12s-det | [yolov12](./samples/vision/yolov12) | Object detection | 640×640 | 422.12 | 20.03 | 13.07 |
| yolov12m-det | [yolov12](./samples/vision/yolov12) | Object detection | 640×640 | 249.56 | 10.77 | 7.13 |
| yolov12l-det | [yolov12](./samples/vision/yolov12) | Object detection | 640×640 | 157.83 | 6.05 | 4.04 |
| yolov12x-det | [yolov12](./samples/vision/yolov12) | Object detection | 640×640 | 84.50 | 4.10 | 2.45 |
| yolov13n-det | [yolov13](./samples/vision/yolov13) | Object detection | 640×640 | 201.23 | 27.08 | 14.82 |
| yolov13s-det | [yolov13](./samples/vision/yolov13) | Object detection | 640×640 | 164.19 | 15.87 | 8.37 |
| yolov13l-det | [yolov13](./samples/vision/yolov13) | Object detection | 640×640 | 35.90 | 5.36 | 3.11 |
| yolov13x-det | [yolov13](./samples/vision/yolov13) | Object detection | 640×640 | 24.21 | 3.79 | 2.06 |
| yolo26n-det (one2one) | [yolo26](./samples/vision/yolo26) | Object detection | 640×640 | — | 65.68 | 31.86 |
| yolo26n-det (one2many) | [yolo26](./samples/vision/yolo26) | Object detection | 640×640 | 1089.69 | — | — |
| yolo26s-det (one2one) | [yolo26](./samples/vision/yolo26) | Object detection | 640×640 | — | 47.76 | 26.66 |
| yolo26s-det (one2many) | [yolo26](./samples/vision/yolo26) | Object detection | 640×640 | 655.11 | — | — |
| yolo26m-det (one2one) | [yolo26](./samples/vision/yolo26) | Object detection | 640×640 | — | 29.34 | 16.87 |
| yolo26m-det (one2many) | [yolo26](./samples/vision/yolo26) | Object detection | 640×640 | 356.97 | — | — |
| yolo26l-det (one2one) | [yolo26](./samples/vision/yolo26) | Object detection | 640×640 | — | 21.73 | 11.42 |
| yolo26l-det (one2many) | [yolo26](./samples/vision/yolo26) | Object detection | 640×640 | 281.31 | — | — |
| yolo26x-det (one2one) | [yolo26](./samples/vision/yolo26) | Object detection | 640×640 | — | 14.17 | 8.06 |
| yolo26x-det (one2many) | [yolo26](./samples/vision/yolo26) | Object detection | 640×640 | 132.26 | — | — |
| yolo26n-obb | [yolo26](./samples/vision/yolo26) | Oriented object detection | 1024×1024 | — | 27.54 | 12.82 |
| yolo26n-obb | [yolo26](./samples/vision/yolo26) | Oriented object detection | 640×640 | 746.66 | — | — |
| yolo26s-obb | [yolo26](./samples/vision/yolo26) | Oriented object detection | 1024×1024 | — | 18.23 | 9.93 |
| yolo26s-obb | [yolo26](./samples/vision/yolo26) | Oriented object detection | 640×640 | 517.86 | — | — |
| yolo26m-obb | [yolo26](./samples/vision/yolo26) | Oriented object detection | 1024×1024 | — | 12.16 | 6.56 |
| yolo26m-obb | [yolo26](./samples/vision/yolo26) | Oriented object detection | 640×640 | 305.30 | — | — |
| yolo26l-obb | [yolo26](./samples/vision/yolo26) | Oriented object detection | 1024×1024 | — | 8.79 | 4.54 |
| yolo26l-obb | [yolo26](./samples/vision/yolo26) | Oriented object detection | 640×640 | 248.40 | — | — |
| yolo26x-obb | [yolo26](./samples/vision/yolo26) | Oriented object detection | 1024×1024 | — | 5.45 | 3.34 |
| yolo26x-obb | [yolo26](./samples/vision/yolo26) | Oriented object detection | 640×640 | 122.40 | — | — |
| edgenext_base | [edgenext](./samples/vision/edgenext) | Image classification | 256×256 | — | 19.54 | 13.48 |
| edgenext_small | [edgenext](./samples/vision/edgenext) | Image classification | 256×256 | 903.83 | 30.17 | 20.98 |
| edgenext_x_small | [edgenext](./samples/vision/edgenext) | Image classification | 256×256 | 992.53 | 35.04 | 23.76 |
| edgenext_xx_small | [edgenext](./samples/vision/edgenext) | Image classification | 256×256 | 1138.56 | 44.55 | 29.42 |
| fastvit_ma36 | [fastvit](./samples/vision/fastvit) | Image classification (accuracy pending optimization) | 256×256 | 685.60 | 52.95 | 33.27 |
| fastvit_s12 | [fastvit](./samples/vision/fastvit) | Image classification (accuracy pending optimization) | 256×256 | 2375.73 | 183.95 | 96.35 |
| fastvit_sa12 | [fastvit](./samples/vision/fastvit) | Image classification (accuracy pending optimization) | 256×256 | 2041.97 | 145.14 | 82.25 |
| fastvit_sa24 | [fastvit](./samples/vision/fastvit) | Image classification (accuracy pending optimization) | 256×256 | — | 89.48 | 55.16 |
| fastvit_sa36 | [fastvit](./samples/vision/fastvit) | Image classification (accuracy pending optimization) | 256×256 | — | 64.70 | 41.51 |
| fastvit_t8 | [fastvit](./samples/vision/fastvit) | Image classification (accuracy pending optimization) | 256×256 | 3178.05 | 252.62 | 120.90 |
| fastvit_t12 | [fastvit](./samples/vision/fastvit) | Image classification (accuracy pending optimization) | 256×256 | — | 204.80 | 103.34 |
| googlenet | [googlenet](./samples/vision/googlenet) | Image classification | 224×224 | 2640.05 | 777.86 | 651.53 |
| hgnetv2-b0-cls | [hgnetv2](./samples/vision/hgnetv2) | Image classification | 224×224 | 3057.08 | 627.68 | 318.43 |
| hgnetv2-b1-cls | [hgnetv2](./samples/vision/hgnetv2) | Image classification | 224×224 | 2992.29 | 577.15 | 314.02 |
| hgnetv2-b2-cls | [hgnetv2](./samples/vision/hgnetv2) | Image classification | 224×224 | 2159.61 | 409.86 | 231.96 |
| hgnetv2-b3-cls | [hgnetv2](./samples/vision/hgnetv2) | Image classification | 224×224 | 1765.81 | 330.68 | 188.23 |
| hgnetv2-b4-cls | [hgnetv2](./samples/vision/hgnetv2) | Image classification | 224×224 | 1680.10 | 261.08 | 158.99 |
| hgnetv2-b5-cls | [hgnetv2](./samples/vision/hgnetv2) | Image classification | 224×224 | 816.83 | 149.04 | 91.19 |
| hgnetv2-b6-cls | [hgnetv2](./samples/vision/hgnetv2) | Image classification | 224×224 | 495.71 | 75.46 | 49.50 |
| mobilenetv1-cls | [mobilenetv1](./samples/vision/mobilenetv1) | Image classification | 224×224 | 4922.96 | 357.86 | 220.50 |
| mobilenetv1_100h.ra4_e3600_r224_in1k | [mobilenetv1](./samples/vision/mobilenetv1) | Image classification | 224×224 | 4651.16 | — | — |
| mobilenetv2-cls | [mobilenetv2](./samples/vision/mobilenetv2) | Image classification | 224×224 | — | 271.46 | 172.39 |
| mobilenetv2_100.ra_in1k | [mobilenetv2](./samples/vision/mobilenetv2) | Image classification | 224×224 | 4225.65 | — | — |
| mobilenetv2_110d.ra_in1k | [mobilenetv2](./samples/vision/mobilenetv2) | Image classification | 224×224 | 3575.90 | — | — |
| mobilenetv2_120d.ra_in1k | [mobilenetv2](./samples/vision/mobilenetv2) | Image classification | 224×224 | 2978.32 | — | — |
| mobilenetv2_140.ra_in1k | [mobilenetv2](./samples/vision/mobilenetv2) | Image classification | 224×224 | 3523.11 | — | — |
| mobilenetv3-large-cls | [mobilenetv3](./samples/vision/mobilenetv3) | Image classification | 224×224 | — | 298.87 | 191.64 |
| tf_mobilenetv3_large_075.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | Image classification | 224×224 | 2601.25 | — | — |
| tf_mobilenetv3_large_100.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | Image classification | 224×224 | 2485.03 | — | — |
| tf_mobilenetv3_large_minimal_100.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | Image classification | 224×224 | 4200.80 | — | — |
| tf_mobilenetv3_small_075.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | Image classification | 224×224 | 3166.96 | — | — |
| tf_mobilenetv3_small_100.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | Image classification | 224×224 | 3124.41 | — | — |
| tf_mobilenetv3_small_minimal_100.in1k | [mobilenetv3](./samples/vision/mobilenetv3) | Image classification | 224×224 | 6177.42 | — | — |
| mobilenetv4-large-cls | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 384×384 | — | 175.47 | 113.18 |
| mobilenetv4-medium-cls | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 224×224 | — | 500.99 | 360.05 |
| mobilenetv4-small-cls | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 224×224 | — | 1129.51 | 819.66 |
| mobilenetv4_conv_large.e500_r256_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 256×256 | 1557.12 | — | — |
| mobilenetv4_conv_large.e600_r384_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 384×384 | 1094.91 | — | — |
| mobilenetv4_conv_medium.e500_r224_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 224×224 | 2661.56 | — | — |
| mobilenetv4_conv_medium.e500_r256_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 256×256 | 2598.82 | — | — |
| mobilenetv4_conv_small.e1200_r224_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 224×224 | 4690.21 | — | — |
| mobilenetv4_conv_small.e2400_r224_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 224×224 | 4918.60 | — | — |
| mobilenetv4_conv_small.e3600_r256_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 256×256 | 4636.28 | — | — |
| mobilenetv4_conv_small_050.e3000_r224_in1k | [mobilenetv4](./samples/vision/mobilenetv4) | Image classification | 224×224 | 5337.03 | — | — |
| repghost_0_5x | [repghost](./samples/vision/repghost) | Image classification | 224×224 | — | 829.23 | 515.30 |
| repghost_0_8x | [repghost](./samples/vision/repghost) | Image classification | 224×224 | — | 732.60 | 469.19 |
| repghost_0_58x | [repghost](./samples/vision/repghost) | Image classification | 224×224 | — | 787.98 | 492.44 |
| repghost_1_0x | [repghost](./samples/vision/repghost) | Image classification | 224×224 | — | 677.91 | 436.12 |
| repghost_1_3x | [repghost](./samples/vision/repghost) | Image classification | 224×224 | — | 586.63 | 386.93 |
| repghost_1_5x | [repghost](./samples/vision/repghost) | Image classification | 224×224 | — | 527.54 | 349.09 |
| repghost_1_11x | [repghost](./samples/vision/repghost) | Image classification | 224×224 | — | 630.10 | 402.76 |
| repghost_2_0x | [repghost](./samples/vision/repghost) | Image classification | 224×224 | — | 451.27 | 308.08 |
| repvit_m0_9 | [repvit](./samples/vision/repvit) | Image classification | 224×224 | — | 292.39 | 194.25 |
| repvit_m1_0 | [repvit](./samples/vision/repvit) | Image classification | 224×224 | — | 249.26 | 174.47 |
| repvit_m1_1 | [repvit](./samples/vision/repvit) | Image classification | 224×224 | — | 253.41 | 173.63 |
| repvit_m1_5 | [repvit](./samples/vision/repvit) | Image classification | 224×224 | — | 150.48 | 105.56 |
| repvit_m2_3 | [repvit](./samples/vision/repvit) | Image classification | 224×224 | — | 100.48 | 69.58 |
| resnet18 | [resnet](./samples/vision/resnet) | Image classification | 224×224 | — | 817.96 | 510.21 |
| resnet18-cifar10 | [resnet](./samples/vision/resnet) | Image classification | 224×224 | — | 856.55 | 526.83 |
| resnet34 | [resnet](./samples/vision/resnet) | Image classification | 224×224 | — | 520.59 | 311.15 |
| resnet34-cifar10 | [resnet](./samples/vision/resnet) | Image classification | 224×224 | — | 534.13 | 317.98 |
| resnext50_32x4d_v1 | [resnext](./samples/vision/resnext) | Image classification | 224×224 | — | 396.06 | 253.21 |
| resnext50_32x4d_v2 | [resnext](./samples/vision/resnext) | Image classification | 224×224 | — | 396.57 | 253.04 |
| resnext101_32x8d | [resnext](./samples/vision/resnext) | Image classification | 224×224 | — | 142.26 | 80.15 |
| resnext101_64x4d | [resnext](./samples/vision/resnext) | Image classification | 224×224 | — | 147.16 | 82.70 |
| vit_base_patch16_224 (augreg2) | [vit](./samples/vision/vit) | Image classification | 224×224 | — | 14.50 | 9.87 |
| vit_base_patch16_224 | [vit](./samples/vision/vit) | Image classification | 224×224 | 586.51 | — | — |
| vit_large_patch16_224 | [vit](./samples/vision/vit) | Image classification | 224×224 | 197.33 | — | — |
| vit_small_patch16_224 | [vit](./samples/vision/vit) | Image classification | 224×224 | 1190.00 | — | — |
| vit_tiny_patch16_224 | [vit](./samples/vision/vit) | Image classification | 224×224 | 1679.73 | — | — |
| yolov8n-cls (SiLU) | [yolov8](./samples/vision/yolov8) | Image classification | 224×224 | — | 613.06 | 327.00 |
| yolov8n-cls (SiLU) | [yolov8](./samples/vision/yolov8) | Image classification | 640×640 | 2325.58 | — | — |
| yolov8s-cls (SiLU) | [yolov8](./samples/vision/yolov8) | Image classification | 224×224 | — | 482.47 | 277.73 |
| yolov8s-cls (SiLU) | [yolov8](./samples/vision/yolov8) | Image classification | 640×640 | 1464.13 | — | — |
| yolov8m-cls (SiLU) | [yolov8](./samples/vision/yolov8) | Image classification | 224×224 | — | 263.03 | 158.56 |
| yolov8m-cls (SiLU) | [yolov8](./samples/vision/yolov8) | Image classification | 640×640 | 636.13 | — | — |
| yolov8l-cls (SiLU) | [yolov8](./samples/vision/yolov8) | Image classification | 224×224 | — | 160.37 | 98.17 |
| yolov8l-cls (SiLU) | [yolov8](./samples/vision/yolov8) | Image classification | 640×640 | 314.76 | — | — |
| yolov8x-cls (SiLU) | [yolov8](./samples/vision/yolov8) | Image classification | 224×224 | — | 118.59 | 75.56 |
| yolov8x-cls (SiLU) | [yolov8](./samples/vision/yolov8) | Image classification | 640×640 | 203.54 | — | — |
| yolov11n-cls | [yolo11](./samples/vision/yolo11) | Image classification | 224×224 | — | 500.93 | 289.23 |
| yolov11n-cls | [yolo11](./samples/vision/yolo11) | Image classification | 640×640 | 1915.71 | — | — |
| yolov11s-cls | [yolo11](./samples/vision/yolo11) | Image classification | 224×224 | — | 395.99 | 242.13 |
| yolov11s-cls | [yolo11](./samples/vision/yolo11) | Image classification | 640×640 | 1209.19 | — | — |
| yolov11m-cls | [yolo11](./samples/vision/yolo11) | Image classification | 224×224 | — | 257.75 | 156.37 |
| yolov11m-cls | [yolo11](./samples/vision/yolo11) | Image classification | 640×640 | 644.33 | — | — |
| yolov11l-cls | [yolo11](./samples/vision/yolo11) | Image classification | 224×224 | — | 180.27 | 106.94 |
| yolov11l-cls | [yolo11](./samples/vision/yolo11) | Image classification | 640×640 | 493.83 | — | — |
| yolov11x-cls | [yolo11](./samples/vision/yolo11) | Image classification | 224×224 | — | 116.29 | 74.42 |
| yolov11x-cls | [yolo11](./samples/vision/yolo11) | Image classification | 640×640 | 217.63 | — | — |
| yolo26n-cls | [yolo26](./samples/vision/yolo26) | Image classification | 224×224 | — | 442.39 | 247.27 |
| yolo26n-cls | [yolo26](./samples/vision/yolo26) | Image classification | 640×640 | 2117.30 | — | — |
| yolo26s-cls | [yolo26](./samples/vision/yolo26) | Image classification | 224×224 | — | 349.45 | 211.39 |
| yolo26s-cls | [yolo26](./samples/vision/yolo26) | Image classification | 640×640 | 1251.85 | — | — |
| yolo26m-cls | [yolo26](./samples/vision/yolo26) | Image classification | 224×224 | — | 225.35 | 134.24 |
| yolo26m-cls | [yolo26](./samples/vision/yolo26) | Image classification | 640×640 | 654.87 | — | — |
| yolo26l-cls | [yolo26](./samples/vision/yolo26) | Image classification | 224×224 | — | 156.34 | 91.35 |
| yolo26l-cls | [yolo26](./samples/vision/yolo26) | Image classification | 640×640 | 499.13 | — | — |
| yolo26x-cls | [yolo26](./samples/vision/yolo26) | Image classification | 224×224 | — | 102.68 | 65.28 |
| yolo26x-cls | [yolo26](./samples/vision/yolo26) | Image classification | 640×640 | 217.93 | — | — |
| yolov8n-seg (SiLU) | [yolov8](./samples/vision/yolov8) | Instance segmentation | 640×640 | 908.27 | 105.58 | 45.27 |
| yolov8s-seg (SiLU) | [yolov8](./samples/vision/yolov8) | Instance segmentation | 640×640 | 539.67 | 74.83 | 36.87 |
| yolov8m-seg (SiLU) | [yolov8](./samples/vision/yolov8) | Instance segmentation | 640×640 | 265.46 | 44.58 | 23.01 |
| yolov8l-seg (SiLU) | [yolov8](./samples/vision/yolov8) | Instance segmentation | 640×640 | 150.31 | 30.75 | 16.35 |
| yolov8x-seg (SiLU) | [yolov8](./samples/vision/yolov8) | Instance segmentation | 640×640 | 88.64 | 22.21 | 12.10 |
| yolov8n-seg (BST ReLU) | [yolov8_bst_modified](./samples/vision/yolov8_bst_modified) | Instance segmentation | 640×640 | — | 402.80 | 217.75 |
| yolov9c-seg | [yolov9](./samples/vision/yolov9) | Instance segmentation | 640×640 | 195.12 | 30.95 | 16.27 |
| yolov9e-seg | [yolov9](./samples/vision/yolov9) | Instance segmentation | 640×640 | 79.18 | 14.62 | 7.27 |
| yolov11n-seg | [yolo11](./samples/vision/yolo11) | Instance segmentation | 640×640 | 840.34 | 88.04 | 41.14 |
| yolov11s-seg | [yolo11](./samples/vision/yolo11) | Instance segmentation | 640×640 | 519.48 | 60.15 | 32.80 |
| yolov11m-seg | [yolo11](./samples/vision/yolo11) | Instance segmentation | 640×640 | 236.97 | 35.20 | 19.45 |
| yolov11l-seg | [yolo11](./samples/vision/yolo11) | Instance segmentation | 640×640 | 199.04 | 20.15 | 11.02 |
| yolov11x-seg | [yolo11](./samples/vision/yolo11) | Instance segmentation | 640×640 | 81.64 | 12.63 | 7.61 |
| yolo26n-seg | [yolo26](./samples/vision/yolo26) | Instance segmentation | 640×640 | 867.39 | 63.17 | 29.31 |
| yolo26s-seg | [yolo26](./samples/vision/yolo26) | Instance segmentation | 640×640 | 490.15 | 42.65 | 23.38 |
| yolo26m-seg | [yolo26](./samples/vision/yolo26) | Instance segmentation | 640×640 | 218.50 | 26.65 | 14.81 |
| yolo26l-seg | [yolo26](./samples/vision/yolo26) | Instance segmentation | 640×640 | 187.23 | 19.45 | 10.83 |
| yolo26x-seg | [yolo26](./samples/vision/yolo26) | Instance segmentation | 640×640 | 74.40 | 12.43 | 7.43 |
| stdc | [stdc](./samples/vision/stdc) | Semantic segmentation | 480×640 | — | 264.92 | 165.20 |
| unet_512x512 | [unet_seg](./samples/vision/unet_seg) | Semantic segmentation | 512×512 | — | 35.07 | 22.73 |
| unet_512x1024 | [unet_seg](./samples/vision/unet_seg) | Semantic segmentation | 512×1024 | — | 18.67 | 10.80 |
| yolo26n-sem | [yolo26](./samples/vision/yolo26) | Semantic segmentation | 512×1024 | — | 75.69 | 31.83 |
| yolo26s-sem | [yolo26](./samples/vision/yolo26) | Semantic segmentation | 512×1024 | — | 51.14 | 25.69 |
| yolo26m-sem | [yolo26](./samples/vision/yolo26) | Semantic segmentation | 512×1024 | — | 31.25 | 16.08 |
| yolo26l-sem | [yolo26](./samples/vision/yolo26) | Semantic segmentation | 512×1024 | — | 21.72 | 10.75 |
| yolo26x-sem | [yolo26](./samples/vision/yolo26) | Semantic segmentation | 512×1024 | — | 13.52 | 8.08 |
| edge_sam | [edgesam](./samples/vision/edgesam) | Promptable segmentation | 1024×1024 | — | 14.16 | 6.35 |
| edge_sam_3x | [edgesam](./samples/vision/edgesam) | Promptable segmentation | 1024×1024 | — | 14.16 | 6.35 |
| yolov8n-pose (SiLU) | [yolov8](./samples/vision/yolov8) | Pose estimation | 640×640 | 615.76 | 115.24 | 49.03 |
| yolov8s-pose (SiLU) | [yolov8](./samples/vision/yolov8) | Pose estimation | 640×640 | 454.34 | 82.70 | 40.87 |
| yolov8m-pose (SiLU) | [yolov8](./samples/vision/yolov8) | Pose estimation | 640×640 | 273.00 | 49.13 | 25.67 |
| yolov8l-pose (SiLU) | [yolov8](./samples/vision/yolov8) | Pose estimation | 640×640 | 168.38 | 34.17 | 18.40 |
| yolov8x-pose (SiLU) | [yolov8](./samples/vision/yolov8) | Pose estimation | 640×640 | 115.22 | 24.74 | 13.82 |
| yolov8n-pose (BST ReLU) | [yolov8_bst_modified](./samples/vision/yolov8_bst_modified) | Pose estimation | 640×640 | — | 437.40 | 226.46 |
| yolov11n-pose | [yolo11](./samples/vision/yolo11) | Pose estimation | 640×640 | 581.06 | 94.85 | 44.33 |
| yolov11s-pose | [yolo11](./samples/vision/yolo11) | Pose estimation | 640×640 | 451.06 | 65.05 | 35.91 |
| yolov11m-pose | [yolo11](./samples/vision/yolo11) | Pose estimation | 640×640 | 283.29 | 39.81 | 22.42 |
| yolov11l-pose | [yolo11](./samples/vision/yolo11) | Pose estimation | 640×640 | 231.16 | 21.60 | 11.92 |
| yolov11x-pose | [yolo11](./samples/vision/yolo11) | Pose estimation | 640×640 | 118.37 | 13.73 | 8.49 |
| yolo26n-pose | [yolo26](./samples/vision/yolo26) | Pose estimation | 640×640 | 596.56 | 65.45 | 31.57 |
| yolo26s-pose | [yolo26](./samples/vision/yolo26) | Pose estimation | 640×640 | 432.08 | 44.70 | 25.31 |
| yolo26m-pose | [yolo26](./samples/vision/yolo26) | Pose estimation | 640×640 | 275.55 | 29.18 | 16.80 |
| yolo26l-pose | [yolo26](./samples/vision/yolo26) | Pose estimation | 640×640 | 229.50 | 21.36 | 12.00 |
| yolo26x-pose | [yolo26](./samples/vision/yolo26) | Pose estimation | 640×640 | 118.03 | 13.97 | 8.58 |
| MobileNet-GDConv-56 | [landmark](./samples/vision/landmark) | Facial landmarks | 56×56 | — | 2811.52 | 1946.13 |
| MobileNet-GDConv-224 | [landmark](./samples/vision/landmark) | Facial landmarks | 224×224 | — | 1779.93 | 1191.10 |
| depth-anything-v2-vits | [depth_anything_v2](./samples/vision/depth_anything_v2) | Depth estimation | 518×518 | — | 1.85 | 1.00 |
| yolo26n-depth | [yolo26](./samples/vision/yolo26) | Depth estimation | 640×640 | — | 35.68 | 20.22 |
| yolo26s-depth | [yolo26](./samples/vision/yolo26) | Depth estimation | 640×640 | — | 29.31 | 17.87 |
| yolo26m-depth | [yolo26](./samples/vision/yolo26) | Depth estimation | 640×640 | — | 22.38 | 13.51 |
| yolo26l-depth | [yolo26](./samples/vision/yolo26) | Depth estimation | 640×640 | — | 17.32 | 10.20 |
| yolo26x-depth | [yolo26](./samples/vision/yolo26) | Depth estimation | 640×640 | — | 12.33 | 7.70 |
| IGEV-Stereo | [igev](./samples/vision/igev) | Stereo matching | 320×736 | — | 29.36 | 17.92 |
| LightStereo (OpenStereo-2) | [openstereo2](./samples/vision/openstereo2) | Stereo matching | 544×960 | — | 13.77 | 5.35 |
| dinov2_vits14_518 | [dinov2](./samples/vision/dinov2) | Visual feature extraction | 518×518 | 205.36 | — | — |
| dinov3-convnext-tiny | [dinov3](./samples/vision/dinov3) | Visual feature extraction | 224×224 | — | 29.32 | 20.16 |
| dinov3-vits16 | [dinov3](./samples/vision/dinov3) | Visual feature extraction | 224×224 | — | 15.96 | 12.15 |
| dinov3-vits16 | [dinov3](./samples/vision/dinov3) | Visual feature extraction | 256×256 | 48.11 | — | — |
| dinov3-vits16-tokens | [dinov3](./samples/vision/dinov3) | Visual feature extraction | 224×224 | — | 15.97 | 12.16 |
| vit_large_patch32_224 | [vit](./samples/vision/vit) | Visual feature extraction | 224×224 | 288.32 | — | — |
| superpoint | [superpoint](./samples/vision/superpoint) | Local features | 480×640 | — | 299.60 | 230.99 |
| lightglue | [lightglue](./samples/vision/lightglue) | Feature matching | 2 × 512 pts | — | 10.17 | 6.02 |
| superglue_indoor | [superglue](./samples/vision/superglue) | Feature matching | 2 × 512 pts | — | 7.42 | 5.75 |
| superglue_outdoor | [superglue](./samples/vision/superglue) | Feature matching | 2 × 512 pts | — | 7.43 | 5.76 |
| reid-mobilenetv2 | [reid](./samples/vision/reid) | Person re-identification | 256×128 | — | 2169.86 | 1474.80 |
| reid-osnet | [reid](./samples/vision/reid) | Person re-identification | 256×128 | — | 376.53 | 250.17 |
| reid-resnet50 | [reid](./samples/vision/reid) | Person re-identification | 256×128 | — | 514.28 | 300.78 |
| resnet50-bot-reid | [reid](./samples/vision/reid) | Person re-identification | 256×128 | — | 208.59 | 143.48 |
| condlanenet-resnet18-lane | [condlanenet](./samples/vision/condlanenet) | Lane detection | 320×800 | — | 255.42 | 132.45 |
| condlanenet-resnet34-lane | [condlanenet](./samples/vision/condlanenet) | Lane detection | 320×800 | — | 157.29 | 82.14 |
| condlanenet-resnet101-lane | [condlanenet](./samples/vision/condlanenet) | Lane detection | 320×800 | — | 43.58 | 28.17 |
| ppocrv6_small_det | [ppocrv6_small](./samples/vision/ppocrv6_small) | Text detection | 640×640 | — | 72.62 | 30.62 |
| ppocrv6_small_rec | [ppocrv6_small](./samples/vision/ppocrv6_small) | Text recognition | 48×320 | — | 195.14 | 135.56 |
| bevdet_r50 | [bevdet](./samples/vision/bevdet) | Multi-camera 3D detection | 256×704 | — | 42.12 | 22.87 |
| bevformer_tiny | [bevformer](./samples/vision/bevformer) | Multi-camera 3D detection | 480×800 | — | 6.87 | 5.39 |
| fastbev_m0 | [fastbev](./samples/vision/fastbev) | Multi-camera 3D detection | 256×704 | — | 74.14 | 34.49 |
| fastbev_m1 | [fastbev](./samples/vision/fastbev) | Multi-camera 3D detection | 320×880 | — | 61.93 | 28.43 |
| fastbev_m2 | [fastbev](./samples/vision/fastbev) | Multi-camera 3D detection | 256×704 | — | 50.96 | 24.38 |
| fastbev_m4 | [fastbev](./samples/vision/fastbev) | Multi-camera 3D detection | 320×880 | — | 19.53 | 9.77 |
| fastbev_m5 | [fastbev](./samples/vision/fastbev) | Multi-camera 3D detection | 512×1408 | — | 14.25 | 7.35 |
| pointpillars | [pointpillars](./samples/vision/pointpillars) | LiDAR 3D detection | 1×6×400×352 | — | 211.62 | 144.65 |
| pointpillars_mmdet3d_3class | [pointpillars](./samples/vision/pointpillars) | LiDAR 3D detection | 1×64×496×432 | — | 134.04 | 89.35 |
| pointpillars_mmdet3d_car | [pointpillars](./samples/vision/pointpillars) | LiDAR 3D detection | 1×64×496×432 | — | 134.06 | 91.21 |
| flashocc_m0 | [flashocc](./samples/vision/flashocc) | 3D occupancy prediction | 256×704 | — | 32.72 | 19.27 |
| flashocc_r50 | [flashocc](./samples/vision/flashocc) | 3D occupancy prediction | 256×704 | — | 22.14 | 11.26 |
| maptrv2 | [maptrv2](./samples/vision/maptrv2) | Vectorized HD map construction | 480×800 | — | 8.71 | 5.03 |

### Robotics

| Model | Sample | Task | Input (H×W) | NX-5000-D016-M | NX-3000-D008-M |
|---|---|---|---|---:|---:|
| act-aloha-sim-transfer-cube-policy | [act](./samples/robotics/act) | Robotic policy | 480×640 + 14D | 21.62 calls/s | 24.84 calls/s |
| np3o-go2-policy | [locomotion-np3o](./samples/robotics/locomotion-np3o) | Robotic policy | 1×225×1×1 | 2425.65 calls/s | 2055.67 calls/s |

### Speech and multimodal models

| Model | Sample | Task | Input (H×W) | NX-5000-D016-M | NX-3000-D008-M |
|---|---|---|---|---:|---:|
| sensevoice-small | [sensevoice](./samples/embodied/sensevoice) | Speech recognition (encoder) | 1×560×1×100 | 11.77 calls/s | 7.85 calls/s |
| en_US-lessac-medium | [pipertts](./samples/embodied/pipertts) | Text-to-speech (vocoder) | 1×192×1×4 | 220.60 calls/s | 183.13 calls/s |
| zh_CN-chaowen-medium | [pipertts](./samples/embodied/pipertts) | Text-to-speech (vocoder) | 1×192×1×4 | 220.41 calls/s | 183.04 calls/s |
| zh_CN-huayan-medium | [pipertts](./samples/embodied/pipertts) | Text-to-speech (vocoder) | 1×192×1×4 | 220.47 calls/s | 183.09 calls/s |
| zh_CN-huayan-x_low | [pipertts](./samples/embodied/pipertts) | Text-to-speech (vocoder) | 1×96×1×4 | 246.07 calls/s | 208.18 calls/s |
| zh_CN-xiao_ya-medium | [pipertts](./samples/embodied/pipertts) | Text-to-speech (vocoder) | 1×192×1×4 | 220.40 calls/s | 183.00 calls/s |
| smolvla-base | [smolvla](./samples/embodied/smolvla) | Robotic policy | 1×768×32×32 | 0.87 sets/s | 0.58 sets/s |

<!-- index:end -->

The table counts one 100-frame feature block per SenseVoice-Small call and four frames per Piper TTS vocoder call. One SmolVLA set counts each of the ten packages once. With two cameras and 10 denoising steps, each action chunk takes 39 NPU calls. Steady-state end-to-end latency is 2.527 s per chunk on NX-5000-D016-M and 4.603 s on NX-3000-D008-M.

### End-to-end speech performance

Timings use a resident model and report the median of three runs after one warm-up. SenseVoice-Small reads `zh.wav` and returns text. Piper TTS converts the default sentence to a waveform. Real-time factor (RTF) is processing time divided by audio duration. Lower is faster.

<!-- speech:start -->

| Model / voice | NX-5000-D016-M | RTF | NX-3000-D008-M | RTF |
|---|---:|---:|---:|---:|
| `sensevoice-small` | 1.210 s | 0.215 | 3.298 s | 0.587 |
| `en_US-lessac-medium` | 0.311 s | 0.135 | 1.077 s | 0.465 |
| `zh_CN-chaowen-medium` | 0.358 s | 0.121 | 1.245 s | 0.422 |
| `zh_CN-huayan-medium` | 0.367 s | 0.141 | 1.252 s | 0.475 |
| `zh_CN-huayan-x_low` | 0.214 s | 0.086 | 0.703 s | 0.281 |
| `zh_CN-xiao_ya-medium` | 0.389 s | 0.124 | 1.356 s | 0.430 |

<!-- speech:end -->

## Quick start

Clone the [YOLOv8](./samples/vision/yolov8) repository on a host with Git LFS. The Python sample runs directly from that repository.

```bash
git lfs install
git clone --branch bstnnx-8.3.1 https://github.com/bst-sesamex/sesamex-nx3-nx5-yolov8.git
cd sesamex-nx3-nx5-yolov8
git lfs pull
```

Copy the complete model repository to the board, preserving executable permissions. Start at its root with libbsnnrt 0.13.0, matching PyBSNN, NumPy and OpenCV installed. The Python sample detects the board automatically. For C++, use `c1200` on NX-5000-D016-M and `a1000` on NX-3000-D008-M.

```bash
(cd runtime/python && python3 pybsnn_demo.py)

CHIP=c1200
(cd runtime/cpp && bash run_demo.sh "$CHIP")
```

## Sample structure

```text
samples/vision/yolov8/
└── README.md              # Model introduction and GitHub links
```

In the linked repository, open `conversion/` for conversion settings, `runtime/` for inference code,
and `evaluator/` and `benchmarks/` for accuracy and performance results.

## Dependencies

- **BSNN runtime** ships with the board system image. The examples use `libbsnnrt 0.13.0`.
- **PyBSNN** wheels target CPython 3.10 on aarch64. Install NumPy, OpenCV and pybind11 first. The two platforms use identical wheel filenames, so select the matching board.
- **Model files** reside in each model repository. Some files require Git LFS. Check the model repository for any additional dependencies.

## Contributing

See [CONTRIBUTING.md](./CONTRIBUTING.md) to add a sample or update the model index.

## License

This project uses the [Apache License 2.0](./LICENSE). Model repositories, third-party software and datasets retain their respective licenses.
