# COCO 2017

From this directory, run the following command with Bash, wget and unzip installed. Choose an empty destination for the validation images and annotations.

```bash
bash download_full_coco.sh ./data
```

The images appear in `data/val2017/` and annotations in `data/annotations/`. The [class list](./coco_classes.names) contains 80 categories. See the [YOLOv8 sample](../../samples/vision/yolov8/) for deployment and evaluation.
