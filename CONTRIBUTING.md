# Contributing to SesameX Model Zoo

1. Add a directory under `samples/vision/`, `samples/robotics/` or `samples/embodied/`. Use the suffix of the corresponding `sesamex-nx3-nx5-<family>` repository as its name.
2. Add only `README.md` in that directory. Introduce the model in English and Chinese and link to the model repository and its release branch. See [YOLOv8](./samples/vision/yolov8/).
3. Keep weights, conversion assets, runtimes and evaluation reports in the model repository. Document its dependencies, data sources and license there.
4. [Regenerate the index](./utils/tools/README.md) and run the consistency check. Check both languages and the order of the platform columns.
