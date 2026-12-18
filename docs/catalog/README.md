# Model catalog

[English index](../../README.md) · [中文模型索引](../../README_cn.md)

- [Model repositories](../manifests/models.yaml) maps each sample directory to the GitHub branch containing its code and models.
- [Benchmarks](../manifests/benchmarks.csv) contains one row per model variant. Filter by `unit` and compare `nx5_rate` (C1200) with `nx3_rate` (A1000). The `source` column pins the benchmark row to its Git commit.

Each model repository maintains its own package manifest, conversion inputs and reports.
