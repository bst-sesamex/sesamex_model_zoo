# Updating the index

Use Python 3.8 or later and Git. The generator reads local checkouts and requires no Python packages or network access. NX3/NX5 source directories must be named `sesamex-nx3-nx5-<family>`, have their corresponding `bst-sesamex` GitHub origin and use the `bstnnx-8.3.1` branch. NX7 source directories must be named `sesamex-nx7-<family>`, have their corresponding `bst-sesamex` GitHub origin and use the `bst_ai_tools_2.2.0` branch. Keep the source READMEs, manifests and benchmark reports committed so the CSV links point to the data used.

From the overview repository root, pass the NX3/NX5 directory, `--nx7` for the NX7 directory, or both. Existing rows for the omitted platform group are preserved verbatim from `docs/manifests/benchmarks.csv`. The generator stops if any repository in the current CSV for the refreshed platform group is missing.

```bash
SOURCE=../sesamex-nx3-nx5_github
NX7_SOURCE=../sesamex-nx7
python3 utils/tools/build_index.py "$SOURCE"
python3 utils/tools/build_index.py --nx7 "$NX7_SOURCE"
python3 utils/tools/build_index.py --nx7 "$NX7_SOURCE" --check
git diff -- README.md README_cn.md docs/manifests/
```

The script replaces the section between the index comments (`<!-- index:start -->` / `<!-- index:end -->` for NX3/NX5 and `<!-- nx7-index:start -->` / `<!-- nx7-index:end -->` for NX7) in each README and writes one CSV row per repository and model ID. The numeric columns `nx3_rate`, `nx5_rate` and `nx7_rate` correspond to NX-3000-D008-M, NX-5000-D016-M and NX-7100-D032-L, respectively. Filter by `unit` before sorting. The `source` link pins the English README (`README.md` for NX3/NX5, `README_en.md` for NX7) to the source commit, while the NX3/NX5 Sample column links to a local introduction and the NX7 Repository column links directly to the `sesamex-nx7-*` GitHub repository. Each NX3/NX5 sample README links to its GitHub repository and release branch. Refreshing NX3/NX5 also updates `docs/manifests/models.yaml`.

The separate speech table uses resident latency and real-time factor from the bilingual Piper TTS and SenseVoice-Small READMEs. Each voice or model needs one entry per board. The CSV retains the standalone NPU rates.

The generator checks the two language tables, package counts, chip paths, timing status and rate calculations. A shared package may contribute to multiple models, as in DINOv3. Five-column tables (model, input, task and the two board rates) must link one package per board, and `TASK_BY_MODEL` assigns the task per model, as in PP-OCRv6 Small. The report count uses distinct paths. If a repository changes its table format, input layout or rate definition, review its benchmark method and update `build_index.py` before regenerating.

All platforms share the model index: rows with the same task, family, name and input size are merged (`display_name`), and each Sample page links the repository of every platform that has the model. Names listed in `SPLIT_NX3_NX5` / `SPLIT_NX7` differ in weights and stay on separate rows.
