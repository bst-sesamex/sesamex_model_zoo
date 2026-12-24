# Updating the index

Use Python 3.8 or later and Git. The generator reads local checkouts and requires no Python packages or network access. Each source directory must be named `sesamex-nx3-nx5-<family>`, have its corresponding `bst-sesamex` GitHub origin and use the `bstnnx-8.3.1` branch. Keep the source READMEs and benchmark reports committed so the CSV links point to the data used.

From the overview repository root, set the path to the directory containing **all** model repositories. The generator stops if any repository in the current CSV is missing.

```bash
SOURCE=../sesamex-nx3-nx5_github
python3 utils/tools/build_index.py "$SOURCE"
python3 utils/tools/build_index.py "$SOURCE" --check
git diff -- README.md README_cn.md docs/manifests/
```

The script replaces the section between the two index comments in each README and writes one CSV row per repository and model ID. The numeric columns `nx3_rate` and `nx5_rate` correspond to NX-3000-D008-M and NX-5000-D016-M, respectively. Filter by `unit` before sorting. The `source` link pins the English README to the source commit, while the Sample column links to a local introduction. Each sample README links to its GitHub repository and release branch. The script also updates `docs/manifests/models.yaml`.

The separate speech table uses resident latency and real-time factor from the bilingual Piper TTS and SenseVoice-Small READMEs. Each voice or model needs one entry per board. The CSV retains the standalone NPU rates.

The generator checks the two language tables, package counts, chip paths, timing status and rate calculations. A shared package may contribute to multiple models, as in DINOv3. Five-column tables (model, input, task and the two board rates) must link one package per board, and `TASK_BY_MODEL` assigns the task per model, as in PP-OCRv6 Small. The report count uses distinct paths. If a repository changes its table format, input layout or rate definition, review its benchmark method and update `build_index.py` before regenerating.
