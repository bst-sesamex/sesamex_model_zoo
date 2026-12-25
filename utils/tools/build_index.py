#!/usr/bin/env python3
"""Build the bilingual model index from the checked-out SesameX repositories."""
import argparse
import csv
from decimal import Decimal
import io
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "docs" / "manifests"
PREFIX = "sesamex-nx3-nx5-"
BRANCH = "bstnnx-8.3.1"
NX7_PREFIX = "sesamex-nx7-"
NX7_BRANCH = "bst_ai_tools_2.2.0"
ORG = "bst-sesamex"
PAGES = ("README.md", "README_cn.md")
NX7_PAGES = ("README_en.md", "README.md")
NX3 = "NX-3000-D008-M"
NX5 = "NX-5000-D016-M"
NX7 = "NX-7100-D032-L"
CSV_FIELDS = (
    "model", "family", "task", "task_cn", "input",
    "nx3_parts", "nx5_parts", "nx7_parts",
    "nx3_rate", "nx5_rate", "nx7_rate",
    "unit", "repository", "source",
)
RATE_UNITS = {"FPS": "FPS", "calls/s": "次/秒", "sets/s": "组/秒"}
TASKS = [
    "目标检测", "旋转框检测", "图像分类", "实例分割", "语义分割", "交互式分割", "姿态估计", "人脸关键点",
    "深度估计", "立体匹配", "视觉特征提取", "局部特征提取", "特征匹配", "行人重识别", "车道线检测", "文本检测", "文本识别",
    "多相机 3D 检测", "激光点云 3D 检测", "3D 占用预测", "矢量化高精地图构建",
    "语音识别（编码器）", "语音合成（声码器）", "具身/运控策略",
]
# Repositories with a four-column timing table list tasks separately.
TASK_BY_REPO = {
    "depth_anything_v2": ("Depth estimation", "深度估计"),
    "edgesam": ("Promptable segmentation", "交互式分割"),
    "faster_rcnn": ("Object detection", "目标检测"),
    "igev": ("Stereo matching", "立体匹配"),
    "landmark": ("Facial landmarks", "人脸关键点"),
    "lightglue": ("Feature matching", "特征匹配"),
    "openstereo2": ("Stereo matching", "立体匹配"),
    "repghost": ("Image classification", "图像分类"),
    "stdc": ("Semantic segmentation", "语义分割"),
    "superglue": ("Feature matching", "特征匹配"),
    "superpoint": ("Local features", "局部特征提取"),
    "unet_seg": ("Semantic segmentation", "语义分割"),
}
# Repositories whose packages cover different tasks list them per model.
TASK_BY_MODEL = {
    "ppocrv6_small_det": ("Text detection", "文本检测"),
    "ppocrv6_small_rec": ("Text recognition", "文本识别"),
}
YOLO_TASKS = {"det": ("Object detection", "目标检测"), "cls": ("Image classification", "图像分类"),
              "seg": ("Instance segmentation", "实例分割"), "pose": ("Pose estimation", "姿态估计")}
# Same name, different weights (checked against the ONNX sources): these keep one row per
# platform group, and the suffix says which variant a row is.
SPLIT_NX3_NX5 = {
    "yolov5m-det": " (BST ReLU)", "yolov10n-det": " (BST ReLU6)", "yolov11n-det": " (BST ReLU6)",
    "yolov12n-det": " (BST ReLU6)", "vit_base_patch16_224": " (augreg2)",
    **{f"yolo26{scale}-det": " (one2one)" for scale in "nsmlx"},
}
SPLIT_NX7 = {f"yolo26{scale}-det": " (one2many)" for scale in "nsmlx"}
NX7_TASK_BY_REPO = {
    "dinov2": ("Visual feature extraction", "视觉特征提取"),
    "dinov3": ("Visual feature extraction", "视觉特征提取"),
    "edgenext": ("Image classification", "图像分类"),
    "fastvit": ("Image classification", "图像分类"),
    "googlenet": ("Image classification", "图像分类"),
    "hgnetv2": ("Image classification", "图像分类"),
    "mobilenetv1": ("Image classification", "图像分类"),
    "mobilenetv2": ("Image classification", "图像分类"),
    "mobilenetv3": ("Image classification", "图像分类"),
    "mobilenetv4": ("Image classification", "图像分类"),
    "vit": ("Image classification", "图像分类"),
    "yolov5": ("Object detection", "目标检测"),
    "yolov10": ("Object detection", "目标检测"),
    "yolov12": ("Object detection", "目标检测"),
    "yolov13": ("Object detection", "目标检测"),
}
NX7_TASK_BY_MODEL = {
    "vit_large_patch32_224": ("Visual feature extraction", "视觉特征提取"),
}
NX7_TASK_LABELS = {
    ("object detection", "目标检测"): ("Object detection", "目标检测"),
    ("oriented object detection", "旋转框检测"): ("Oriented object detection", "旋转框检测"),
    ("image classification", "图像分类"): ("Image classification", "图像分类"),
    ("instance segmentation", "实例分割"): ("Instance segmentation", "实例分割"),
    ("pose estimation", "姿态估计"): ("Pose estimation", "姿态估计"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def table(page):
    lines = page.read_text(encoding="utf-8").splitlines()
    headers = []
    for i, line in enumerate(lines):
        if not line.startswith("|"):
            continue
        columns = [v.strip() for v in line.strip("|").split("|")]
        # Three-column end-to-end tables can use the same board and FPS labels.
        # Five-column tables list model, input and task with one package per platform.
        if len(columns) not in (4, 5, 6):
            continue
        for unit, translated in RATE_UNITS.items():
            label = translated if page.name == PAGES[1] else unit
            if len(columns) == 4:
                label = "ms / " + label
            if columns[-2:] == [f"{NX3} ({label})", f"{NX5} ({label})"]:
                headers.append((i, unit))
    require(len(headers) == 1, f"{page}: expected one {NX3} / {NX5} benchmark table")
    i, unit = headers[0]
    rows = {}
    for number, line in enumerate(lines[i + 2:], i + 3):
        if not line.startswith("|"):
            break
        cells = [v.strip(" `") for v in line.strip("|").split("|")]
        require(len(cells) in (4, 5, 6) and cells[0] not in rows, f"{page}:{number}: invalid row")
        rows[cells[0]] = (number, cells)
    require(rows, f"{page}: empty table")
    return unit, rows


def field(pattern, text, source):
    m = re.search(pattern, text, re.M)
    require(m, f"{source}: missing {pattern}")
    return m[1]


def check_rate(repo, chip, cell, reports):
    paths = re.findall(r"\((benchmarks/[^()]+\.md)\)", cell)
    policy = repo.name == PREFIX + "smolvla"
    if policy:
        # The policy README links its ten reports in the package table.
        page = (repo / PAGES[0]).read_text(encoding="utf-8")
        paths = re.findall(rf"\((benchmarks/{chip}/[^()]+/policy\.md)\)", page)
        require(len(paths) == 10, f"{repo}: expected ten policy reports for {chip}")
    require(paths and len(paths) == len(set(paths)), f"{repo}: invalid links in {cell}")
    latency = Decimal(0)
    for path in paths:
        require(path.startswith(f"benchmarks/{chip}/") and ".." not in Path(path).parts, path)
        f = repo / path
        text = f.read_text(encoding="utf-8")
        if policy:
            stage = f.parent.name.split("-")[-2]
            latency += Decimal(field(rf"Median time per `{re.escape(stage)}` call \| ([\d.]+) ms", text, f))
            reports.add(f)
            continue
        require("| Timing status | Completed |" in text and "bsnn_run" in text and
                "bsnn_wait" in text and "batch 1" in text, f"{f}: check timing method")
        field(r"^\| Date \| ([0-9-]+) ", text, f)
        reports.add(f)
        latency += Decimal(field(r"Latency \(median\) \| \*\*([\d.]+) ms", text, f))
        package_rate = field(r"Equivalent rate \| \*\*([\d.]+) FPS", text, f)
    # Package rates use unrounded timings. Split models use the sum of displayed medians.
    rate = field(r"(\d+\.\d+)", cell.split("(")[0].split("/")[-1], repo)
    expected = package_rate if len(paths) == 1 else f"{Decimal(1000) / latency:.2f}"
    require(rate == expected, f"{repo}/{paths[0]}: {rate} vs {expected}")
    if "/" in cell.split("(")[0]:
        require(Decimal(cell.split("/")[0]) == latency, f"{repo}: latency mismatch in {cell}")
    return rate, paths


def describe(family, model, en, cn, first_report):
    if len(en) == 6:
        task = (en[1].replace("Object Detection", "Object detection"), cn[1])
        if family == "smolvla":
            # Native policy reports contain timings only. Both READMEs specify the input.
            require(en[2:4] == ["1x768x32x32", "10"], f"{model}: check policy package layout")
            return task, en[2].replace("x", "×")
        text = first_report.read_text(encoding="utf-8")
        shapes = re.findall(r"^\| input .*? \| (\S+) \|", text, re.M)
        require(en[2] in shapes, f"{first_report}: check input shape {en[2]}")
        dims = en[2].split("x")
        shape = "×".join(dims[-2:] if dims[:2] == ["1", "3"] else dims)
        if family == "act":
            shape += " + 14D"
        return task, shape
    if model in TASK_BY_MODEL:
        task = TASK_BY_MODEL[model]
    elif family.startswith("yolo"):
        task = YOLO_TASKS[model.split("-", 1)[1] if "-" in model else "det"]
    else:
        task = TASK_BY_REPO[family]
    if family == "depth_anything_v2":
        return task, "518×518"  # Image before CPU patch embedding.
    if family in ("lightglue", "superglue"):
        return task, "2 × 512 pts"
    text = first_report.read_text(encoding="utf-8")
    m = re.search(r"^\| in 0(?: \(`[^`]+`\))? \| ([\d ×]+) \| .* \| (WHD|DWH) \|", text, re.M)
    require(m, f"{first_report}: missing input 0 layout")
    dims = m[1].split(" × ")
    # WHD lists width, height, channels; DWH lists channels, width, height. Batch is last.
    width, height, channels, batch = dims if m[2] == "WHD" else (dims[1], dims[2], dims[0], dims[3])
    require(batch == "1" and channels == "3", first_report)
    return task, f"{height}×{width}"


def collect(repo, reports):
    family = repo.name[len(PREFIX):]
    url = f"https://github.com/{ORG}/{repo.name}"
    remote = git(repo, "remote", "get-url", "origin").replace("git@github.com:", "https://github.com/")
    require(remote in (url, url + ".git"), f"{repo}: check origin")
    require(git(repo, "branch", "--show-current") == BRANCH, f"{repo}: check branch")
    require(not git(repo, "status", "--porcelain", "--", *PAGES, "benchmarks"), f"{repo}: uncommitted sources")
    commit = git(repo, "rev-parse", "HEAD")
    unit, en_rows = table(repo / PAGES[0])
    cn_unit, cn_rows = table(repo / PAGES[1])
    require(unit == cn_unit, f"{repo}: rate units differ by language")
    require(en_rows.keys() == cn_rows.keys(), f"{repo}: model list differs by language")
    for model, (line, en) in en_rows.items():
        _, cn = cn_rows[model]
        require(en[-2:] == cn[-2:] and en[2:-3] == cn[2:-3], f"{repo}/{model}: bilingual mismatch")
        nx3, a = check_rate(repo, "a1000", en[-2], reports)
        nx5, c = check_rate(repo, "c1200", en[-1], reports)
        parts = str(len(a)) if len(a) == len(c) else f"{len(a)} / {len(c)}"
        if len(en) == 5:
            require(len(a) == len(c) == 1, f"{repo}/{model}: expected one package per platform")
        else:
            require(all(r[-3].split(" (")[0].split("（")[0].strip() == parts for r in (en, cn)),
                    f"{repo}/{model}: check package counts")
        task, shape = describe(family, model, en, cn, repo / a[0])
        require((task, shape) == describe(family, model, en, cn, repo / c[0]),
                f"{repo}/{model}: input differs by platform")
        require(task[1] in TASKS, f"{repo}: unknown task {task}")
        require((unit == "FPS") == (task[1] not in TASKS[-3:]), f"{repo}: check rate unit")
        # Older published BEVFormer READMEs also list two retired variants.
        if family == "bevformer" and model in ("bevformer_small", "bevformer_base"):
            continue
        yield dict(model=model, family=family, task=task[0], task_cn=task[1], input=shape,
                   nx3_parts=len(a), nx5_parts=len(c), nx7_parts="",
                   nx3_rate=nx3, nx5_rate=nx5, nx7_rate="", unit=unit,
                   repository=url, source=f"{url}/blob/{commit}/README.md?plain=1#L{line}")


def nx7_table(page):
    lines = page.read_text(encoding="utf-8").splitlines()
    headers = []
    for i, line in enumerate(lines):
        if not line.startswith("|"):
            continue
        columns = [v.strip() for v in line.strip("|").split("|")]
        if columns[-1].lower() in ("fps", "板端 fps"):
            headers.append((i, columns))
    require(len(headers) == 1, f"{page}: expected one FPS benchmark table")
    i, columns = headers[0]
    rows = {}
    for number, line in enumerate(lines[i + 2:], i + 3):
        if not line.startswith("|"):
            break
        cells = [v.strip(" `*") for v in line.strip("|").split("|")]
        require(len(cells) == len(columns) and cells[0] not in rows, f"{page}:{number}: invalid row")
        require(re.fullmatch(r"\d+\.\d{2}", cells[-1]), f"{page}:{number}: invalid FPS {cells[-1]}")
        rows[cells[0]] = (number, cells)
    require(rows, f"{page}: empty table")
    return columns, rows


def nx7_manifest(path):
    """Parse chip, default input shape and a2000l variant fields from manifest.yaml without PyYAML."""
    text = path.read_text(encoding="utf-8")
    chip = field(r"^chip:\s*(.+?)\s*$", text, path).strip("\"'")
    require(chip == NX7, f"{path}: expected chip {NX7}, got {chip}")

    input_size = None
    in_input = False
    reading_size_list = False
    size_items = []
    for line in text.splitlines():
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*:", line):
            in_input = line.startswith("input:")
            reading_size_list = False
            continue
        if not in_input:
            continue
        m = re.match(r"^\s+shape:\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]", line)
        if m:
            input_size = (int(m[3]), int(m[4]))
            reading_size_list = False
            continue
        m = re.match(r"^\s+size:\s*\[(\d+),\s*(\d+)\]", line)
        if m:
            input_size = (int(m[1]), int(m[2]))
            reading_size_list = False
            continue
        if re.match(r"^\s+size:\s*$", line):
            reading_size_list = True
            size_items = []
            continue
        if reading_size_list:
            m = re.match(r"^\s*-\s*(\d+)\s*$", line)
            if m:
                size_items.append(int(m[1]))
                if len(size_items) == 2:
                    input_size = (size_items[0], size_items[1])
                    reading_size_list = False
            else:
                reading_size_list = False

    variants = {}
    current = None
    for line in text.splitlines():
        m = re.match(r"^\s+-\s+variant:\s*(.+?)\s*$", line)
        if m:
            name = m[1].strip("\"'")
            current = {}
            variants[name] = current
            continue
        if current is None:
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*:", line):
            current = None
            continue
        m = re.match(r"^\s+fps_sampbench:\s*([\d.]+)\s*$", line)
        if m:
            current["fps_sampbench"] = f"{Decimal(m[1]):.2f}"
        m = re.match(r"^\s+input_size:\s*(\d+)\s*$", line)
        if m:
            n = int(m[1])
            current["input_size"] = (n, n)
        m = re.match(r"^\s+task_output:\s*(.+?)\s*$", line)
        if m:
            current["task_output"] = m[1].strip("\"'")
    return input_size, variants


def verify_nx7_rate(repo, model, rate, variants):
    if model in variants and "fps_sampbench" in variants[model]:
        expected = variants[model]["fps_sampbench"]
        require(rate == expected, f"{repo}/{model}: README FPS {rate} vs manifest {expected}")
        return
    retest = repo / "benchmarks" / "a2000l" / "board_retest_20261223.json"
    if retest.exists():
        data = json.loads(retest.read_text(encoding="utf-8"))
        by_model = {item["variant"]: item for item in data.get("models", [])}
        require(model in by_model and "p1_100" in by_model[model].get("fps", {}), f"{retest}: missing {model}")
        expected = f"{Decimal(str(by_model[model]['fps']['p1_100']['device_fps'])):.2f}"
        require(rate == expected, f"{retest}/{model}: README FPS {rate} vs p1_100 {expected}")
        return
    cls_bench = repo / "benchmarks" / "a2000l" / "cls.md"
    if cls_bench.exists():
        _, bench_rows = nx7_table(cls_bench)
        require(model in bench_rows, f"{cls_bench}: missing {model}")
        expected = bench_rows[model][1][-1]
        require(rate == expected, f"{cls_bench}/{model}: README FPS {rate} vs report {expected}")
        return
    raise ValueError(f"{repo}/{model}: no manifest or benchmark evidence found for FPS {rate}")


def collect_nx7(repo):
    family = repo.name[len(NX7_PREFIX):]
    url = f"https://github.com/{ORG}/{repo.name}"
    remote = git(repo, "remote", "get-url", "origin").replace("git@github.com:", "https://github.com/")
    require(remote in (url, url + ".git"), f"{repo}: check origin")
    require(git(repo, "branch", "--show-current") == NX7_BRANCH, f"{repo}: check branch")
    require(not git(repo, "status", "--porcelain", "--", *NX7_PAGES, "manifest.yaml", "benchmarks"),
            f"{repo}: uncommitted sources")
    commit = git(repo, "rev-parse", "HEAD")
    en_cols, en_rows = nx7_table(repo / NX7_PAGES[0])
    cn_cols, cn_rows = nx7_table(repo / NX7_PAGES[1])
    require(en_rows.keys() == cn_rows.keys(), f"{repo}: model list differs by language")
    default_size, variants = nx7_manifest(repo / "manifest.yaml")
    en_col_names = [c.lower() for c in en_cols]
    has_task = "task" in en_col_names
    task_idx = en_col_names.index("task") if has_task else None
    input_idx = en_col_names.index("input") if "input" in en_col_names else None
    for model, (line, en) in en_rows.items():
        _, cn = cn_rows[model]
        rate = en[-1]
        require(rate == cn[-1], f"{repo}/{model}: bilingual FPS mismatch ({rate} vs {cn[-1]})")
        verify_nx7_rate(repo, model, rate, variants)
        if has_task:
            key = (en[task_idx].lower(), cn[task_idx])
            require(key in NX7_TASK_LABELS, f"{repo}/{model}: unknown task {key}")
            task = NX7_TASK_LABELS[key]
        elif model in NX7_TASK_BY_MODEL:
            task = NX7_TASK_BY_MODEL[model]
            if model == "vit_large_patch32_224":
                require("no classification head" in variants.get(model, {}).get("task_output", ""),
                        f"{repo}/{model}: check task_output in manifest.yaml")
        else:
            require(family in NX7_TASK_BY_REPO, f"{repo}: unknown NX7 task for {family}")
            task = NX7_TASK_BY_REPO[family]
        require(task[1] in TASKS, f"{repo}: unknown task {task}")
        size = variants.get(model, {}).get("input_size") or default_size
        require(size is not None, f"{repo}/{model}: missing input size")
        shape = f"{size[0]}×{size[1]}"
        if input_idx is not None:
            require(en[input_idx].replace("x", "×") == shape, f"{repo}/{model}: input mismatch {en[input_idx]} vs {shape}")
        yield dict(model=model, family=family, task=task[0], task_cn=task[1], input=shape,
                   nx3_parts="", nx5_parts="", nx7_parts=1,
                   nx3_rate="", nx5_rate="", nx7_rate=rate, unit="FPS",
                   repository=url, source=f"{url}/blob/{commit}/{NX7_PAGES[0]}?plain=1#L{line}")


def order(row):
    def natural(s):
        return [int(v) if v.isdigit() else v for v in re.split(r"(\d+)", s)]
    model = row["model"]
    scale = re.match(r"yolov?\d+([ntsmcblxe])(?:-|$)", model)
    return (TASKS.index(row["task_cn"]), natural(row["family"].replace("yolov", "yolo")),
            "ntsmcblxe".index(scale[1]) if scale else 0, natural(model))


def export_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def load_existing_csv(path):
    if not path.exists():
        return [], []
    nx3_nx5, nx7 = [], []
    nx3_url = f"https://github.com/{ORG}/{PREFIX}"
    nx7_url = f"https://github.com/{ORG}/{NX7_PREFIX}"
    with path.open(encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            row = {k: raw.get(k, "") for k in CSV_FIELDS}
            if row["repository"].startswith(nx3_url):
                nx3_nx5.append(row)
            elif row["repository"].startswith(nx7_url):
                nx7.append(row)
            else:
                raise ValueError(f"{path}: unrecognized repository {row['repository']}")
    return nx3_nx5, nx7


def sample_dirs():
    return {p.parent.name: p.parent.relative_to(ROOT).as_posix()
            for p in sorted((ROOT / "samples").glob("*/*/README.md"))}


def check_samples(rows, nx7_rows):
    """Each family has one Sample page that links every platform repository."""
    pages = sample_dirs()
    all_rows = rows + nx7_rows
    families = {r["family"] for r in all_rows}
    require(pages.keys() == families, f"Sample pages differ from families: {pages.keys() ^ families}")
    for family, directory in pages.items():
        page = ROOT / directory / "README.md"
        require(list(page.parent.iterdir()) == [page], f"Expected only README.md in {page.parent}")
        text = page.read_text(encoding="utf-8")
        for url, branch, readme in {(r["repository"], NX7_BRANCH if r["nx7_rate"] else BRANCH,
                                     "README.md" if r["nx7_rate"] else "README_cn.md")
                                    for r in all_rows if r["family"] == family}:
            for dest in (url, f"{url}/tree/{branch}", f"{url}/blob/{branch}/{readme}"):
                require(f"]({dest})" in text, f"{page}: expected link to {dest}")
    return pages


def sample_manifest(rows, samples):
    """models.yaml lists the NX3/NX5 repositories."""
    urls = {r["family"]: r["repository"] for r in rows}
    manifest = [f"branch: {BRANCH}", "models:"]
    for family, directory in sorted(samples.items(), key=lambda item: item[1]):
        if family in urls:
            manifest.extend([f"  - sample: {directory}", f"    repository: {urls[family]}"])
    return "\n".join(manifest) + "\n"


def display_name(row):
    """Index name; NX7 package IDs are mapped to the NX3/NX5 names of the same model."""
    family, model = row["family"], row["model"]
    if row["nx7_rate"]:
        if family.startswith("yolo"):
            model = re.sub(r"^yolo(11|12)", r"yolov\1", model)
        elif family in ("edgenext", "fastvit"):
            model = model.split(".")[0]
        elif family == "googlenet":
            model = "googlenet"
        elif family == "hgnetv2":
            model = model.replace("PP-HGNetV2-B", "hgnetv2-b") + "-cls"
        elif model == "mobilenetv1_100.ra4_e3600_r224_in1k":
            model = "mobilenetv1-cls"
        elif family == "dinov3":
            model = "dinov3-vits16"
    # Some repositories omit the detection suffix from their package IDs.
    if family.startswith("yolo") and row["task"] == YOLO_TASKS["det"][0] and not model.endswith("-det"):
        model += "-det"
    if family == "yolov8_bst_modified":
        model += " (BST ReLU)"
    elif family == "yolov8":
        model += " (SiLU)"
    elif family == "openstereo2":
        model = "LightStereo (OpenStereo-2)"
    elif family == "igev":
        model = "IGEV-Stereo"
    elif family == "landmark":
        model = {"size56": "MobileNet-GDConv-56", "size224": "MobileNet-GDConv-224"}.get(model, model)
    return model + (SPLIT_NX7 if row["nx7_rate"] else SPLIT_NX3_NX5).get(model, "")


def merge_platforms(rows, nx7_rows):
    """One index entry per model and input size across all platforms."""
    entries = {}
    for r in rows + nx7_rows:
        name = display_name(r)
        key = (r["task_cn"], r["family"], name, r["input"])
        if key not in entries:
            entries[key] = dict(r, name=name, order_key=(order(dict(r, model=name if r["nx7_rate"] else r["model"]))))
        else:
            require(r["nx7_rate"] and not entries[key]["nx7_rate"], f"Duplicate index entry: {key}")
            entries[key]["nx7_rate"] = r["nx7_rate"]
    return sorted(entries.values(), key=lambda e: e["order_key"])


def render(rows, nx7_rows, samples, cn):
    entries = merge_platforms(rows, nx7_rows)
    families = len({e["family"] for e in entries})
    if cn:
        summary = f"共 {families} 个模型系列、{len(entries)} 个模型规格。点击 Sample 查看简介并进入对应的 GitHub 仓库。"
        labels = ["模型", "Sample", "任务", "输入 (H×W)"]
        categories = [("vision", "视觉类"), ("robotics", "机器人控制"), ("embodied", "语音与多模态")]
    else:
        summary = (f"Browse {len(entries)} variants across {families} model families. Select a Sample for an introduction "
                   "and a link to its GitHub repository.")
        labels = ["Model", "Sample", "Task", "Input (H×W)"]
        categories = [("vision", "Vision"), ("robotics", "Robotics"), ("embodied", "Speech and multimodal models")]
    lines = [summary]
    for category, title in categories:
        group = [e for e in entries if samples[e["family"]].split("/")[1] == category]
        if not group:
            continue
        vision = category == "vision"
        suffix = " (FPS)" if vision else ""
        platforms = [NX7, NX5, NX3] if vision else [NX5, NX3]
        header = labels + [name + suffix for name in platforms]
        lines += ["", "### " + title, "", "| " + " | ".join(header) + " |",
                  "|---|---|---|---|" + "---:|" * len(platforms)]
        for e in group:
            family = e["family"]
            require((e["unit"] == "FPS") == vision, f"Check sample category for {family}")
            unit = {"FPS": "", "calls/s": " 次/秒" if cn else " calls/s",
                    "sets/s": " 组/秒" if cn else " sets/s"}[e["unit"]]
            link = f"[{family}](./{samples[family]})"
            shape = e["input"].replace(" pts", " 点") if cn else e["input"]
            task = e["task_cn" if cn else "task"]
            if family == "fastvit" and e["nx5_rate"]:
                task += "（精度待优化）" if cn else " (accuracy pending optimization)"
            rates = [e["nx7_rate"], e["nx5_rate"], e["nx3_rate"]][0 if vision else 1:]
            cells = [e["name"], link, task, shape] + [r + unit if r else "—" for r in rates]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def speech_timings(page):
    """Read resident latency and real-time factor, separate from NPU package rates."""
    timings = {}
    for line in page.read_text(encoding="utf-8").splitlines():
        cells = [v.strip(" `") for v in line.strip("|").split("|")]
        if cells[0] not in (NX3, NX5) or not re.fullmatch(r"\d+\.\d+", cells[-1]):
            continue
        require(len(cells) in (4, 5), f"{page}: invalid speech timing row")
        key = (cells[1] if len(cells) == 5 else "sensevoice-small", cells[0])
        require(key not in timings and re.fullmatch(r"\d+\.\d+ s", cells[-2]), f"{page}: check {key}")
        timings[key] = cells[-2:]
    return timings


def speech_table(source, rows, cn):
    lines = [f"| {'模型 / 音色' if cn else 'Model / voice'} | {NX5} | RTF | {NX3} | RTF |",
             "|---|---:|---:|---:|---:|"]
    for family in ("sensevoice", "pipertts"):
        repo = source / (PREFIX + family)
        en, zh = (speech_timings(repo / page) for page in PAGES)
        models = [row["model"] for row in rows if row["family"] == family]
        expected = {(model, board) for model in models for board in (NX3, NX5)}
        require(en == zh and en.keys() == expected, f"{repo}: check bilingual speech timings")
        for model in models:
            cells = [f"`{model}`", *en[model, NX5], *en[model, NX3]]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def replace_section(text, key, content, path):
    start, end = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
    require(text.count(start) == text.count(end) == 1 and text.index(start) < text.index(end), path)
    return text.split(start)[0] + start + "\n\n" + content + "\n\n" + end + text.split(end)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path,
                        help="Directory containing the sesamex-nx3-nx5-* Git repositories")
    parser.add_argument("--nx7", type=Path,
                        help="Directory containing the sesamex-nx7-* Git repositories")
    parser.add_argument("--check", action="store_true", help="Verify generated files without writing")
    args = parser.parse_args()
    require(args.source or args.nx7, "Provide a sesamex-nx3-nx5 source directory and/or --nx7")

    current = MANIFESTS / "benchmarks.csv"
    nx3_nx5_rows, nx7_rows = load_existing_csv(current)
    outputs = {}
    summary = []
    readme_sections = {name: [] for name in PAGES}

    if args.source:
        repos = sorted(p for p in args.source.glob(PREFIX + "*") if p.is_dir())
        require(repos, "No NX3/NX5 model repositories found")
        previous = {PREFIX + r["family"] for r in nx3_nx5_rows}
        missing = previous - {p.name for p in repos}
        require(not missing, f"Source directory is missing repositories: {sorted(missing)}")
        reports = set()
        nx3_nx5_rows = sorted((row for repo in repos for row in collect(repo, reports)), key=order)
        files = {p for repo in repos for p in repo.glob("benchmarks/*/*/*.md")}
        require(files == reports, f"Check unreferenced benchmark reports: {files ^ reports}")
        for name in PAGES:
            cn = name == PAGES[1]
            readme_sections[name].append(("speech", speech_table(args.source, nx3_nx5_rows, cn)))
        summary.append(f"NX3/NX5: {len(repos)} repositories, {len(nx3_nx5_rows)} variants, {len(reports)} reports verified")

    if args.nx7:
        nx7_repos = sorted(p for p in args.nx7.glob(NX7_PREFIX + "*") if p.is_dir())
        require(nx7_repos, "No NX7 model repositories found")
        previous_nx7 = {NX7_PREFIX + r["family"] for r in nx7_rows}
        missing_nx7 = previous_nx7 - {p.name for p in nx7_repos}
        require(not missing_nx7, f"NX7 source directory is missing repositories: {sorted(missing_nx7)}")
        nx7_rows = sorted((row for repo in nx7_repos for row in collect_nx7(repo)), key=order)
        summary.append(f"NX7: {len(nx7_repos)} repositories, {len(nx7_rows)} variants verified")

    samples = check_samples(nx3_nx5_rows, nx7_rows)
    if args.source:
        outputs[MANIFESTS / "models.yaml"] = sample_manifest(nx3_nx5_rows, samples)
    for name in PAGES:
        readme_sections[name].append(("index", render(nx3_nx5_rows, nx7_rows, samples, name == PAGES[1])))
    outputs[current] = export_csv(nx3_nx5_rows + nx7_rows)
    for name in PAGES:
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        for key, content in readme_sections[name]:
            text = replace_section(text, key, content, path)
        outputs[path] = text
    for path, data in outputs.items():
        if args.check:
            require(path.read_bytes() == data.encode(), f"Out of date: {path.name}")
        else:
            path.write_bytes(data.encode())
    print("; ".join(summary))


if __name__ == "__main__":
    main()
