#!/usr/bin/env python3
"""Build the bilingual model index from the checked-out SesameX repositories."""
import argparse
import csv
from decimal import Decimal
import io
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "docs" / "manifests"
PREFIX = "sesamex-nx3-nx5-"
BRANCH = "bstnnx-8.3.1"
ORG = "bst-sesamex"
PAGES = ("README.md", "README_cn.md")
NX3 = "NX-3000-D008-M"
NX5 = "NX-5000-D016-M"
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
                   nx3_parts=len(a), nx5_parts=len(c), nx3_rate=nx3, nx5_rate=nx5, unit=unit,
                   repository=url, source=f"{url}/blob/{commit}/README.md?plain=1#L{line}")


def order(row):
    def natural(s):
        return [int(v) if v.isdigit() else v for v in re.split(r"(\d+)", s)]
    model = row["model"]
    scale = re.match(r"yolov?\d+([ntsmcblxe])(?:-|$)", model)
    return (TASKS.index(row["task_cn"]), natural(row["family"].replace("yolov", "yolo")),
            "ntsmcblxe".index(scale[1]) if scale else 0, natural(model))


def export_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def sample_index(rows):
    urls = {r["family"]: r["repository"] for r in rows}
    samples = {}
    manifest = [f"branch: {BRANCH}", "models:"]
    for page in sorted((ROOT / "samples").glob("*/*/README.md")):
        directory = page.parent
        family = directory.name
        require(family in urls and family not in samples, f"Unexpected sample: {page}")
        require(list(directory.iterdir()) == [page], f"Expected only README.md in {directory}")
        url = urls[family]
        text = page.read_text(encoding="utf-8")
        for dest in (url, f"{url}/tree/{BRANCH}", f"{url}/blob/{BRANCH}/README_cn.md"):
            require(f"]({dest})" in text, f"{page}: expected link to {dest}")
        samples[family] = directory.relative_to(ROOT).as_posix()
        manifest.extend([f"  - sample: {samples[family]}", f"    repository: {url}"])
    require(samples.keys() == urls.keys(), f"Missing samples: {urls.keys() - samples.keys()}")
    return samples, "\n".join(manifest) + "\n"


def render(rows, samples, cn):
    if cn:
        summary = f"共 {len(samples)} 个模型系列、{len(rows)} 个模型规格。点击 Sample 查看简介并进入对应的 GitHub 仓库。"
        labels = ["模型", "Sample", "任务", "输入 (H×W)"]
        categories = [("vision", "视觉类"), ("robotics", "机器人控制"), ("embodied", "语音与多模态")]
    else:
        summary = (f"Browse {len(rows)} variants across {len(samples)} model families. Select a Sample for an introduction "
                   "and a link to its GitHub repository.")
        labels = ["Model", "Sample", "Task", "Input (H×W)"]
        categories = [("vision", "Vision"), ("robotics", "Robotics"), ("embodied", "Speech and multimodal models")]
    lines = [summary]
    for category, title in categories:
        group = [r for r in rows if samples[r["family"]].split("/")[1] == category]
        if not group:
            continue
        vision = category == "vision"
        suffix = " (FPS)" if vision else ""
        header = labels + [NX5 + suffix, NX3 + suffix]
        lines += ["", "### " + title, "", "| " + " | ".join(header) + " |", "|---|---|---|---|---:|---:|"]
        for r in group:
            family = r["family"]
            require((r["unit"] == "FPS") == vision, f"Check sample category for {family}")
            model = r["model"]
            # Some repositories omit the detection suffix from their package IDs.
            if family.startswith("yolo") and r["task"] == YOLO_TASKS["det"][0] and not model.endswith("-det"):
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
            unit = {"FPS": "", "calls/s": " 次/秒" if cn else " calls/s",
                    "sets/s": " 组/秒" if cn else " sets/s"}[r["unit"]]
            link = f"[{family}](./{samples[family]})"
            shape = r["input"].replace(" pts", " 点") if cn else r["input"]
            task = r["task_cn" if cn else "task"]
            if family == "fastvit":
                task += "（精度待优化）" if cn else " (accuracy pending optimization)"
            cells = [model, link, task, shape,
                     r["nx5_rate"] + unit, r["nx3_rate"] + unit]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the individual Git repositories")
    parser.add_argument("--check", action="store_true", help="Verify generated files without writing")
    args = parser.parse_args()
    repos = sorted(p for p in args.source.glob(PREFIX + "*") if p.is_dir())
    require(repos, "No model repositories found")
    current = MANIFESTS / "benchmarks.csv"
    if current.exists():
        with current.open(encoding="utf-8") as stream:
            previous = {PREFIX + r["family"] for r in csv.DictReader(stream)}
        missing = previous - {p.name for p in repos}
        require(not missing, f"Source directory is missing repositories: {sorted(missing)}")
    reports = set()
    rows = sorted((row for repo in repos for row in collect(repo, reports)), key=order)
    files = {p for repo in repos for p in repo.glob("benchmarks/*/*/*.md")}
    require(files == reports, f"Check unreferenced benchmark reports: {files ^ reports}")
    samples, manifest = sample_index(rows)
    outputs = {MANIFESTS / "benchmarks.csv": export_csv(rows), MANIFESTS / "models.yaml": manifest}
    for name in PAGES:
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        cn = name == PAGES[1]
        for key, content in (("index", render(rows, samples, cn)), ("speech", speech_table(args.source, rows, cn))):
            start, end = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
            require(text.count(start) == text.count(end) == 1 and text.index(start) < text.index(end), path)
            text = text.split(start)[0] + start + "\n\n" + content + "\n\n" + end + text.split(end)[1]
        outputs[path] = text
    for path, data in outputs.items():
        if args.check:
            require(path.read_bytes() == data.encode(), f"Out of date: {path.name}")
        else:
            path.write_bytes(data.encode())
    print(f"{len(repos)} repositories, {len(rows)} variants, {len(reports)} reports verified")


if __name__ == "__main__":
    main()
