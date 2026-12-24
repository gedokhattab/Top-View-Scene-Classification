import { deepStrictEqual, equal } from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { gunzipSync, gzipSync } from "node:zlib";

const projectRoot = new URL("../", import.meta.url);
const read = path => readFileSync(new URL(path, projectRoot));
const sourcePaths = [
  "src/train.py", "src/dataset.py", "src/models.py", "src/convnext.py",
  "src/hybrid_vit.py", "HybridViT/run.py", "HybridViT/package_results.py",
  "outputs/folds.csv",
];
const bundle = Object.fromEntries(
  sourcePaths.map(path => [path, gzipSync(read(path)).toString("base64")]),
);
const cells = [];

function addCell(cell_type, source) {
  cells.push({
    cell_type,
    metadata: {},
    source: source.trim().split(/(?<=\n)/),
    ...(cell_type === "code" ? { execution_count: null, outputs: [] } : {}),
  });
}

addCell("markdown", `# Hybrid Vision Transformer

Attach the competition dataset in Kaggle and select a GPU. Use **Save Version → Save & Run All** to retain the finished ZIP in the saved version's **Output**. For an interactive run, set **Persistence → Files only** before training.

Set \`SMOKE_TEST = True\` for a two-batch check. The full run trains folds 0 through 4 on the team's locked split and reuses completed folds when their files are available.`);

addCell("code", `from pathlib import Path
import base64
import gzip
import subprocess
import sys
import zipfile

SMOKE_TEST = False
DATA_DIR = None  # Optional dataset folder containing test.csv, data/, and test/.
DRIVE_FILE_ID = None  # Optional Drive ZIP ID. Enable Internet to use this fallback.
BATCH_SIZE = 16

working = Path("/kaggle/working")
root = working / "HybridViT_project"
out = root / "outputs" / "hybrid_vit"
archive = working / "HybridViT_5_Fold_Results.zip"

bundle = ${JSON.stringify(bundle, null, 2)}
for name, encoded in bundle.items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.decompress(base64.b64decode(encoded)))`);

const template = JSON.parse(read("Notebooks/convnext_Kaggle.ipynb"));
const inputHeading = template.cells.findIndex(
  cell => cell.cell_type === "markdown" && cell.source.join("").trim() === "## Prepare the input data",
);
const inputCell = template.cells[inputHeading + 1];
equal(inputHeading >= 0 && inputCell?.cell_type, "code");
const inputSource = inputCell.source.join("");
equal(inputSource.includes('/tmp/m5_input'), true);
addCell("markdown", "## Prepare the input data");
addCell("code", inputSource.replace("/tmp/m5_input", "/tmp/hybrid_vit_input"));

addCell("markdown", "## Train the Hybrid ViT");
addCell("code", `def run(script, *args):
    command = [sys.executable, "-u", script, *map(str, args)]
    with subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)

args = ["--data-dir", data, "--out-dir", out, "--batch-size", BATCH_SIZE]
if SMOKE_TEST:
    args.append("--smoke-test")
else:
    probe = "import tensorflow as tf; raise SystemExit(not tf.config.list_physical_devices('GPU'))"
    if subprocess.run([sys.executable, "-c", probe]).returncode:
        raise RuntimeError("Enable a GPU in Kaggle Session options before training.")
    args.extend(["--epochs", 50, "--mixed-precision", "--resume"])
run("HybridViT/run.py", *args)`);

addCell("markdown", "## Save the five-fold results");
addCell("code", `if not SMOKE_TEST:
    run("HybridViT/package_results.py", "--data-dir", data, "--out-dir", out,
        "--archive", archive)
    print(f"Download {archive.name} from Output.")`);

const notebook = {
  nbformat: 4,
  nbformat_minor: 4,
  metadata: { kernelspec: { display_name: "Python 3", name: "python3", language: "python" } },
  cells,
};
const json = JSON.stringify(notebook, null, 1);
const setup = JSON.parse(json).cells[1].source.join("");
const restored = JSON.parse(setup.split("bundle = ")[1].split("\nfor name,")[0]);
for (const path of sourcePaths) {
  deepStrictEqual(gunzipSync(Buffer.from(restored[path], "base64")), read(path));
}
equal(read("outputs/folds.csv").toString().trim().split("\n").length, 11477);
writeFileSync(new URL("Notebooks/hybrid_vit_Kaggle.ipynb", projectRoot), json + "\n");
console.log("Verified the notebook source bundle and 11,476 locked split rows.");
