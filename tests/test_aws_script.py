"""scripts/aws_train_v2.sh: same commands as notebook 11, resumes, skips finished steps.

Used on AWS (notebook 12) and on Kaggle (notebook 13, with its own Python).

The dry run replaces aws, nvidia-smi and the environment's python with small stand-ins, so it
needs neither a GPU nor AWS.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "aws_train_v2.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

FAKE_AWS = r"""#!/usr/bin/env bash
echo "aws $*" >> "$LOG"
[ "$1" = s3 ] || exit 1; shift; op=$1; shift
map() { echo "$1" | sed "s#^s3://#$FAKES3/#"; }
src=$(map "$1"); dst=$(map "$2")
case $op in
  cp) if [ "$2" = - ]; then cat "$src"; else mkdir -p "$(dirname "$dst")"; cp "$src" "$dst"; fi ;;
  sync) [ -d "$src" ] || exit 0; mkdir -p "$dst"
        (cd "$src" && find . -type f ! -name '*.tmp*' -exec cp --parents {} "$dst" \;) ;;
esac
"""

FAKE_PYTHON = r"""#!/usr/bin/env bash
echo "python $*" >> "$LOG"
if [ "$1" = "-c" ]; then
  case "$2" in *"device='cuda'"*) exit 0 ;; *get_device_name*) echo fake GPU; exit 0 ;; esac
  exec "$REAL_PY" "$@"
fi
out=$(printf '%s\n' "$@" | sed -n 's/^out_dir=//p')
if [ "$2" = reefwatch.models.train ]; then
  mkdir -p "$out"
  echo "start: $(cat "$out/last.pt" 2>/dev/null || echo fresh)" >> "$LOG"
  printf 'epoch,macro_recall_l2\n15,0.5\n' > "$out/history.csv"
  echo partial > "$out/last.tmp"; echo done > "$out/summary.json"
fi
exit 0
"""


def _exe(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_script_syntax():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_script_matches_notebook_11_and_results_config():
    script = SCRIPT.read_text()
    nb = json.loads((ROOT / "notebooks" / "11_version2_colab.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    seed_cell = next(c for c in code if "reefwatch.models.train" in c and "epochs=15" in c)
    for arg in ("data.manifests=data/manifests_v2", "epochs=15", "convnext_m_official_seed"):
        assert arg in seed_cell and arg in script, arg
    runs = yaml.safe_load((ROOT / "configs" / "results_v2.yaml").read_text())
    names = {Path(v).name for v in runs["runs"].values()}
    assert {"convnext_m_official_ensemble", "dinov2_probe_m_official"} <= names
    for name in names:
        assert name in script, name
    for nb_name in ("12_aws_training.ipynb", "13_kaggle_training.ipynb"):
        nb = json.loads((ROOT / "notebooks" / nb_name).read_text())
        assert any("scripts/aws_train_v2.sh" in "".join(c["source"]) for c in nb["cells"])


@pytest.mark.skipif(shutil.which("tar") is None, reason="needs tar")
@pytest.mark.parametrize("own_python", [False, True], ids=["aws", "kaggle"])
def test_dry_run_resumes_skips_and_uploads(tmp_path, own_python):
    home, bin_dir, s3 = tmp_path / "home", tmp_path / "bin", tmp_path / "s3"
    (home / "venv" / "bin").mkdir(parents=True)
    bin_dir.mkdir()
    _exe(bin_dir / "aws", FAKE_AWS)
    _exe(bin_dir / "nvidia-smi", "#!/usr/bin/env bash\necho Tesla T4\n")
    py = (bin_dir if own_python else home / "venv" / "bin") / "python"
    _exe(py, FAKE_PYTHON)

    bucket = s3 / "bucket"
    (bucket / "data" / "manifests_v2").mkdir(parents=True)
    (bucket / "data" / "manifests_v2" / "points.parquet").write_text("x")
    src = tmp_path / "src" / "patches_v2" / "7"
    src.mkdir(parents=True)
    for i in range(3):
        (src / f"{i}.jpg").write_text("j")
    with tarfile.open(bucket / "data" / "patches_v2_jpg.tar", "w") as tar:
        tar.add(src.parent, arcname="patches_v2")
    seed0 = bucket / "results" / "convnext_m_official_seed0"
    seed0.mkdir(parents=True)
    (seed0 / "last.pt").write_text("after epoch 3")  # saved on Colab
    seed1 = bucket / "results" / "convnext_m_official_seed1"
    seed1.mkdir(parents=True)
    (seed1 / "summary.json").write_text("{}")  # finished earlier

    log = tmp_path / "log"
    env = os.environ | {
        "HOME": str(home), "PATH": f"{bin_dir}:{os.environ['PATH']}", "BUCKET": "s3://bucket/",
        "FAKES3": str(s3), "LOG": str(log), "REAL_PY": sys.executable,
    }  # fmt: skip
    steps = []
    if own_python:  # Kaggle: PyTorch is already installed, so no setup step
        env |= {"PY": str(py), "WORK": str(tmp_path / "work")}
        steps = ["data", "seeds", "ensemble", "probe", "upload"]
    out = subprocess.run(["bash", str(SCRIPT), *steps], env=env, capture_output=True, text=True,
                         timeout=120, check=True).stdout  # fmt: skip
    work = tmp_path / "work" if own_python else home / "rw"

    calls = log.read_text()
    assert "3 patch files" in out and "seed 1 already finished" in out
    assert calls.count("-m reefwatch.models.train") == 2  # seeds 0 and 2
    assert "start: after epoch 3" in calls and "start: fresh" in calls
    assert "workers=4" in calls
    assert "-m reefwatch.models.ensemble" in calls and "-m reefwatch.models.calibrate" in calls
    assert (work / "patches_v2" / ".complete").exists()
    assert not list(work.glob("*.tar"))  # streamed, never stored
    assert (bucket / "results" / "convnext_m_official_seed2" / "summary.json").exists()
    assert not list((bucket / "results").rglob("*.tmp"))  # half-written checkpoints stay local
