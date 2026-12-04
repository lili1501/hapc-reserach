#!/bin/bash
# Get Natural Questions (train) in the simplified format at $DEST/simplified-nq-train.jsonl.gz.
# License: CC BY-SA 3.0 (Google).
#
# Google's Cloud bucket now refuses anonymous downloads (403), so this uses Google's
# official Hugging Face copy: google-research-datasets/natural_questions, config "default",
# files default/train-*.parquet (~57 GB), then converts them with
# scripts/nq_hf_to_simplified.py. If you already have simplified-nq-train.jsonl.gz in
# $DEST, the download is skipped and only the check at the end runs.
#
# Run inside a job (scripts/slurm/d4_nq_download.sbatch), not on a login node.
set -euo pipefail
DEST="${DEST:-${NQ_DIR:-/blue/parisa.rashidi/spriyadarshani/data/nq}}"
WORKERS="${WORKERS:-8}"
mkdir -p "$DEST/hf"
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/blue/parisa.rashidi/spriyadarshani/.cache/huggingface}"

if [ -s "$DEST/simplified-nq-train.jsonl.gz" ]; then
  echo "already have $DEST/simplified-nq-train.jsonl.gz"
else
  # 1) download the Parquet train files (resumes if rerun)
  python - "$DEST/hf" "$WORKERS" <<'EOF'
import sys
from huggingface_hub import snapshot_download
path = snapshot_download("google-research-datasets/natural_questions", repo_type="dataset",
                         allow_patterns=["default/train-*"], local_dir=sys.argv[1],
                         max_workers=int(sys.argv[2]))
print("downloaded to", path)
EOF
  n=$(ls "$DEST"/hf/default/train-*.parquet 2>/dev/null | wc -l)
  echo "parquet train files: $n"; du -sh "$DEST/hf"
  [ "$n" -gt 0 ] || { echo "no parquet files downloaded"; exit 1; }

  # 2) convert to the simplified format
  python -c "import pyarrow" 2>/dev/null || pip install --quiet pyarrow
  python scripts/nq_hf_to_simplified.py \
    --inputs "$DEST/hf/default/train-*.parquet" \
    --out "$DEST/simplified-nq-train.jsonl.gz" --workers "$WORKERS"
fi

ls -lh "$DEST/simplified-nq-train.jsonl.gz"
python - "$DEST/simplified-nq-train.jsonl.gz" <<'EOF'
import gzip, json, sys
with gzip.open(sys.argv[1], "rt") as f:
    ex = json.loads(f.readline())
need = {"document_text", "document_url", "question_text", "annotations", "long_answer_candidates"}
print("fields ok" if need <= ex.keys() else f"MISSING: {need - ex.keys()}")
print(ex["document_url"]); print(ex["question_text"])
EOF
echo "When the build job has run fine, you can free ~57 GB with:  rm -r $DEST/hf"
