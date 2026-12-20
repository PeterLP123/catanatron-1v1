# RunPod Gen-12 Training Workflow

Standalone post-fix 224-feature Gen-12 self-play + SWA-4 Born-Again distillation pipeline (`train_run83_gen12.py`), bootstrapping directly from the bundled Run 80 `RN` v4 `.json.gz` weights on the repaired engine.

## 1. Local smoke test (free, ~1–2 min on CPU)

```bash
python scripts/runpod/train_run83_gen12.py \
  --smoke --waves 1 --out-dir runs/83-gen12-smoke
```

## 2. Provision a GPU pod on RunPod (Secure Cloud, CUDA >= 12.8)

Pick a high-vCPU GPU pod with stock (self-play is CPU-bound via Rayon; SWA Born-Again training is GPU-bound — e.g., RTX 4090 / A40 / L40S with 16–32+ vCPUs and >= 24 GB VRAM):

```bash
runpodctl user
runpodctl gpu list
runpodctl pod create \
  --name catan-gen12 \
  --template-id runpod-torch-v280 \
  --gpu-id "NVIDIA GeForce RTX 4090" \
  --min-cuda-version 12.8 \
  --container-disk-in-gb 40 \
  --volume-in-gb 80 \
  --wait
```

Get the SSH command:

```bash
runpodctl ssh info <pod-id>
```

## 3. Bootstrap and launch Gen-12 in `tmux`

On the pod:

```bash
git clone https://github.com/PeterLP123/catanatron-1v1.git /workspace/catanatron-1v1
bash /workspace/catanatron-1v1/scripts/runpod/bootstrap_pod.sh

tmux new -s gen12
source /workspace/.venv/bin/activate
cd /workspace/catanatron-1v1
python scripts/runpod/train_run83_gen12.py \
  --out-dir /workspace/runs/83-rust-nnue-v5-gen12 \
  --waves 2 \
  2>&1 | tee /workspace/runs/83-gen12.log
```

The script is shard- and model-cache-resumable: re-running the same command skips already-collected `.npz` shards and already-trained fold models.

## 4. Pull the exported `.json.gz` bundle and tear down the pod

When `run83_gen12_summary.json` confirms a significant win over Run 80 `RN` v4 (`p < 0.01`):

```bash
# Copy ~8 MB of gzipped weights + summary back locally via scp or runpodctl send/receive:
# /workspace/runs/83-rust-nnue-v5-gen12/wave2_gen12b/bundle/nnue_*_v5_*.json.gz
# /workspace/runs/83-rust-nnue-v5-gen12/run83_gen12_summary.json

# Cost guard: remove the pod immediately when done (stopped pods still bill for disk):
runpodctl pod remove <pod-id>
```
