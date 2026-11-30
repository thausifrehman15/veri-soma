# Local Qwen3-VL pre-annotation

The PC uses `OpenVINO/Qwen3-VL-4B-Instruct-int4-ov` with isolated dependencies in
`runtime/local_annotation/openvino_deps`. Existing Qwen2 models are retained.
Images stay on this computer. No robot connection or YOLO is required.

From this repository in PowerShell:

```powershell
# Download/resume and verify the official weights.
D:\VLM\python311\python.exe -u runtime/maintenance/download_openvino_annotation_model.py

# Compare five reference images before starting the full batch.
D:\VLM\python311\python.exe -u tools/dataset/local_vlm_batch.py --benchmark --device GPU

# Start/resume the selected batch. The annotation editor must be running.
D:\VLM\python311\python.exe -u tools/dataset/local_vlm_batch.py --device GPU

# Alternatively run in the background, inspect it, or stop after the current image.
D:\VLM\python311\python.exe tools/dataset/local_annotation_job.py start
D:\VLM\python311\python.exe tools/dataset/local_annotation_job.py status
D:\VLM\python311\python.exe tools/dataset/local_annotation_job.py stop
```

If the integrated GPU cannot run the model, test `--device CPU` instead. Loading
and first compilation are separate from per-image inference time.

The selection contains 1,994 original frames plus 6 existing negative crops:
24 existing annotations are preserved and 1,976 new predictions are requested.
The five labels are `door_open`, `door_closed`, `table`, `chair`, and `person`.
Each image contains up to four prominent targets; this is not exhaustive object
detection ground truth.

Results are in `C:\Users\Maggie77\Desktop\VLM_Finetune_Data\run04_20min\batch_2000`:

- `selection_manifest.json`: chosen images, source timestamps and hashes.
- `benchmark_gpu.json` / `benchmark_cpu.json`: measured results and reference boxes.
- `benchmark_previews`: visual comparison images.
- `model_predictions.jsonl`: resumable raw predictions, latency and source hashes.
- `progress.json`: current progress and estimated remaining time.
- `batch_report.json`: final counts; `complete` only when every requested image has a valid response.

Ctrl+C stops inference. Running the same command resumes completed predictions.
Invalid responses are logged, never converted into empty negative labels.

Open `http://127.0.0.1:18767/` and select **Pending model review** to edit new boxes.
Automatic suggestions are excluded from training until reviewed. After checking
and correcting a sample, tick **Reviewed by me** and save. Original images and
previous annotations are preserved. The batch is from one recording, so use a
separate recording for final model evaluation.

## 2026-11-28 update

- Downloaded the official 3.108 GB OpenVINO Qwen3-VL-4B INT4 model; verified weight SHA256 checksums.
- Confirmed Iris Xe GPU inference. The constrained five-image trial took 4.2–9.5 seconds per image after loading.
- Improved full-doorway boxes and constrained responses to the five classes and at most four objects.
- Known trial errors remain: one wall-edge door false positive, a missed person, and merged neighboring tables. These are model suggestions requiring correction, not human ground truth.
- Started the resumable 1,976-image new-prediction job, preserving all 24 existing samples.

## 2026-11-29 completion

- Completed all 1,976 new predictions; combined with 24 preserved samples, the selection contains 2,000 annotated images and 3,440 boxes.
- All 2,000 selected image hashes, source timestamps, box bounds and LabelMe exports passed integrity checks.
- The 1,976 automatic suggestions remain pending human review and excluded from training. There are currently no human-confirmed samples.
- See `validation_report.json` and `batch_report.json` for final counts. In the editor, select **Pending model review** to correct boxes and door states.
