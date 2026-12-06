# Stand sources

The sources the stand's expected values are read from, by upstream and the commit or version
the tasks cite, with their licences. A task's `tasks/<source>/<name>.json` (field `source`) and
docstring quote the values and point to the file and lines; copies of the sources are kept
outside this repository. Checked against the quoted values on 2026-12-06.

Licence roles:
- **stand** — use allowed at least for non-commercial evaluation.
- **training** — the licence allows using the code to train the analyzer
  (permissive: Apache-2.0, MIT, BSD).

## Sources of the stand's tasks

| Tasks | Upstream | Commit / version | Files | Licence | stand | training |
|---|---|---|---|---|---|---|
| `lambdalabs/` (34) | github.com/lambdal/deeplearning-benchmark | `aa5addb6` (2025-12-17; master had no later commit on 2026-11-12, the date the v2 sets cite) | `pytorch/pytorch-train-throughput{,-v2}-{fp16,fp32}.csv`, `pytorch/pytorch-train-bs-*.csv`, `pytorch/scripts/config*`, `pytorch/results/` | no licence file | yes | **no** |
| `lambdalabs/` (code) | github.com/LambdaLabsML/DeepLearningExamples, branch `lambda/benchmark` | `667536cc` (2025-12-10) | `PyTorch/Classification/ConvNets`, `PyTorch/LanguageModeling/{BERT,Transformer-XL}`, `PyTorch/Recommendation/NCF`, `PyTorch/SpeechSynthesis/Tacotron2` | Apache-2.0 per model | yes | yes |
| `timm/resnet152_amp_bs192` | github.com/huggingface/pytorch-image-models | `af97f99` (no commit cited) | `results/benchmark-train-amp-nchw-pt112-cu113-rtx3090.csv`, `benchmark.py` | Apache-2.0 | yes | yes |
| `tensorrt_llm/` (11) | github.com/NVIDIA/TensorRT-LLM | `0c9430e` (2025-09-15) | `docs/source/performance/perf-overview.md`, `tensorrt_llm/bench/`, `benchmarks/cpp/utils/` | Apache-2.0 | yes | yes |
| `pytorch_blog/sdxl_bf16_a100` | pytorch.org/blog/accelerating-generative-ai-3; code github.com/huggingface/diffusion-fast | page fetched 2026-12-06 (last updated 2024-11-14); code `7b43ba4` (no commit cited) | the page; the code | site terms; code Apache-2.0 | yes | code only |
| `runcrate/sdxl_fp16_bs1` | dev.to/runcrate/sdxl-images-per-dollar-on-four-gpus-rtx-a6000-l40s-rtx-5090-and-h100-eager-vs-torchcompile-16no | page fetched 2026-12-06 (posted 2026-10-27, edited 2026-11-04) | the page | site terms | yes | **no** |
| `hf_blog/flux1_dev_bf16_quant_baseline` | huggingface.co/blog/diffusers-quantization | page fetched 2026-12-06 | the page, BF16 row | site terms | yes | **no** |
| `productionizing_diffusion/flux1_dev_bf16` | a-r-r-o-w.github.io/blog/00001_productionizing_diffusion-1/ (the cited `.../blog/3_blossom/...` URL redirects there); code github.com/a-r-r-o-w/productionizing-diffusion | page fetched 2026-12-06; code `3b0097c` (no commit cited) | "Establishing a baseline"; `post_1/` | site terms; code MIT | yes | code only |
| `cogvideo/` (3) | github.com/THUDM/CogVideo | `7a1af71` (2025-11-04) | `README.md` model table, `inference/cli_demo.py` | code Apache-2.0; model weights: The CogVideoX License (`MODEL_LICENSE`) | yes | code only |
| `wan_video/wan21_*` (3) | github.com/Wan-Video/Wan2.1 | `9737cba` (2026-03-05) | `README.md`, `assets/comp_effic.png`, `generate.py`, `wan/` | Apache-2.0 | yes | yes |
| `wan_video/wan22_*` (3) | github.com/Wan-Video/Wan2.2 | `1ea34ff` (2026-09-21) | `README.md` (lines 426-440), `assets/comp_effic.png`, `generate.py`, `wan/` | Apache-2.0 | yes | yes |
| `x_dub/` (2) | arXiv 2512.25066v2 (2026-03-24), Table 9; code github.com/bytedance/LatentSync, github.com/Rudrabha/Wav2Lip | v2; LatentSync `a229c39`, Wav2Lip `bac9a81` | the paper; `scripts/inference.py`, `inference.py` | arXiv licence; LatentSync Apache-2.0; Wav2Lip non-commercial | yes | LatentSync code only |
| `faster_qwen3_tts/qwen3_tts_1_7b_clone_baseline` | github.com/andimarafioti/faster-qwen3-tts | README `7e94b8d` (H100 row `9070338`), BLOG values as at `7e94b8d` (the H100 baseline row first appears at `a10186b`) | `README.md`, `BLOG.md`, `benchmarks/baseline.py`, `ref_audio.wav` | MIT | yes | yes |
| `index_tts/` (2) | github.com/index-tts/index-tts | `56eead7` (2026-08-11) | `README.md` "Inference Speed" (lines 464-470) | bilibili Model Use License Agreement | yes (check the agreement) | **no** |
| `krauncher_tutorials/` (10) | Krauncher's own calibration runs (not an independent check) | — | — | — | — | — |

## Other collected sources (not used by tasks)

| Folder | Upstream | Commit | Date | Repo licence | stand | training |
|---|---|---|---|---|---|---|
| `mlcommons__training` | github.com/mlcommons/training | `7bf4fbd2b8cb` | 2026-09-28 | Apache-2.0 | yes | yes, except below |
| `mlcommons__inference` | github.com/mlcommons/inference | `3fbc32993999` | 2026-09-02 | Apache-2.0 | yes | yes, except below |
| `mlcommons__training_results_v6.0` | github.com/mlcommons/training_results_v6.0 | `eabf23a07b2a` | 2026-06-15 | Apache-2.0 (submitters' files may carry own headers) | yes | per file header |
| `mlcommons__inference_results_v6.0` | github.com/mlcommons/inference_results_v6.0 | `4d3916ac9cf4` | 2026-04-03 | Apache-2.0 (submitters' files may carry own headers) | yes | per file header |
| `huggingface__transformers` (`examples/` only) | github.com/huggingface/transformers | `cc0618a18035` | 2026-10-13 | Apache-2.0 | yes | yes |
| `huggingface__diffusers` (`examples/` only) | github.com/huggingface/diffusers | `e04f0c5f2439` | 2026-10-19 | Apache-2.0 | yes | yes |
| `CentML__DeepView.Predict` | github.com/CentML/DeepView.Predict (archived) | `8f8e682b0738` | 2024-12-16 | Apache-2.0 | yes | yes |
| `eriklindernoren__PyTorch-GAN` | github.com/eriklindernoren/PyTorch-GAN | `36d3c77` | 2021-01-06 | MIT | yes | yes |
| `junyanz__pytorch-CycleGAN-and-pix2pix` | github.com/junyanz/pytorch-CycleGAN-and-pix2pix | `2a7afba` | 2025-08-06 | BSD (CycleGAN, pix2pix, DCGAN parts) | yes | yes |
| `NVIDIA__pix2pixHD` | github.com/NVIDIA/pix2pixHD | `14b3b3c` | 2024-09-30 | BSD | yes | yes |
| `lucidrains__lightweight-gan` | github.com/lucidrains/lightweight-gan | `efbec45` | 2025-01-11 | MIT | yes | yes |
| `ajbrock__BigGAN-PyTorch` | github.com/ajbrock/BigGAN-PyTorch | `9845943` | 2019-07-18 | MIT | yes | yes |
| `rosinality__stylegan2-pytorch` | github.com/rosinality/stylegan2-pytorch | `bef283a` | 2021-11-24 | MIT + NVIDIA Source Code License (see exceptions) | yes | **no** |
| `NVlabs__stylegan2-ada-pytorch` | github.com/NVlabs/stylegan2-ada-pytorch | `d72cc7d` | 2023-09-22 | NVIDIA Source Code License (non-commercial: research or evaluation only) | yes | **no** |
| `NVlabs__stylegan3` | github.com/NVlabs/stylegan3 | `c233a91` | 2023-04-26 | NVIDIA Source Code License (non-commercial: research or evaluation only) | yes | **no** |
| `mlcommons__inference_results_v5.1` (`summary_results.json` only) | github.com/mlcommons/inference_results_v5.1 | `5ea4f62` | 2026-01-16 | Apache-2.0 | yes | per file header |
| `Stability-AI__generative-models` (`scripts/`, `sgm/`, `configs/`) | github.com/Stability-AI/generative-models | `e8cd657` | 2025-12-16 | MIT (SDXL weights: CreativeML Open RAIL++-M) | yes | yes |
| `facebookresearch__detectron2` (`demo/`, `tools/`, `configs/`) | github.com/facebookresearch/detectron2 | `1e3e13b` | 2026-09-29 | Apache-2.0 | yes | yes |
| `open-mmlab__mmdetection` (`demo/`, `tools/`, RetinaNet / YOLOX configs) | github.com/open-mmlab/mmdetection | `cfd5d3a` | 2024-02-05 | Apache-2.0 | yes | yes |
| `MIC-DKFZ__nnUNet` (`nnunetv2/inference/`) | github.com/MIC-DKFZ/nnUNet | `bbf1222` | 2026-10-16 | Apache-2.0 | yes | yes |
| `Project-MONAI__tutorials` (`3d_segmentation/`) | github.com/Project-MONAI/tutorials | `f33710c` | 2026-10-15 | Apache-2.0 | yes | yes |
| `vllm-project__vllm` (`benchmarks/`, `examples/basic/offline_inference/`) | github.com/vllm-project/vllm | `e4a676c` | 2026-10-20 | Apache-2.0 | yes | yes |
| `sgl-project__sglang` (`python/sglang/benchmark/`, `examples/runtime/engine/`, `benchmark/gsm8k/`) | github.com/sgl-project/sglang | `f8fd41c` | 2026-10-20 | Apache-2.0 | yes | yes |

Notes:
- transformers removed `examples/` from main on 2026-10-13 (`14d7637051`,
  "Remove examples"); the checkout is its parent, the last state with them.
- `mlcommons/inference_results_v5.0` has no licence file; v6.0 (Apache-2.0)
  taken instead.
- `inference_results_v5.1`: only the summary table, for the single-accelerator
  results v6.0 lacks (Stable Diffusion XL, RetinaNet, 3D-UNet KiTS19).
- Inference sources added 2026-10-20 as tree-side partners of the MLPerf
  inference tasks. Not taken: `ultralytics/ultralytics` (AGPL-3.0, the YOLO
  task's run-time dependency) and `Comfy-Org/ComfyUI` (GPL-3.0).
- GAN sources added 2026-10-20 (the stand's GAN class had one family, DeepView
  dcgan). `pytorch/examples` dcgan not taken: DeepView's dcgan derives from it
  (same family).

### Exceptions inside the trees

| Path | Licence | stand | training |
|---|---|---|---|
| `mlcommons__training/retired_benchmarks/gpt3/megatron-lm/tasks/orqa/unsupervised/{qa_utils,tokenizers}.py` | CC-BY-NC 4.0 (taken from facebookresearch/DPR) | yes (non-commercial) | **no** |
| `mlcommons__training/retired_benchmarks/stable_diffusion/` | CreativeML Open RAIL-M (use-based restrictions) | yes | check before use |
| `mlcommons__training/retired_benchmarks/gpt3/megatron-lm/` | BSD-3 + Apache-2.0 (Megatron-LM) | yes | yes |
| `CentML__DeepView.Predict/experiments/{dcgan,inception,resnet}/` | BSD-3 | yes | yes |
| `CentML__DeepView.Predict/experiments/{gnmt/seq2seq,transformer}/` | MIT | yes | yes |
| `rosinality__stylegan2-pytorch/op/` and the model details of `model.py` | NVIDIA Source Code License (from NVlabs/stylegan2; `LICENSE-NVIDIA`); `lpips/` BSD, FID code Apache-2.0 | yes | **no** for the repository (training scripts import `op/`) |
| `mlcommons__*/retired_benchmarks/**/rnnt/**/text/`, `retinanet/ssd/`, `gnmt/pytorch/`, minigo UI | MIT / BSD | yes | yes |

Not covered: licences of the models and datasets the scripts load (each
Hugging Face model and dataset has its own; some MLPerf datasets are gated).
These are checked per task when a task is built.
