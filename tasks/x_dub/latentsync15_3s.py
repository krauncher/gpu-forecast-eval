"""LatentSync 1.5 lip-sync of a 3-second, 25 fps clip, 50 DDIM steps, one A100
(X-Dub paper, inference-time comparison, Table 9).

Neutral form of the task: a plain script, runnable on any machine with a GPU
from the root of a LatentSync checkout (`python <path>/latentsync15_3s.py`);
the checkpoints by their public ids. KWARGS are the call arguments. The
expected forecast and its sources are in latentsync15_3s.json; the form a
service takes is in variants/<service>/x_dub/latentsync15_3s.py.

Source (the measured workload):
- arXiv 2512.25066v2 (24 Mar 2026), "From Inpainting to Editing: Unlocking
  Robust Mask-Free Visual Dubbing via Generative Bootstrapping", Appendix E,
  Table 9: "Inference time comparison on a single A100 GPU. All diffusion
  models use 50 steps. The task is to process a 3-second, 25 fps video."
  LatentSync: Diffusion (UNet), ~816M parameters, ~30s.
- Not stated there: the LatentSync version, resolution, precision, DeepCache,
  the input clip, what the time includes.

Code (github.com/bytedance/LatentSync, commit a229c39, 2025-06-20, Apache-2.0;
paths relative to the repository): this file does what scripts/inference.py
main() (lines 27-104, config load :118) does, with the arguments of inference.sh except the
ones below.
- Version 1.5: the code is the same for 1.5 and 1.6, the version is the
  checkpoint plus `resolution` of the U-Net config (docs/changelog_v1.6.md:5);
  configs/unet/stage2.yaml has resolution 256 (line 14), stage2_512.yaml 512.
  1.5 chosen because its work matches ~30 s: the U-Net call (CFG batch 2,
  16 frames) counted on meta tensors from the two configs is 8.10 TFLOP at
  256 and 35.25 TFLOP at 512 (1267 M parameters both); 75 frames = 4.69
  chunks of 16, x 50 steps: 1 899 TFLOP at 256 (63 TFLOP/s in 30 s, 20 % of
  the A100's dense fp16 312), 8 263 TFLOP at 512 (275 TFLOP/s, 88 %, not
  plausible without DeepCache). Hypothesis, not checked: 1.6 with DeepCache
  (cache_interval 3) would also fit.
- inference_steps 50 (Table 9; inference.sh: 20); guidance_scale 1.5
  (inference.sh:6); DeepCache off (scripts/inference.py:115 flag, off by
  default; the paper does not state it); seed 1247 (scripts/inference.py:114).
- dtype fp16 on cards of compute capability > 7 (scripts/inference.py:34-35).
- The clip: assets/demo1_video.mp4 (1080x1920, 25 fps) cut to 3 s and
  centre-cropped to a 512x512 face-centred square, assets/demo1_audio.wav cut
  to 3 s; the paper's clips are not published (its own data: face-centred
  512x512, 25 fps, Appendix D). The audio length sets the frames: 75.

Differences from the source, none of which changes the measured work: the
checkpoints by their Hugging Face id instead of a checkpoints/ download
script; the clip prepared by ffmpeg in the task.
"""

KWARGS = {"inference_steps": 50, "guidance_scale": 1.5, "seconds": 3, "side": 512, "seed": 1247}


def lipsync_latentsync15(inference_steps: int = 50, guidance_scale: float = 1.5, seconds: int = 3,
                         side: int = 512, seed: int = 1247):
    # requires: git clone https://github.com/bytedance/LatentSync && git checkout a229c39,
    # pip install -r requirements.txt, ffmpeg; run from the repository root
    import os
    import subprocess
    import time

    import torch
    from accelerate.utils import set_seed
    from diffusers import AutoencoderKL, DDIMScheduler
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.whisper.audio2feature import Audio2Feature

    for f in ("latentsync_unet.pt", "whisper/tiny.pt"):
        hf_hub_download("ByteDance/LatentSync-1.5", f, revision="32a20d29aead0498e3e885e90dbbe8027da1b61b",
                        local_dir="checkpoints")
    os.makedirs("temp", exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "assets/demo1_video.mp4", "-t", str(seconds),
                    "-vf", f"crop=1080:1080:0:420,scale={side}:{side}", "-an", "temp/clip.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "assets/demo1_audio.wav", "-t", str(seconds),
                    "temp/clip.wav"], check=True)

    t0 = time.time()
    config = OmegaConf.load("configs/unet/stage2.yaml")
    is_fp16_supported = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] > 7
    dtype = torch.float16 if is_fp16_supported else torch.float32
    scheduler = DDIMScheduler.from_pretrained("configs")
    audio_encoder = Audio2Feature(model_path="checkpoints/whisper/tiny.pt", device="cuda",
                                  num_frames=config.data.num_frames,
                                  audio_feat_length=config.data.audio_feat_length)
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0
    unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(config.model),
                                                   "checkpoints/latentsync_unet.pt", device="cpu")
    unet = unet.to(dtype=dtype)
    pipeline = LipsyncPipeline(vae=vae, audio_encoder=audio_encoder, unet=unet, scheduler=scheduler).to("cuda")
    set_seed(seed)
    t1 = time.time()
    pipeline(video_path="temp/clip.mp4", audio_path="temp/clip.wav", video_out_path="temp/out.mp4",
             num_frames=config.data.num_frames, num_inference_steps=inference_steps,
             guidance_scale=guidance_scale, weight_dtype=dtype, width=config.data.resolution,
             height=config.data.resolution, mask_image_path=config.data.mask_image_path, temp_dir="temp")
    t2 = time.time()
    return {"load_sec": round(t1 - t0, 1), "lipsync_sec": round(t2 - t1, 1)}


if __name__ == "__main__":
    print(lipsync_latentsync15(**KWARGS))
