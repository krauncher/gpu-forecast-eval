"""Krauncher variant of tasks/x_dub/latentsync15_3s.py (the neutral form, with the
source and the reduction it documents); the expected forecast and its sources
are in tasks/x_dub/latentsync15_3s.json.

The task function is the neutral one; the difference: the repository it runs
from comes as a registered data source (its GitHub archive at the pinned
commit, unpacked into /tmp) instead of a checkout, and the task changes into
its root. pip lists the repository's requirements.txt without torch, torchvision, diffusers, transformers, accelerate, huggingface-hub, numpy, opencv-python and gradio (worker image or not needed for inference). FUNC is the task, OPTIONS the arguments of its @client.task
decorator, KWARGS the arguments of the call. Not run on a worker.
"""

from krauncher import DataManifest

# The clip the task renders, for the analyzer: KWARGS seconds at the 25 fps the
# pipeline runs at (LipsyncPipeline video_fps). Sent to the analyzer only.
CLIP = DataManifest(1, role="input", name="demo1 clip", lengths={"video_seconds": 3, "video_fps": 25})

OPTIONS = dict(
    data_manifest=CLIP,
    timeout=3600,
    data="latentsync-a229c39",
    data_urls=['hf://models/ByteDance/LatentSync-1.5', 'hf://models/stabilityai/sd-vae-ft-mse'],
    pip=['omegaconf==2.3.0', 'einops==0.7.0', 'decord==0.6.0', 'mediapipe==0.10.11', 'python_speech_features==0.6', 'librosa==0.10.1', 'scenedetect==0.6.1', 'ffmpeg-python==0.2.0', 'imageio==2.31.1', 'imageio-ffmpeg==0.5.1', 'lpips==0.1.4', 'face-alignment==1.4.1', 'kornia==0.8.0', 'insightface==0.7.3', 'onnxruntime-gpu==1.21.0', 'DeepCache==0.1.1'],
    stream_stderr=True,
)

# Data source the task reads (OPTIONS["data"]), registered on the account when missing.
DATA_SOURCES = [
    dict(name="latentsync-a229c39", urls=["https://github.com/bytedance/LatentSync/archive/a229c3948406bc2cf6eaf4873e662e70c6a04746.tar.gz"], size_gb=0.1),
]

KWARGS = dict(inference_steps=50, guidance_scale=1.5, seconds=3, side=512, seed=1247)


def lipsync_latentsync15(inference_steps: int = 50, guidance_scale: float = 1.5, seconds: int = 3,
                         side: int = 512, seed: int = 1247):
    # the repository from its archive in /data (the registered data source), unpacked once;
    # the task runs from its root, as the neutral form
    import os as _os, sys as _sys, tarfile as _tarfile
    _root = "/tmp/latentsync-a229c39"
    if not _os.path.isdir(_root):
        with _tarfile.open("/data/a229c3948406bc2cf6eaf4873e662e70c6a04746.tar.gz") as _t:
            _t.extractall("/tmp")
        _os.rename("/tmp/LatentSync-a229c3948406bc2cf6eaf4873e662e70c6a04746", _root)
    _os.chdir(_root)
    _sys.path.insert(0, _root)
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



FUNC = lipsync_latentsync15
