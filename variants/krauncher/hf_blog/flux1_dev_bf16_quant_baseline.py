"""Krauncher variant of tasks/hf_blog/flux1_dev_bf16_quant_baseline.py (the neutral
form, with the source and the reduction it documents); the expected forecast
and its sources are in tasks/hf_blog/flux1_dev_bf16_quant_baseline.json.

The task function is the neutral one, unchanged. FUNC is the task, OPTIONS
the arguments of its @client.task decorator, KWARGS the arguments of the
call.
"""

OPTIONS = dict(
    timeout=1800,
    data_urls=['hf://models/black-forest-labs/FLUX.1-dev'],
    pip=['diffusers', 'transformers', 'accelerate', 'sentencepiece', 'protobuf'],
    stream_stderr=True,
)

KWARGS = dict(height=1024, width=1024, num_inference_steps=50, guidance_scale=3.5, max_sequence_length=512)


def generate_flux1_dev(height: int = 1024, width: int = 1024, num_inference_steps: int = 50,
                       guidance_scale: float = 3.5, max_sequence_length: int = 512):
    import time

    import torch
    from diffusers import FluxPipeline

    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    prompt = "A photo of a lighthouse at dawn"
    torch.cuda.synchronize()
    t0 = time.time()
    image = pipe(prompt, height=height, width=width, guidance_scale=guidance_scale,
                 num_inference_steps=num_inference_steps, max_sequence_length=max_sequence_length,
                 generator=torch.manual_seed(0)).images[0]
    torch.cuda.synchronize()
    return {"size": list(image.size), "generate_sec": round(time.time() - t0, 3),
            "max_memory_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3)}



FUNC = generate_flux1_dev
