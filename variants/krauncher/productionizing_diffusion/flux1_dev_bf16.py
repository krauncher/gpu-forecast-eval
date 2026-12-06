"""Krauncher variant of tasks/productionizing_diffusion/flux1_dev_bf16.py (the neutral
form, with the source and the reduction it documents); the expected forecast
and its sources are in tasks/productionizing_diffusion/flux1_dev_bf16.json.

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

KWARGS = dict(height=1024, width=1024, num_inference_steps=28, guidance_scale=4.0)


def generate_flux1_dev(height: int = 1024, width: int = 1024, num_inference_steps: int = 28,
                       guidance_scale: float = 4.0):
    import time

    import torch
    from diffusers import FluxPipeline

    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
    pipe.to("cuda")
    prompt = "A cat holding a sign that says 'Hello, World'"
    torch.cuda.synchronize()
    t0 = time.time()
    image = pipe(prompt, height=height, width=width, num_inference_steps=num_inference_steps,
                 guidance_scale=guidance_scale).images[0]
    torch.cuda.synchronize()
    return {"size": list(image.size), "generate_sec": round(time.time() - t0, 3)}



FUNC = generate_flux1_dev
