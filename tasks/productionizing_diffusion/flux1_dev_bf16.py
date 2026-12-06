"""FLUX.1-dev text-to-image, bfloat16, diffusers FluxPipeline, 1024x1024, 28 steps,
guidance 4.0, batch 1, one image (Aryan V S, "Optimizing diffusion for
production-ready speeds - I", the baseline).

Neutral form of the task: a plain script, runnable on any machine with a GPU
(`python tasks/productionizing_diffusion/flux1_dev_bf16.py`); the model by its
public id. KWARGS are the call arguments. The expected forecast and its sources
are in flux1_dev_bf16.json; the form a service takes is in
variants/<service>/productionizing_diffusion/flux1_dev_bf16.py.

Source (the measured workload):
- a-r-r-o-w.github.io/blog/3_blossom/00001_productionizing_diffusion-1 (dated
  2025-12-29, written July 2025; repository github.com/a-r-r-o-w/productionizing-diffusion),
  section "Establishing a baseline": "This takes `15.815` seconds on an A100 80GB and
  `6.936` seconds on an H100 with my environment setup."
- Code of the baseline (as in the post): FluxPipeline.from_pretrained(
  "black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16), pipe.to("cuda"); prompt
  "A cat holding a sign that says 'Hello, World'"; two warm-up calls of 2 steps;
  the timed call pipe(prompt, height=1024, width=1024, num_inference_steps=28,
  guidance_scale=4.0).images[0] between two CUDA events; no attention backend set.
  Environment: torch 2.6, CUDA 12.4 or 12.8; diffusers version not stated.

Differences from the source, none of which changes the measured work: the
warm-up calls are left out (they precede the timed call and are not part of the
published time); the image is not saved; the call is timed with time.time()
around synchronized CUDA work instead of CUDA events.
"""

KWARGS = {"height": 1024, "width": 1024, "num_inference_steps": 28, "guidance_scale": 4.0}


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


if __name__ == "__main__":
    print(generate_flux1_dev(**KWARGS))
