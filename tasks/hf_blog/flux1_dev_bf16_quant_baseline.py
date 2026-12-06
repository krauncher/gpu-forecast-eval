"""FLUX.1-dev text-to-image, bfloat16, diffusers FluxPipeline, 1024x1024, 50 steps,
guidance 3.5, T5 sequence 512, batch 1, one image (Hugging Face blog "Exploring
Quantization Backends in Diffusers", the BF16 baseline row).

Neutral form of the task: a plain script, runnable on any machine with a GPU
(`python tasks/hf_blog/flux1_dev_bf16_quant_baseline.py`); the model by its public
id. KWARGS are the call arguments. The expected forecast and its sources are in
flux1_dev_bf16_quant_baseline.json; the form a service takes is in
variants/<service>/hf_blog/flux1_dev_bf16_quant_baseline.py.

Source (the measured workload):
- huggingface.co/blog/diffusers-quantization (published 2025-05-21), benchmark table
  "Precision | Memory after loading | Peak memory | Inference time": "| BF16 | ~31.447 GB
  | 36.166 GB | 12 seconds |"; "All benchmarks performed on 1x NVIDIA H100 80GB GPU".
- The BF16 row's code is not shown. The only load-and-run code on the page (the
  bitsandbytes 4-bit example) loads FluxPipeline with torch_dtype=torch.bfloat16,
  pipe.to("cuda"), calls it with height 1024, width 1024, guidance_scale 3.5,
  num_inference_steps 50, max_sequence_length 512, generator=torch.manual_seed(0), and
  prints torch.cuda.max_memory_reserved() / 1024**3 as "GB". Assumed: the table's rows
  share these settings and that measurement (the page compares backends on them).

Differences from the source: the prompt is not reproduced (the 4-bit example's
prompt; T5 pads every prompt to max_sequence_length, so the work does not depend
on it); the image is not saved.
"""

KWARGS = {"height": 1024, "width": 1024, "num_inference_steps": 50, "guidance_scale": 3.5,
          "max_sequence_length": 512}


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


if __name__ == "__main__":
    print(generate_flux1_dev(**KWARGS))
