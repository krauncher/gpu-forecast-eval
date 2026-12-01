"""CosyVoice2-0.5B zero-shot synthesis of 26 prompt / text pairs, offline, the LLM on
Hugging Face transformers at batch 1, Token2Wav with a TensorRT flow estimator, one L20
(CosyVoice runtime/triton_trtllm README, "Offline Inference Mode: Hugginface LLM V.S.
TensorRT-LLM", row HF / 1).

Neutral form of the task: a plain script, runnable on any machine with a GPU from
runtime/triton_trtllm of a CosyVoice checkout (`python <path>/cosyvoice2_hf_offline_bs1.py`);
models and data by their public ids. KWARGS are the call arguments. The expected forecast
and its sources are in cosyvoice2_hf_offline_bs1.json; the form a service takes is in
variants/<service>/cosyvoice_trtllm/cosyvoice2_hf_offline_bs1.py.

Source (the measured workload): github.com/FunAudioLLM/CosyVoice, commit cc19918
(2025-09-08, "add cosyvoice2 offline inference", Yuekai Zhang, NVIDIA),
runtime/triton_trtllm/README.md: "decoding on a single L20 GPU with 26 prompt
audio/target text pairs from the yuekai/seed_tts dataset (approximately 170 seconds of
audio)"; table "Offline Inference Mode: Hugginface LLM V.S. TensorRT-LLM", row
"HF | 1 | 39.26 | 44.31 | 0.2494" (llm_time_seconds, total_time_seconds, RTF). The
command: run.sh stage 6 (bash run.sh 6 6) with backend=hf, batch size 1,
token2wav_batch_size 1, dataset wenetspeech4tts (run.sh:116-139 at cc19918; the README:
"You can also switch to huggingface backend by setting backend=hf").

Code (offline_inference.py and token2wav.py at cc19918, runtime/triton_trtllm):
- the LLM yuekai/cosyvoice2_llm (Qwen2, run.sh:31) by AutoModelForCausalLM.from_pretrained
  without a dtype (offline_inference.py:301): fp32 under the transformers of the time;
  generate with sampling: max_new_tokens 2048, top_p 0.95, temperature 0.8, top_k 50,
  repetition_penalty 1.1 (offline_inference.py defaults and the hf branch);
- the prompt: the user turn prompt_text + target_text, the assistant turn the prompt's
  CosyVoice2 speech tokens as <|s_N|> (data_collator; the dataset carries
  prompt_audio_cosy2_tokens, so no speech tokenizer runs for the LLM);
- Token2Wav: CosyVoice2_Token2Wav(model_dir, enable_trt=True) of token2wav.py: the flow
  in fp16 (flow.half(), autocast fp16) with its decoder estimator a TensorRT fp16 engine
  built from flow.decoder.estimator.fp32.dynamic_batch.onnx (yuekai/cosyvoice2_flow_onnx),
  CAM++ a TensorRT fp32 engine, the speech tokenizer v2 (s3tokenizer) for the prompt,
  HiFT in fp32; modules from FlashCosyVoice, branch trt (README: "install FlashCosyVoice
  for token2wav batching");
- the dataset yuekai/seed_tts_cosy2, split wenetspeech4tts (26 rows,
  offline_inference.py:345-349); 3 rounds over it (offline_inference.py:363), each timed
  start to end (pipeline_time_seconds, the table's total_time_seconds); the log written
  after each round keeps the last.
Differences from the source, none of which changes the measured work: the LLM's fp32 stated
(transformers 5 loads the checkpoint's bf16 without it); CosyVoice2-0.5B from its Hugging
Face mirror FunAudioLLM/CosyVoice2-0.5B instead of ModelScope iic/CosyVoice2-0.5B; the
wav files not written; FlashCosyVoice trt at 4947a72 (the source does not pin it).
"""

KWARGS = {"rounds": 3}


def cosyvoice2_offline(rounds: int = 3):
    # requires: git clone https://github.com/FunAudioLLM/CosyVoice && git checkout cc19918,
    # pip install git+https://github.com/yuekaizhang/FlashCosyVoice@4947a72 s3tokenizer onnxruntime
    # tensorrt datasets; run from runtime/triton_trtllm
    import os
    import time
    import urllib.request

    import torch
    import torchaudio
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from token2wav import CosyVoice2_Token2Wav

    llm_dir = snapshot_download("yuekai/cosyvoice2_llm")
    t2w_dir = snapshot_download("FunAudioLLM/CosyVoice2-0.5B", local_dir="./CosyVoice2-0.5B")
    onnx = os.path.join(t2w_dir, "flow.decoder.estimator.fp32.dynamic_batch.onnx")
    if not os.path.exists(onnx):
        urllib.request.urlretrieve("https://huggingface.co/yuekai/cosyvoice2_flow_onnx/resolve/main/"
                                   "flow.decoder.estimator.fp32.dynamic_batch.onnx", onnx)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(llm_dir)
    model = AutoModelForCausalLM.from_pretrained(llm_dir, dtype=torch.float32).eval().to(device)
    token2wav_model = CosyVoice2_Token2Wav(model_dir=t2w_dir, enable_trt=True, device_id=0)
    dataset = load_dataset("yuekai/seed_tts_cosy2", split="wenetspeech4tts")

    results = []
    for _ in range(rounds):
        audio_samples, llm_sec = 0, 0.0
        start = time.time()
        for item in dataset:   # batch size 1
            full_text = item["prompt_text"] + item["target_text"]
            for p in ['"', '(', ')', '“', '”', '‘', '（', '）', "'"]:
                full_text = full_text.replace(p, "")
            ref = torch.from_numpy(item["prompt_audio"]["array"]).float().unsqueeze(0)
            if item["prompt_audio"]["sampling_rate"] != 16000:
                ref = torchaudio.transforms.Resample(item["prompt_audio"]["sampling_rate"], 16000)(ref)
            prompt_ids = "".join(f"<|s_{t}|>" for t in item["prompt_audio_cosy2_tokens"])
            chat = [{"role": "user", "content": full_text}, {"role": "assistant", "content": prompt_ids}]
            input_ids = tokenizer.apply_chat_template(chat, tokenize=True, return_tensors="pt",
                                                      continue_final_message=True)
            with torch.no_grad():
                t0 = time.time()
                out = model.generate(input_ids=input_ids.to(device), attention_mask=torch.ones_like(input_ids).to(device),
                                     max_new_tokens=2048, do_sample=True, top_p=0.95, temperature=0.8,
                                     repetition_penalty=1.1, top_k=50)
                torch.cuda.synchronize()
                llm_sec += time.time() - t0
                tokens = tokenizer.batch_decode(out[0][input_ids.shape[-1]:], skip_special_tokens=True)
                speech_ids = [int(t[4:-2]) for t in tokens if t.startswith("<|s_") and t.endswith("|>")]
                if not speech_ids:
                    continue
                wavs = token2wav_model([speech_ids], [ref.squeeze(0)], [16000])
                audio_samples += sum(len(w.squeeze()) for w in wavs)
        total = time.time() - start
        audio = audio_samples / 24000
        results.append({"total_sec": round(total, 2), "llm_sec": round(llm_sec, 2),
                         "audio_sec": round(audio, 1), "rtf": round(total / audio, 4)})
    return {"gpu": torch.cuda.get_device_name(0), "rounds": results,
            "peak_vram_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}


if __name__ == "__main__":
    print(cosyvoice2_offline(**KWARGS))
