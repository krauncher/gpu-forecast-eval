"""Krauncher variant of tasks/cosyvoice_trtllm/cosyvoice2_hf_offline_bs1.py (the neutral
form, with the source and the reduction it documents); the expected forecast and its
sources are in tasks/cosyvoice_trtllm/cosyvoice2_hf_offline_bs1.json.

The task function is the neutral one; the differences: the repository comes as a
registered data source (its GitHub archive at the pinned commit, unpacked into /tmp), the
models and the flow estimator's ONNX through the data bridge into /data (CosyVoice2-0.5B
copied to a writable directory: Token2Wav writes its TensorRT engines there), the dataset
into the Hugging Face cache. pip: FlashCosyVoice (branch trt at 4947a72), s3tokenizer,
onnxruntime, tensorrt, unpinned. FUNC is the task, OPTIONS the arguments of its
@client.task decorator, KWARGS the arguments of the call. Not run on a worker.
"""

OPTIONS = dict(
    timeout=5400,
    data="cosyvoice-cc19918",
    data_urls=[
        "hf://models/yuekai/cosyvoice2_llm",
        "hf://models/FunAudioLLM/CosyVoice2-0.5B",
        "https://huggingface.co/yuekai/cosyvoice2_flow_onnx/resolve/139ca63c236bec3a4f1ae6ceb92bb35394b308f2/flow.decoder.estimator.fp32.dynamic_batch.onnx",
        "hf://datasets/yuekai/seed_tts_cosy2#layout=cache",
    ],
    pip=["git+https://github.com/yuekaizhang/FlashCosyVoice@4947a72d8c7f1259d96f46230cd9a0047fe89e1b",
         "s3tokenizer", "onnxruntime", "tensorrt"],
    stream_stderr=True,
)

# Data source the task reads (OPTIONS["data"]), registered on the account when missing.
DATA_SOURCES = [
    dict(name="cosyvoice-cc19918", urls=["https://github.com/FunAudioLLM/CosyVoice/archive/cc1991870bdf3b57f80e64507cc071c8d14350da.tar.gz"], size_gb=0.1),
]

KWARGS = dict(rounds=3)


def cosyvoice2_offline(rounds: int = 3):
    # the repository from its archive in /data (the registered data source), unpacked once;
    # the task runs from runtime/triton_trtllm, as the neutral form
    import os as _os, shutil as _shutil, sys as _sys, tarfile as _tarfile
    _root = "/tmp/cosyvoice-cc19918"
    if not _os.path.isdir(_root):
        with _tarfile.open("/data/cc1991870bdf3b57f80e64507cc071c8d14350da.tar.gz") as _t:
            _t.extractall("/tmp")
        _os.rename("/tmp/CosyVoice-cc1991870bdf3b57f80e64507cc071c8d14350da", _root)
    _os.chdir(_os.path.join(_root, "runtime", "triton_trtllm"))
    _sys.path.insert(0, _os.getcwd())
    import os
    import time

    import torch
    import torchaudio
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from token2wav import CosyVoice2_Token2Wav

    llm_dir = "/data/yuekai__cosyvoice2_llm"
    # Token2Wav writes its TensorRT engines into the model directory: a writable copy
    t2w_dir = "./CosyVoice2-0.5B"
    if not os.path.isdir(t2w_dir):
        _shutil.copytree("/data/FunAudioLLM__CosyVoice2-0.5B", t2w_dir)
        _shutil.copy("/data/flow.decoder.estimator.fp32.dynamic_batch.onnx", t2w_dir)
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



FUNC = cosyvoice2_offline
