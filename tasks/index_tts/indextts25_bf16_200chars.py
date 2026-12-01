"""IndexTTS-2.5 voice cloning, bf16, one English text of 200 characters, one RTX 4090
(index-tts README, "Inference Speed", "2.5 bf16" column, "200 chars" row).

Neutral form of the task: a plain script, runnable on any machine with a GPU from the
root of an index-tts checkout (`python <path>/indextts25_bf16_200chars.py`); the checkpoints by their public
ids. KWARGS are the call arguments. The expected forecast and its sources are in
indextts25_bf16_200chars.json; the form a service takes is in variants/<service>/index_tts/indextts25_bf16_200chars.py.

Source (the measured workload): github.com/index-tts/index-tts README.md, section
"Inference Speed" (added in commit 56eead7, 2026-08-11): "RTF (wall-clock time /
generated audio duration, lower is faster) on an NVIDIA RTX 4090, kv_cache=True";
row "200 chars", column "2.5 bf16": 0.1997. Not stated there: the texts (only their
length; the repository's test cases are mostly Chinese, so the language is unknown), the
voice prompt, runs and warm-up, versions.

Code (index-tts at 56eead7, paths relative to the repository):
- IndexTTS2 of indextts/infer_v2_5.py with use_bf16=True (README "Python API",
  "IndexTTS2.5"); kv_cache=True is how the GPT is built (infer_v2_5.py:156);
- tts.infer(spk_audio_prompt="examples/voice_01.wav", text=..., lang="EN", output_path=...)
  as the README's voice cloning example; the RTF is what infer() prints
  ((end - start) / wav_length, infer_v2_5.py:875);
- checkpoints: IndexTeam/IndexTTS-2.5 into checkpoints/ (README "hf download"); the
  auxiliary models (w2v-bert-2.0, BigVGAN, CAM++) fetched by the package on first use.
Differences from the source: the text is written for this task to the published length
(English, lang EN); the voice prompt is the README's example. One warm-up call before
the measured one (the source does not state its warm-up).
"""

KWARGS = {"text": "Our quarterly results were stronger than we expected, and the board approved new hiring in every region. We will share the details with every team next week, so please hold your questions until April."}


def synth_indextts25(text: str = "Our quarterly results were stronger than we expected, and the board approved new hiring in every region. We will share the details with every team next week, so please hold your questions until April."):
    # requires: git clone https://github.com/index-tts/index-tts && git checkout 56eead7,
    # uv sync (or pip install -e .), hf download IndexTeam/IndexTTS-2.5 --local-dir=checkpoints;
    # run from the repository root
    import time

    import torch
    from indextts.infer_v2_5 import IndexTTS2
    from indextts.utils.examples_downloader import ensure_examples_available

    ensure_examples_available()
    tts = IndexTTS2(cfg_path="checkpoints/config.yaml", model_dir="checkpoints", use_bf16=True)
    tts.infer(spk_audio_prompt="examples/voice_01.wav", text=text, lang="EN", output_path="warm.wav")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tts.infer(spk_audio_prompt="examples/voice_01.wav", text=text, lang="EN", output_path="gen.wav")
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    import soundfile as sf
    audio = sf.info("gen.wav").duration
    return {"gpu": torch.cuda.get_device_name(0), "chars": len(text), "sec": round(sec, 3),
            "audio_sec": round(audio, 2), "rtf": round(sec / audio, 4),
            "peak_vram_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}


if __name__ == "__main__":
    print(synth_indextts25(**KWARGS))
