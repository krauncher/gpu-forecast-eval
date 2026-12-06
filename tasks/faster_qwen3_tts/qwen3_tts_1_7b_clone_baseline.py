"""Qwen3-TTS-12Hz-1.7B-Base voice cloning with the stock qwen-tts package, bf16, one
English text, batch 1 (faster-qwen3-tts README / BLOG, "Baseline" column).

Neutral form of the task: a plain script, runnable on any machine with a GPU
(`python tasks/faster_qwen3_tts/qwen3_tts_1_7b_clone_baseline.py`); the model by its
public id, the voice prompt by a public URL. KWARGS are the call arguments. The
expected forecast and its sources are in qwen3_tts_1_7b_clone_baseline.json; the form
a service takes is in variants/<service>/faster_qwen3_tts/qwen3_tts_1_7b_clone_baseline.py.

Source (the measured workload): github.com/andimarafioti/faster-qwen3-tts, the
"Baseline RTF" column of the 1.7B tables (RTF = seconds of audio / wall seconds of one
generate_voice_clone call). Two published sets of the same script on the same cards:
- BLOG.md (tables of 2026-02-17, commit c62a7a4; qwen-tts from the community
  Qwen3-TTS-streaming fork, pyproject at that commit): RTX 4090 1.32, H100 80GB 0.59;
- README.md (commit 7e94b8d, 2026-02-25, "update RTX 4090 table"; H100 row 9070338,
  same day; qwen-tts>=0.1.1, the official package): RTX 4090 0.82, H100 80GB 0.439.

Code: benchmarks/baseline.py at 7e94b8d (MODEL_SIZE=1.7B), the throughput section
(lines 62-75) that the RTF comes from, with what precedes it:
- model Qwen/Qwen3-TTS-12Hz-1.7B-Base, device_map cuda:0, dtype bfloat16 (line 18);
- the voice clone prompt built once from the repository's ref_audio.wav and its
  ref_text (lines 12-13, 22);
- warm-up: 3 generate_voice_clone calls of max_new_tokens=20 (lines 25-28);
- measured: 3 generate_voice_clone calls of the text, max_new_tokens=512 (lines 64-71),
  each timed alone between cuda synchronizations; sampling on (the package's defaults).
Differences from the source, none of which changes the measured work: the TTFA section
(lines 30-60) is left out: it does not enter the RTF and differs between the two sets
(streaming first chunk with the fork, 5 full calls with the official package); the
prompt audio by its raw URL at commit 7e94b8d instead of the checkout's file.
One difference that changes the call: max_new_tokens 126 in place of the source's 512, the
length of the text (163 characters x 0.062 s x 12.5 frames/s), as the expected values take it
(Ilya, 2026-12-06). The source's cap of 512 ('~42s of audio') is a guard: its baseline.py notes
that the stock generate_voice_clone often never produces EOS, especially with 1.7B, and a run of
this task with 512 on an RTX 4090 generated 511 frames in all 6 calls (cas-client
other/qwen3_tts_1_7b_stand_check.py, 2026-12-06).
"""

# max_new_tokens: the text's length in frames (12.5 a second), not the source's guard of 512
KWARGS = {"num_utterances": 3, "max_new_tokens": 126}


def qwen3_tts_clone(num_utterances: int = 3, max_new_tokens: int = 126):
    # requires: pip install qwen-tts
    import time
    import urllib.request

    import torch
    from qwen_tts import Qwen3TTSModel

    text = ("Ladies and gentlemen, I have just been informed that this speech is being generated faster "
            "than I can speak it. The robots have officially won. Please remain calm.")
    ref_text = ("I'm confused why some people have super short timelines, yet at the same time are bullish "
                "on scaling up reinforcement learning atop LLMs.")
    ref_audio = "ref_audio.wav"
    urllib.request.urlretrieve("https://raw.githubusercontent.com/andimarafioti/faster-qwen3-tts/"
                               "7e94b8d6755c0994afc811fe48b52afea8558d0b/ref_audio.wav", ref_audio)

    model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0",
                                          dtype=torch.bfloat16)
    voice_clone_prompt = model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text)
    for _ in range(3):   # warm-up, as the source
        model.generate_voice_clone(text=text, voice_clone_prompt=voice_clone_prompt, max_new_tokens=20)
        torch.cuda.synchronize()

    runs = []
    for _ in range(num_utterances):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wav, sr = model.generate_voice_clone(text=text, voice_clone_prompt=voice_clone_prompt,
                                             max_new_tokens=max_new_tokens)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        audio = len(wav[0]) / sr
        runs.append({"audio_sec": round(audio, 2), "sec": round(elapsed, 3), "rtf": round(audio / elapsed, 3)})
    return {"gpu": torch.cuda.get_device_name(0), "runs": runs}


if __name__ == "__main__":
    print(qwen3_tts_clone(**KWARGS))
