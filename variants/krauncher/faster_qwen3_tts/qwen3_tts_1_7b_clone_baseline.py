"""Krauncher variant of tasks/faster_qwen3_tts/qwen3_tts_1_7b_clone_baseline.py (the
neutral form, with the source and the reduction it documents); the expected forecast
and its sources are in tasks/faster_qwen3_tts/qwen3_tts_1_7b_clone_baseline.json.

The task function is the neutral one; the differences: the model comes through the data
bridge into the Hugging Face cache (hf:// with layout=cache) and the voice prompt as a
data URL into /data, instead of downloads in the task. pip: qwen-tts, unpinned (its 0.1.1
pins transformers==4.57.3). FUNC is the task, OPTIONS the arguments of its @client.task
decorator, KWARGS the arguments of the call. Not run on a worker.
"""

OPTIONS = dict(
    timeout=1800,
    data_urls=[
        "https://raw.githubusercontent.com/andimarafioti/faster-qwen3-tts/7e94b8d6755c0994afc811fe48b52afea8558d0b/ref_audio.wav",
        "hf://models/Qwen/Qwen3-TTS-12Hz-1.7B-Base#layout=cache",
    ],
    pip=["qwen-tts"],
    stream_stderr=True,
)

# max_new_tokens: the text's length in frames (12.5 a second), not the source's guard of 512
# (see the neutral task's docstring)
KWARGS = dict(num_utterances=3, max_new_tokens=126)


def qwen3_tts_clone(num_utterances: int = 3, max_new_tokens: int = 126):
    import time

    import torch
    from qwen_tts import Qwen3TTSModel

    text = ("Ladies and gentlemen, I have just been informed that this speech is being generated faster "
            "than I can speak it. The robots have officially won. Please remain calm.")
    ref_text = ("I'm confused why some people have super short timelines, yet at the same time are bullish "
                "on scaling up reinforcement learning atop LLMs.")
    ref_audio = "/data/ref_audio.wav"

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


FUNC = qwen3_tts_clone
