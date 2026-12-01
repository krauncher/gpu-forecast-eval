"""Krauncher variant of tasks/index_tts/indextts25_bf16_200chars.py (the neutral form, with the source
and the reduction it documents); the expected forecast and its sources are in
tasks/index_tts/indextts25_bf16_200chars.json.

The task function is the neutral one; the differences: the repository comes as a
registered data source (its GitHub archive at the pinned commit, unpacked into /tmp), the
checkpoints through the data bridge into /data, linked as checkpoints/. pip: the
repository's pyproject dependencies the inference needs, unpinned (its pins: torch 2.8.*,
transformers 4.52.1, tokenizers 0.21.0; keras, tensorboard, matplotlib, opencv and pandas left
out: training and plotting). FUNC is the task, OPTIONS the
arguments of its @client.task decorator, KWARGS the arguments of the call. Not run on a worker.
"""

OPTIONS = dict(
    timeout=3600,
    data="index-tts-56eead7",
    data_urls=["hf://models/IndexTeam/IndexTTS-2.5"],
    pip=["cn2an", "descript-audiotools", "einops", "ffmpeg-python", "fugashi", "unidic-lite", "g2p-en", "jieba", "json5", "librosa", "modelscope", "munch", "omegaconf", "sentencepiece", "textstat", "WeTextProcessing"],
    stream_stderr=True,
)

# Data source the task reads (OPTIONS["data"]), registered on the account when missing.
DATA_SOURCES = [
    dict(name="index-tts-56eead7", urls=["https://github.com/index-tts/index-tts/archive/56eead7eb0888ecac6abbf9d777c27f798a2c730.tar.gz"], size_gb=0.1),
]

KWARGS = dict(text="Our quarterly results were stronger than we expected, and the board approved new hiring in every region. We will share the details with every team next week, so please hold your questions until April.")


def synth_indextts25(text: str = "Our quarterly results were stronger than we expected, and the board approved new hiring in every region. We will share the details with every team next week, so please hold your questions until April."):
    # the repository from its archive in /data (the registered data source), unpacked once;
    # the checkpoints from /data/IndexTeam__IndexTTS-2.5 linked as checkpoints/; run from its root
    import os as _os, sys as _sys, tarfile as _tarfile
    _root = "/tmp/index-tts-56eead7"
    if not _os.path.isdir(_root):
        with _tarfile.open("/data/56eead7eb0888ecac6abbf9d777c27f798a2c730.tar.gz") as _t:
            _t.extractall("/tmp")
        _os.rename("/tmp/index-tts-56eead7eb0888ecac6abbf9d777c27f798a2c730", _root)
        _os.symlink("/data/IndexTeam__IndexTTS-2.5", _os.path.join(_root, "checkpoints"))
    _os.chdir(_root)
    _sys.path.insert(0, _root)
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



FUNC = synth_indextts25
