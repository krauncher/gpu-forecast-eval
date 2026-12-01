"""Wav2Lip lip-sync of a 3-second, 25 fps clip, one A100 (X-Dub paper,
inference-time comparison, Table 9).

Neutral form of the task: a plain script, runnable on any machine with a GPU
from the root of a Wav2Lip checkout (`python <path>/wav2lip_3s.py`); the
checkpoints by public ids. KWARGS are the call arguments. The expected
forecast and its sources are in wav2lip_3s.json; the form a service takes is
in variants/<service>/x_dub/wav2lip_3s.py.

Source (the measured workload):
- arXiv 2512.25066v2 (24 Mar 2026), "From Inpainting to Editing: Unlocking
  Robust Mask-Free Visual Dubbing via Generative Bootstrapping", Appendix E,
  Table 9: "Inference time comparison on a single A100 GPU. ... The task is to
  process a 3-second, 25 fps video." Wav2Lip: GAN, ~36M parameters, ~1s.
- Not stated there: the checkpoint (wav2lip / wav2lip_gan: the same network,
  models/wav2lip.py), the input clip, what the time includes.

Code (github.com/Rudrabha/Wav2Lip, commit bac9a81, 2025-06-22; licence:
personal / research / non-commercial use only, README.md:308-310): the body
below is inference.py with its default arguments, the argparse values as
locals; sections copied are headed by their lines, verbatim except the
  progress bars (tqdm) and prints, left out.
- img_size 96 (inference.py:54), face_det_batch_size 16 (:31-32),
  wav2lip_batch_size 128 (:33), resize_factor 1 (:35), pads [0, 10, 0, 0]
  (:28-29), smoothing on (nosmooth False, :50-51), crop / box / rotate off;
  mel_step_size 16 (:156); fp32 (the code sets no dtype).
- Face detector S3FD (face_detection/detection/sfd/sfd_detector.py:12, the
  weights of face-alignment) run on every frame.
- The clip: the LatentSync demo assets (github.com/bytedance/LatentSync
  a229c39, assets/demo1_video.mp4 1080x1920 25 fps and demo1_audio.wav), cut to
  3 s and centre-cropped to a 512x512 face-centred square, as for
  x_dub/latentsync15_3s; the paper's clips are not published. 75 mel chunks,
  75 frames.

Differences from the source, none of which changes the measured work: the
checkpoints from a public Hugging Face mirror of the README's Google Drive
files (camenduru/Wav2Lip); the clip prepared by ffmpeg in the task; the
result video written to temp/ as inference.py does, the final ffmpeg mux kept.
"""

KWARGS = {"seconds": 3, "side": 512, "face_det_batch_size": 16, "wav2lip_batch_size": 128}


def lipsync_wav2lip(seconds: int = 3, side: int = 512, face_det_batch_size: int = 16,
                    wav2lip_batch_size: int = 128):
    # requires: git clone https://github.com/Rudrabha/Wav2Lip && git checkout bac9a81,
    # pip install -r requirements.txt, ffmpeg; run from the repository root
    import os
    import platform
    import shutil
    import subprocess
    import time
    import urllib.request

    import cv2
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download

    import audio
    import face_detection
    from models import Wav2Lip

    rev = "bfcd9263d1ccb60ab724f074e7c1b3555f6cb162"
    checkpoint_path = hf_hub_download("camenduru/Wav2Lip", "checkpoints/wav2lip_gan.pth", revision=rev)
    s3fd = hf_hub_download("camenduru/Wav2Lip", "checkpoints/s3fd-619a316812.pth", revision=rev)
    shutil.copy(s3fd, "face_detection/detection/sfd/s3fd.pth")
    os.makedirs("temp", exist_ok=True)
    base = "https://raw.githubusercontent.com/bytedance/LatentSync/a229c39/assets/"
    for f in ("demo1_video.mp4", "demo1_audio.wav"):
        urllib.request.urlretrieve(base + f, "temp/" + f)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "temp/demo1_video.mp4", "-t", str(seconds),
                    "-vf", f"crop=1080:1080:0:420,scale={side}:{side}", "-an", "temp/clip.mp4"], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "temp/demo1_audio.wav", "-t", str(seconds),
                    "temp/clip.wav"], check=True)
    face_path, audio_path, outfile = "temp/clip.mp4", "temp/clip.wav", "temp/result_voice.mp4"
    img_size, pads, nosmooth, static = 96, [0, 10, 0, 0], False, False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    t0 = time.time()

    # --- inference.py:59-66 ---
    def get_smoothened_boxes(boxes, T):
        for i in range(len(boxes)):
            if i + T > len(boxes):
                window = boxes[len(boxes) - T:]
            else:
                window = boxes[i : i + T]
            boxes[i] = np.mean(window, axis=0)
        return boxes

    # --- inference.py:68-106 (args.* as locals) ---
    def face_detect(images):
        detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D,
                                                flip_input=False, device=device)
        batch_size = face_det_batch_size
        while 1:
            predictions = []
            try:
                for i in range(0, len(images), batch_size):
                    predictions.extend(detector.get_detections_for_batch(np.array(images[i:i + batch_size])))
            except RuntimeError:
                if batch_size == 1:
                    raise RuntimeError('Image too big to run face detection on GPU. Please use the --resize_factor argument')
                batch_size //= 2
                continue
            break
        results = []
        pady1, pady2, padx1, padx2 = pads
        for rect, image in zip(predictions, images):
            if rect is None:
                raise ValueError('Face not detected! Ensure the video contains a face in all the frames.')
            y1 = max(0, rect[1] - pady1)
            y2 = min(image.shape[0], rect[3] + pady2)
            x1 = max(0, rect[0] - padx1)
            x2 = min(image.shape[1], rect[2] + padx2)
            results.append([x1, y1, x2, y2])
        boxes = np.array(results)
        if not nosmooth: boxes = get_smoothened_boxes(boxes, T=5)
        results = [[image[y1: y2, x1:x2], (y1, y2, x1, x2)] for image, (x1, y1, x2, y2) in zip(images, boxes)]
        del detector
        return results

    # --- inference.py:108-154 (box off, args.* as locals) ---
    def datagen(frames, mels):
        img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []
        face_det_results = face_detect(frames) if not static else face_detect([frames[0]])
        for i, m in enumerate(mels):
            idx = 0 if static else i % len(frames)
            frame_to_save = frames[idx].copy()
            face, coords = face_det_results[idx].copy()
            face = cv2.resize(face, (img_size, img_size))
            img_batch.append(face)
            mel_batch.append(m)
            frame_batch.append(frame_to_save)
            coords_batch.append(coords)
            if len(img_batch) >= wav2lip_batch_size:
                img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)
                img_masked = img_batch.copy()
                img_masked[:, img_size//2:] = 0
                img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
                mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])
                yield img_batch, mel_batch, frame_batch, coords_batch
                img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []
        if len(img_batch) > 0:
            img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)
            img_masked = img_batch.copy()
            img_masked[:, img_size//2:] = 0
            img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
            mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])
            yield img_batch, mel_batch, frame_batch, coords_batch

    mel_step_size = 16

    # --- inference.py:160-179 (_load folded in) ---
    def load_model(path):
        model = Wav2Lip()
        checkpoint = torch.load(path) if device == 'cuda' else torch.load(path, map_location=lambda storage, loc: storage)
        s = checkpoint["state_dict"]
        new_s = {}
        for k, v in s.items():
            new_s[k.replace('module.', '')] = v
        model.load_state_dict(new_s)
        model = model.to(device)
        return model.eval()

    # --- inference.py:181-277 (main; image input, resize / rotate / crop off) ---
    video_stream = cv2.VideoCapture(face_path)
    fps = video_stream.get(cv2.CAP_PROP_FPS)
    full_frames = []
    while 1:
        still_reading, frame = video_stream.read()
        if not still_reading:
            video_stream.release()
            break
        full_frames.append(frame)
    wav = audio.load_wav(audio_path, 16000)
    mel = audio.melspectrogram(wav)
    mel_chunks = []
    mel_idx_multiplier = 80./fps
    i = 0
    while 1:
        start_idx = int(i * mel_idx_multiplier)
        if start_idx + mel_step_size > len(mel[0]):
            mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
            break
        mel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])
        i += 1
    full_frames = full_frames[:len(mel_chunks)]
    gen = datagen(full_frames.copy(), mel_chunks)
    for i, (img_batch, mel_batch, frames, coords) in enumerate(gen):
        if i == 0:
            model = load_model(checkpoint_path)
            frame_h, frame_w = full_frames[0].shape[:-1]
            out = cv2.VideoWriter('temp/result.avi', cv2.VideoWriter_fourcc(*'DIVX'), fps, (frame_w, frame_h))
        img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
        mel_batch = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)
        with torch.no_grad():
            pred = model(mel_batch, img_batch)
        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.
        for p, f, c in zip(pred, frames, coords):
            y1, y2, x1, x2 = c
            p = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
            f[y1:y2, x1:x2] = p
            out.write(f)
    out.release()
    command = 'ffmpeg -y -i {} -i {} -strict -2 -q:v 1 {}'.format(audio_path, 'temp/result.avi', outfile)
    subprocess.call(command, shell=platform.system() != 'Windows')
    return {"frames": len(mel_chunks), "lipsync_sec": round(time.time() - t0, 1)}


if __name__ == "__main__":
    print(lipsync_wav2lip(**KWARGS))
