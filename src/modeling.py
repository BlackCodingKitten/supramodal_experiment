from importlib import import_module
from pathlib import Path
from typing import Any

import av
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from config import MAX_NEW_TOKENS, PROMPT, VIDEO_PARAMS, ModelSpec


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def model_input_device(model: Any) -> torch.device:
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cpu")


def decode_audio_sf(path: str | Path) -> tuple[np.ndarray, int]:
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    return samples.mean(axis=1), int(sr)


def decode_video_pyav(path: str | Path, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 0.0)
        if fps <= 0:
            raise ValueError(f"FPS non valido per il video: {path}")
        total = stream.frames or sum(1 for _ in container.decode(video=0))
        if total <= 0:
            raise ValueError(f"Nessun frame decodificabile: {path}")

    target_fps = float(params.get("fps", 8.0))
    max_frames = int(params.get("max_frames", 256))
    duration = total / fps
    count = int(np.clip(round(duration * target_fps), 1, min(total, max_frames)))
    indices = np.linspace(0, total - 1, count, dtype=int).tolist()
    selected = set(indices)
    frames: dict[int, np.ndarray] = {}

    with av.open(str(path)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in selected:
                frames[i] = frame.to_ndarray(format="rgb24")
            if i == indices[-1]:
                break

    stacked = np.stack([frames[i] for i in indices])
    meta = {
        "total_num_frames": total,
        "fps": fps,
        "frames_indices": indices,
        "duration": duration,
        "width": stacked.shape[2],
        "height": stacked.shape[1],
        "video_backend": "pyav",
    }
    return stacked, meta


def _patch_wemm_decoders(processor: Any) -> None:
    module = import_module(type(processor).__module__)
    media = import_module(f"{module.__package__}.wemm_media")

    def decode_audio(path: str | Path) -> Any:
        return media.decode_audio(decode_audio_sf(path))

    def decode_video(path: str | Path, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.guessed_rate or 0.0)
            if fps <= 0:
                raise ValueError(f"FPS non valido per il video: {path}")
            total = stream.frames or sum(1 for _ in container.decode(video=0))

        count = media.video_frame_count(total, fps, kwargs)
        indices = np.linspace(0, total - 1, count, dtype=int).tolist()
        selected = set(indices)
        frames: dict[int, np.ndarray] = {}

        with av.open(str(path)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i in selected:
                    frames[i] = frame.to_ndarray(format="rgb24")
                if i == indices[-1]:
                    break

        stacked = np.stack([frames[i] for i in indices])
        return stacked, {
            "total_num_frames": total,
            "fps": fps,
            "frames_indices": indices,
            "duration": total / fps,
            "width": stacked.shape[2],
            "height": stacked.shape[1],
            "video_backend": "pyav",
        }

    module.decode_audio = decode_audio
    module.decode_video = decode_video


def load_model_and_processor(spec: ModelSpec) -> tuple[Any, Any, torch.device, torch.dtype]:
    if not spec.path.exists():
        raise FileNotFoundError(f"Cartella modello non trovata: {spec.path}")

    has_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if has_cuda else torch.float32

    processor = AutoProcessor.from_pretrained(
        spec.path, trust_remote_code=spec.trust_remote_code, local_files_only=True
    )
    if spec.family == "wemm":
        _patch_wemm_decoders(processor)

    model = AutoModelForImageTextToText.from_pretrained(
        spec.path,
        trust_remote_code=spec.trust_remote_code,
        local_files_only=True,
        dtype=dtype,
        device_map="auto" if has_cuda else "cpu",
    ).eval()

    return model, processor, model_input_device(model), dtype


def prepare_inputs(
    processor: Any,
    path: Path,
    modality: str,
    spec: ModelSpec,
    device: torch.device,
    dtype: torch.dtype,
    prompt: str = PROMPT,
    video_params: dict[str, Any] = VIDEO_PARAMS,
) -> Any:
    if spec.family == "wemm":
        media: dict[str, Any] = {"type": modality, modality: str(path)}
        if modality == "video":
            media.update(video_params)
        messages = [{"role": "user", "content": [media, {"type": "text", "text": prompt}]}]
        chat_kwargs: dict[str, Any] = {}
        if spec.enable_thinking is not None:
            chat_kwargs["enable_thinking"] = spec.enable_thinking
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            **chat_kwargs,
        )
    else:
        messages = [{"role": "user", "content": [{"type": modality}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if modality == "audio":
            wav, sr = decode_audio_sf(path)
            inputs = processor(text=[text], audio=[wav], sampling_rate=sr, return_tensors="pt")
        else:
            frames, _ = decode_video_pyav(path, video_params)
            inputs = processor(text=[text], videos=[list(frames)], return_tensors="pt")

    return inputs.to(device=device, dtype=dtype)


@torch.inference_mode()
def generate_response(
    model: Any,
    processor: Any,
    path: Path,
    modality: str,
    spec: ModelSpec,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> str:
    inputs = prepare_inputs(processor, path, modality, spec, device, dtype)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen_ids = output[0, inputs.input_ids.shape[1]:]
    return processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()