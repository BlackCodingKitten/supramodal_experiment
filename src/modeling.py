from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from importlib.metadata import version

from config import MAX_NEW_TOKENS, PROMPT, VIDEO_PARAMS, ModelSpec


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def model_input_device(model: Any) -> torch.device:
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cpu")


def get_actual_model_dtype(model: Any, fallback: torch.dtype) -> torch.dtype:
    for param in model.parameters():
        if param.device.type != "meta" and param.is_floating_point():
            return param.dtype
    return fallback


def get_runtime_metadata(model: Any, spec: ModelSpec, fallback_dtype: torch.dtype) -> dict[str, Any]:
    actual_dtype = get_actual_model_dtype(model, fallback_dtype)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    num_layers = getattr(text_cfg, "num_hidden_layers", None)
    hidden_size = getattr(text_cfg, "hidden_size", None)
    num_experts = getattr(text_cfg, "num_local_experts", getattr(text_cfg, "num_experts", None))
    experts_per_tok = getattr(text_cfg, "num_experts_per_tok", getattr(text_cfg, "top_k", None))

    active_params_est = total_params
    if num_experts and experts_per_tok and num_experts > 0:
        ratio = float(experts_per_tok) / float(num_experts)
        active_params_est = None  # non stimabile senza il conteggio effettivo dei parametri per expert
    elif spec.is_moe:
        active_params_est = None

    return {
        "model_key": spec.key,
        "model_folder": spec.path.name,
        "family": spec.family,
        "architecture": spec.architecture,
        "encoder_type": spec.encoder_type,
        "is_moe": bool(spec.is_moe or (num_experts is not None and num_experts > 1)),
        "declared_total_params_b": spec.total_params_b,
        "declared_active_params_b": spec.active_params_b,
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "active_parameters_est": int(active_params_est) if active_params_est is not None else None,
        "num_experts": int(num_experts) if num_experts is not None else None,
        "num_experts_per_tok": int(experts_per_tok) if experts_per_tok is not None else None,
        "num_hidden_layers": int(num_layers) if num_layers is not None else None,
        "hidden_size": int(hidden_size) if hidden_size is not None else None,
        "actual_dtype": str(actual_dtype).replace("torch.", ""),
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(model_input_device(model)),
        "torch_version": str(torch.__version__),
        "transformers_version": version("transformers"),
    }


def decode_audio_sf(path: str | Path) -> tuple[np.ndarray, int]:
    samples, sr = sf.read(path, dtype="float32", always_2d=True)
    return samples.mean(axis=1), int(sr)


def decode_video_pyav(path: str | Path, params: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    import av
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
    import av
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
    from transformers import AutoModelForImageTextToText, AutoProcessor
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

    actual_dtype = get_actual_model_dtype(model, dtype)
    return model, processor, model_input_device(model), actual_dtype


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


def inspect_sequence_positions(
    processor: Any,
    inputs: Any,
    prompt: str = PROMPT,
) -> dict[str, int | None]:
    """Identifica le posizioni effettive nella sequenza di prefill senza fallback arbitrari."""
    input_ids = inputs.input_ids[0].detach().cpu().tolist()
    prefill_seq_len = len(input_ids)
    tokenizer = getattr(processor, "tokenizer", processor)
    text_prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))

    media_token_ids: set[int] = set()
    for obj in (processor, tokenizer):
        for attr in ("audio_token_id", "video_token_id", "image_token_id", "media_token_id"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val >= 0:
                media_token_ids.add(val)

    added_vocab = getattr(tokenizer, "get_added_vocab", lambda: {})()
    for tok_str, tok_id in added_vocab.items():
        low = tok_str.lower()
        is_media_pad = any(k in low for k in ("audio", "video", "image", "media")) and "pad" in low
        is_media_tag = any(
            k in low for k in ("<|audio", "<|video", "<|image", "<start_of_audio>", "<start_of_image>")
        )
        if is_media_pad or is_media_tag:
            media_token_ids.add(int(tok_id))

    media_positions = [i for i, tid in enumerate(input_ids) if tid in media_token_ids]
    if media_positions:
        media_start_idx: int | None = int(min(media_positions))
        media_end_idx: int | None = int(max(media_positions))
        media_tokens_count: int | None = int(len(media_positions))
        post_media_prompt_idx: int | None = (
            int(media_end_idx + 1) if (media_end_idx + 1) < prefill_seq_len else None
        )
    else:
        media_start_idx = None
        media_end_idx = None
        media_tokens_count = None
        post_media_prompt_idx = None

    return {
        "prefill_seq_len": int(prefill_seq_len),
        "text_prompt_tokens": int(text_prompt_tokens),
        "media_tokens_count": media_tokens_count,
        "media_start_idx": media_start_idx,
        "media_end_idx": media_end_idx,
        "post_media_prompt_idx": post_media_prompt_idx,
        "last_prefill_idx": int(prefill_seq_len - 1),
    }


def find_decoder_layers(model: nn.Module, expected_blocks: int) -> nn.ModuleList:
    candidates = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, nn.ModuleList) and len(mod) == expected_blocks
    ]
    if len(candidates) == 1:
        return candidates[0][1]
    for name, mod in candidates:
        if "language" in name or "model.layers" in name:
            return mod
    raise RuntimeError(
        f"Impossibile identificare univocamente i {expected_blocks} blocchi decoder; "
        f"trovati: {[n for n, _ in candidates]}"
    )


@torch.inference_mode()
def verify_hook_hidden_state_alignment(
    model: Any,
    inputs: Any,
    decoder_layers: nn.ModuleList,
    atol: float = 1e-2,
) -> dict[str, Any]:
    """Verifica numericamente che output_hidden_states[l] coincida con l'output del blocco l-1."""
    hooked: dict[int, torch.Tensor] = {}
    handles = []

    for idx, block in enumerate(decoder_layers):
        def make_hook(b_idx: int):
            def hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                if isinstance(h, torch.Tensor) and h.ndim == 3 and h.shape[1] > 1:
                    hooked[b_idx] = h[0, -1].detach().float().cpu()
            return hook
        handles.append(block.register_forward_hook(make_hook(idx)))

    try:
        out = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            return_dict_in_generate=True,
            output_hidden_states=True,
        )
    finally:
        for h in handles:
            h.remove()

    states = out.hidden_states[0]
    n_blocks = len(decoder_layers)
    if len(states) != n_blocks + 1:
        raise RuntimeError(
            f"Numero stati ({len(states)}) != numero blocchi decoder + 1 ({n_blocks + 1})."
        )

    seq_match = int(states[0].shape[1]) == int(inputs.input_ids.shape[1])
    max_diffs_intermediate: list[float] = []
    for b_idx in range(n_blocks - 1):
        hs_vec = states[b_idx + 1][0, -1].detach().float().cpu()
        hk_vec = hooked[b_idx]
        max_diffs_intermediate.append(float(torch.max(torch.abs(hs_vec - hk_vec)).item()))

    final_diff = float(
        torch.max(torch.abs(states[n_blocks][0, -1].detach().float().cpu() - hooked[n_blocks - 1])).item()
    )
    max_inter_diff = max(max_diffs_intermediate) if max_diffs_intermediate else 0.0

    return {
        "n_states": len(states),
        "n_decoder_blocks": n_blocks,
        "input_len_equals_hidden_len": seq_match,
        "max_abs_diff_intermediate_blocks": max_inter_diff,
        "final_block_norm_diff": final_diff,
        "intermediate_aligned": bool(max_inter_diff <= atol),
    }


@torch.inference_mode()
def extract_moe_router_stats(model: Any, inputs: Any) -> dict[str, Any] | None:
    """Registra statistiche di routing MoE (entropia normalizzata e top-1) se accessibili."""
    router_records: dict[str, list[float]] = {}
    handles = []

    for name, module in model.named_modules():
        low = name.lower()
        if (low.endswith(".gate") or low.endswith(".router")) and isinstance(module, nn.Module):
            def make_hook(layer_name: str):
                def hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    logits = out[0] if isinstance(out, tuple) else out
                    if isinstance(logits, torch.Tensor) and logits.ndim >= 2 and logits.shape[-1] > 1:
                        probs = torch.softmax(logits.detach().float(), dim=-1)
                        n_exp = probs.shape[-1]
                        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1) / np.log(n_exp)
                        top1 = probs.max(dim=-1).values
                        router_records.setdefault(layer_name, []).append(float(ent.mean().cpu().item()))
                        router_records.setdefault(f"{layer_name}__top1", []).append(float(top1.mean().cpu().item()))
                return hook
            handles.append(module.register_forward_hook(make_hook(name)))

    if not handles:
        return None

    try:
        model(**inputs, use_cache=False)
    except Exception:
        return None
    finally:
        for h in handles:
            h.remove()

    if not router_records:
        return None

    entropy_layers = {k: float(np.mean(v)) for k, v in router_records.items() if not k.endswith("__top1")}
    top1_layers = {k.replace("__top1", ""): float(np.mean(v)) for k, v in router_records.items() if k.endswith("__top1")}
    return {
        "n_routed_layers": len(entropy_layers),
        "mean_normalized_entropy": float(np.mean(list(entropy_layers.values()))) if entropy_layers else None,
        "mean_top1_prob": float(np.mean(list(top1_layers.values()))) if top1_layers else None,
        "per_layer_entropy": entropy_layers,
    }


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


def require_causal_alignment(model, processor, spec, device, dtype, layers, row, root):
    """Fail closed: test both modalities in actual model before using intermediate-state directions."""
    diagnostics = {}
    for m in ("audio", "video"):
        inputs = prepare_inputs(processor, root / row[f"{m}_path"], m, spec, device, dtype)
        d = verify_hook_hidden_state_alignment(model, inputs, layers)
        if not d["intermediate_aligned"]:
            raise RuntimeError(f"Hook non allineati per {m}: {d}")
        diagnostics[m] = d
    return diagnostics
