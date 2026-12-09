import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

from pilot_test import ROOT, MODEL, OUT, PROMPT, VIDEO, replace_decoders

SAVE = OUT / "hidden_states"
MODALITIES = ("audio", "video")

def load_pairs():
    # Mantengo anche le risposte errate o non numeriche; escludo solo i problemi tecnici.
    df = pd.read_csv(OUT / "predictions.csv")
    df = df[df["error"].isna() & df["modality"].isin(MODALITIES)]
    pairs = df.pivot(index="event_id", columns="modality", values="path").dropna()
    labels = df.groupby("event_id")["numerosity"].agg(["first", "nunique"])
    if not labels.loc[pairs.index, "nunique"].eq(1).all():
        raise ValueError("Numerosità discordanti tra audio e video.")
    pairs["numerosity"] = labels.loc[pairs.index, "first"].astype(int)
    return pairs.reset_index().rename(columns={"audio": "audio_path", "video": "video_path"})

@torch.inference_mode()
def extract(model, processor, path: Path, modality: str):
    media = {"type": modality, modality: str(path)}
    if modality == "video":
        media.update(VIDEO)

    messages = [{"role": "user", "content": [media, {"type": "text", "text": PROMPT}]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=True, enable_thinking=False,
    ).to(device=model.device, dtype=model.dtype)

    # Il primo step di generate contiene il prefill, prima della risposta del modello.
    output = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                            return_dict_in_generate=True, output_hidden_states=True)
    if not output.hidden_states or not output.hidden_states[0]:
        raise RuntimeError("Il modello non ha restituito le hidden states del prefill.")

    states = output.hidden_states[0]
    n_tokens = inputs.input_ids.shape[1]
    if any(h.ndim != 3 or h.shape[:2] != (1, n_tokens) for h in states):
        raise RuntimeError("Shape inattesa delle hidden states del prefill.")

    # Un vettore per layer, nella stessa posizione funzionale per audio e video.
    vectors = torch.stack([h[0, -1] for h in states]).float().cpu().numpy()
    if not np.isfinite(vectors).all():
        raise ValueError(f"Attivazioni non finite: {path}")
    return vectors, n_tokens

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA non disponibile.")
    pairs = load_pairs()
    if pairs.empty:
        raise ValueError("Nessuna coppia audio-video valutabile.")
    SAVE.mkdir(parents=True, exist_ok=True)

    # Verifico che le impostazioni del prefill coincidano con il pilota.
    config = json.loads((OUT / "config.json").read_text())
    for key, value in {"model": MODEL.name, "prompt": PROMPT, "video": VIDEO,
                       "dtype": "bfloat16", "enable_thinking": False}.items():
        if config.get(key) != value:
            raise ValueError(f"Configurazione diversa dal pilota: {key}")

    processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    replace_decoders(processor)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, device_map={"": 0},
    ).eval()
    
    representations = {m: [] for m in MODALITIES}
    lengths = {m: [] for m in MODALITIES}
    print(f"Coppie da elaborare: {len(pairs)}")
    for row in tqdm(pairs.itertuples(index=False), total=len(pairs), desc="Hidden states", unit="pair"):
        for modality in MODALITIES:
            path = ROOT / getattr(row, f"{modality}_path")
            vectors, n_tokens = extract(model, processor, path, modality)
            if representations[modality] and vectors.shape != representations[modality][0].shape:
                raise ValueError(f"Shape incoerente: {path}")
            representations[modality].append(vectors)
            lengths[modality].append(n_tokens)
            
    # Gli array hanno lo stesso ordine delle righe di metadata.csv.
    arrays = {m: np.stack(representations[m]) for m in MODALITIES}
    if arrays["audio"].shape != arrays["video"].shape:
        raise ValueError("Shape audio e video differenti.")
    for modality in MODALITIES:
        np.save(SAVE / f"{modality}.npy", arrays[modality])
        pairs[f"{modality}_tokens"] = lengths[modality]
        print(f"{modality}: {arrays[modality].shape}")
    pairs.to_csv(SAVE / "metadata.csv", index=False)
    (SAVE / "config.json").write_text(json.dumps({
        "pilot_config": config, "max_new_tokens": 1,
        "position": "last prefill token", "storage_dtype": "float32",
        "shape": list(arrays["audio"].shape),
    }, indent=2))
    print(f"Risultati salvati in {SAVE}")



if __name__ == "__main__":
    main()