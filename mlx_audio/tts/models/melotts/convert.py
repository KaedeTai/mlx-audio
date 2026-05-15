"""Convert MeloTTS-English PyTorch weights to MLX format."""

import argparse
import json
import re
from pathlib import Path

import numpy as np


def merge_weight_norm(weight_g, weight_v):
    """Merge weight_norm decomposition: weight = g * v / ||v||."""
    norm = np.sqrt(
        (weight_v**2).sum(axis=tuple(range(1, weight_v.ndim)), keepdims=True)
    )
    return weight_g * weight_v / (norm + 1e-8)


def is_conv_transpose_key(key):
    """Check if a weight key belongs to a ConvTranspose1d layer."""
    return bool(re.search(r"dec\.ups\.\d+\.weight", key))


def convert_melotts(
    output_dir: str,
    model_repo: str = "myshell-ai/MeloTTS-English",
    include_english_bert: bool = True,
    include_chinese_bert: bool = False,
    english_bert_model: str = "bert-base-uncased",
    chinese_bert_model: str = "hfl/chinese-roberta-wwm-ext-large",
):
    import torch
    from huggingface_hub import hf_hub_download

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {model_repo} checkpoint...")
    ckpt_path = hf_hub_download(model_repo, "checkpoint.pth")
    config_path = hf_hub_download(model_repo, "config.json")

    with open(config_path) as f:
        config = json.load(f)

    mlx_config = {
        "model_type": "melotts",
        **config["data"],
        **config["model"],
        "num_tones": config["num_tones"],
        "num_languages": config["num_languages"],
        "n_vocab": len(config["symbols"]),
        "symbols": config["symbols"],
    }

    with open(output_path / "config.json", "w") as f:
        json.dump(mlx_config, f, indent=2)
    print(f"Saved config.json ({len(config['symbols'])} symbols)")

    print("Loading PyTorch checkpoint...")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    weights = state["model"]

    sanitized = {}
    skip_prefixes = ("net_dur_disc", "net_d")

    for key in sorted(weights.keys()):
        if any(key.startswith(p) for p in skip_prefixes):
            continue

        value = weights[key].numpy()
        new_key = key

        new_key = new_key.replace("flow.flows.", "flow_layers.")

        if new_key.endswith(".weight_g"):
            continue

        if new_key.endswith(".weight_v"):
            base_key = key[: -len(".weight_v")]
            g_key = base_key + ".weight_g"
            if g_key in weights:
                wg = weights[g_key].numpy()
                wv = value
                merged = merge_weight_norm(wg, wv)
                new_base = new_key[: -len(".weight_v")]
                sanitized[new_base + ".weight"] = merged
            else:
                sanitized[new_key] = value
            continue

        if new_key.endswith(".gamma"):
            new_key = new_key[:-6] + ".weight"
        elif new_key.endswith(".beta"):
            new_key = new_key[:-5] + ".bias"

        sanitized[new_key] = value

    remapped = {}
    for key, value in sanitized.items():
        if value.ndim == 3 and key.endswith(".weight"):
            if is_conv_transpose_key(key):
                new_val = np.transpose(value, (1, 2, 0))
                new_key = key.replace(".weight", ".conv_t.weight")
                remapped[new_key] = new_val
            else:
                new_val = np.transpose(value, (0, 2, 1))
                new_key = key.replace(".weight", ".conv.weight")
                remapped[new_key] = new_val
        elif value.ndim == 1 and key.endswith(".bias"):
            weight_key = key[:-5] + ".weight"
            if weight_key in sanitized and sanitized[weight_key].ndim == 3:
                if is_conv_transpose_key(weight_key):
                    new_key = key.replace(".bias", ".conv_t.bias")
                else:
                    new_key = key.replace(".bias", ".conv.bias")
                remapped[new_key] = value
            else:
                remapped[key] = value
        else:
            remapped[key] = value
    sanitized = remapped

    from safetensors.numpy import save_file as save_safetensors

    save_safetensors(sanitized, str(output_path / "model.safetensors"))
    print(f"Saved {len(sanitized)} weight tensors to model.safetensors")

    if include_english_bert:
        print(f"\nConverting English BERT ({english_bert_model})...")
        convert_bert(
            output_path,
            model_id=english_bert_model,
            output_filename="bert_weights.npz",
            save_config_as=None,
        )

    if include_chinese_bert:
        print(f"\nConverting Chinese BERT ({chinese_bert_model})...")
        convert_bert(
            output_path,
            model_id=chinese_bert_model,
            output_filename="chinese_bert_weights.npz",
            save_config_as="chinese_bert_config.json",
        )

    print(f"\nDone! Model saved to {output_path}")
    print(f"To use: mlx_audio.tts.utils.load('{output_path}')")


def _bert_remap_key(k: str) -> str:
    """PT BERT/RoBERTa state_dict key -> MLX MeloTTS BERT key."""
    # AutoModelForMaskedLM wraps the encoder under `bert.`; strip if present.
    if k.startswith("bert."):
        k = k[len("bert.") :]
    # AutoModel from a RoBERTa-named checkpoint that's actually BERT-arch
    # may have `roberta.` prefix. Same treatment.
    if k.startswith("roberta."):
        k = k[len("roberta.") :]
    k = k.replace(".layer.", ".layers.")
    k = k.replace(".self.key.", ".key_proj.")
    k = k.replace(".self.query.", ".query_proj.")
    k = k.replace(".self.value.", ".value_proj.")
    k = k.replace(".attention.output.dense.", ".attention.out_proj.")
    k = k.replace(".attention.output.LayerNorm.", ".ln1.")
    k = k.replace(".output.LayerNorm.", ".ln2.")
    k = k.replace(".intermediate.dense.", ".linear1.")
    k = k.replace(".output.dense.", ".linear2.")
    k = k.replace("embeddings.LayerNorm.", "embeddings.norm.")
    k = k.replace("pooler.dense.", "pooler.")
    return k


def convert_bert(
    output_path: Path,
    model_id: str = "bert-base-uncased",
    output_filename: str = "bert_weights.npz",
    save_config_as: str | None = None,
):
    """Convert a BERT/RoBERTa encoder to MLX format.

    `save_config_as` (if given) writes a small JSON with the BertConfig fields
    needed for MLX-side construction (used for the 1024-dim Chinese BERT).
    """
    from transformers import AutoConfig, AutoModel

    print(f"Loading {model_id}...")
    bert = AutoModel.from_pretrained(model_id)
    state = bert.state_dict()

    bert_weights = {}
    for key, value in state.items():
        if "position_ids" in key:
            continue
        new_key = _bert_remap_key(key)
        bert_weights[new_key] = value.numpy()

    np.savez(str(output_path / output_filename), **bert_weights)
    print(
        f"Saved {len(bert_weights)} BERT weight tensors to {output_filename}"
    )

    if save_config_as is not None:
        cfg = AutoConfig.from_pretrained(model_id)
        meta = {
            "model_id": model_id,
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "intermediate_size": cfg.intermediate_size,
            "max_position_embeddings": cfg.max_position_embeddings,
            "type_vocab_size": cfg.type_vocab_size,
            "layer_norm_eps": getattr(cfg, "layer_norm_eps", 1e-12),
        }
        with open(output_path / save_config_as, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved BERT config to {save_config_as}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert MeloTTS to MLX")
    parser.add_argument(
        "--model",
        type=str,
        default="myshell-ai/MeloTTS-English",
        help="HuggingFace repo ID (e.g. myshell-ai/MeloTTS-Chinese)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="mlx-melotts",
        help="Output directory for MLX weights",
    )
    parser.add_argument(
        "--english-bert",
        type=str,
        default="bert-base-uncased",
        help="HF repo for the 768-dim BERT (used for English/JA bert slot).",
    )
    parser.add_argument(
        "--chinese-bert",
        type=str,
        default="hfl/chinese-roberta-wwm-ext-large",
        help="HF repo for the 1024-dim Chinese BERT.",
    )
    parser.add_argument(
        "--skip-english-bert",
        action="store_true",
        help="Don't convert the 768-dim English BERT (bert_weights.npz).",
    )
    parser.add_argument(
        "--with-chinese-bert",
        action="store_true",
        help="Also convert the 1024-dim Chinese BERT (chinese_bert_weights.npz).",
    )
    args = parser.parse_args()

    # Sensible defaults: if the MeloTTS repo is Chinese-flavored, include the
    # Chinese BERT automatically.
    include_zh = args.with_chinese_bert or (
        "Chinese" in args.model or "ZH" in args.model.upper()
    )

    convert_melotts(
        args.output_dir,
        model_repo=args.model,
        include_english_bert=not args.skip_english_bert,
        include_chinese_bert=include_zh,
        english_bert_model=args.english_bert,
        chinese_bert_model=args.chinese_bert,
    )
