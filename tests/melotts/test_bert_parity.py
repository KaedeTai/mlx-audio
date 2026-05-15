"""Parity test: MLX Chinese BERT vs PyTorch hfl/chinese-roberta-wwm-ext-large.

We compare the 3rd-to-last hidden state (which is what PT MeloTTS uses, via
`hidden_states[-3:-2]`) for the same input text. Tolerance is set wide
because 24-layer 1024-dim transformers accumulate fp32 reduction-order drift
between PT and MLX; downstream MeloTTS aggregates these features via Conv1d
to 192 dim before summing with token/tone embeddings, so per-element drift
of ~1e-2 is benign.

Usage:
    python tests/melotts/test_bert_parity.py /path/to/MeloTTS-Chinese-MLX
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from mlx_audio.tts.models.melotts.bert import BertConfig, BertModel


def main(model_path: str) -> int:
    model_path = Path(model_path)

    with open(model_path / "chinese_bert_config.json") as f:
        meta = json.load(f)
    print(f"Meta: {meta}")

    cfg = BertConfig(
        vocab_size=meta["vocab_size"],
        hidden_size=meta["hidden_size"],
        num_hidden_layers=meta["num_hidden_layers"],
        num_attention_heads=meta["num_attention_heads"],
        intermediate_size=meta["intermediate_size"],
        max_position_embeddings=meta["max_position_embeddings"],
        type_vocab_size=meta["type_vocab_size"],
        layer_norm_eps=meta.get("layer_norm_eps", 1e-12),
    )
    mlx_bert = BertModel(cfg)
    weights = dict(np.load(str(model_path / "chinese_bert_weights.npz")))
    weights = {k: mx.array(v) for k, v in weights.items()}
    weights = mlx_bert.sanitize(weights)
    mlx_bert.load_weights(list(weights.items()))

    pt_bert = AutoModel.from_pretrained(meta["model_id"]).eval()
    tok = AutoTokenizer.from_pretrained(meta["model_id"])

    texts = [
        "你好",
        "今天天氣很好",
        "麻煩你拿一份報告給我，謝謝。",
        "我要去買飲料，等一下回來。",
    ]

    overall_max = 0.0
    for text in texts:
        inputs = tok(text, return_tensors="pt")
        with torch.no_grad():
            out = pt_bert(**inputs, output_hidden_states=True)
        pt_feat = out.hidden_states[-3][0].numpy()

        np_inputs = tok(text, return_tensors="np")
        mlx_feat = mlx_bert.extract_features(
            mx.array(np_inputs["input_ids"]),
            token_type_ids=mx.array(
                np_inputs.get("token_type_ids", [[0] * np_inputs["input_ids"].shape[1]])
            ),
            attention_mask=mx.array(np_inputs["attention_mask"]),
        )
        mx.eval(mlx_feat)
        mlx_feat = np.asarray(mlx_feat)[0]

        assert pt_feat.shape == mlx_feat.shape
        diff = np.abs(pt_feat - mlx_feat)
        max_d = float(diff.max())
        mean_d = float(diff.mean())
        overall_max = max(overall_max, max_d)
        print(
            f"{text!r:35s}  shape={pt_feat.shape}  "
            f"max|Δ|={max_d:.2e}  mean|Δ|={mean_d:.2e}"
        )

    print(f"\nOverall max abs diff: {overall_max:.3e}")
    if overall_max > 5e-2:
        print(f"FAIL: max diff {overall_max:.3e} exceeds 5e-2 tolerance")
        return 1
    print("PASS (within expected numerical drift for 24-layer 1024-dim BERT)")
    return 0


if __name__ == "__main__":
    default = str(Path.home() / "tts/models/MeloTTS-Chinese-MLX")
    path = sys.argv[1] if len(sys.argv) > 1 else default
    sys.exit(main(path))
