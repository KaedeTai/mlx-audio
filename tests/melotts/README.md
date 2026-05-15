# MeloTTS Chinese port — parity tests

These two scripts validate the MLX MeloTTS Chinese path against the PyTorch
reference implementation. They are not part of the regular pytest suite (they
require PT MeloTTS + the 1.3 GB `hfl/chinese-roberta-wwm-ext-large` checkpoint)
but they document exactly how the port was verified.

## `test_zh_g2p_parity.py`

Asserts that the vendored `mlx_audio.tts.models.melotts.zh_g2p` produces the
same `(phones, tones, word2ph)` triples as the PT reference
`melo.text.chinese.g2p()` for nine pure-Chinese sentences (greetings, full-
width punctuation, tone-sandhi-triggering compounds, numbers normalized
through cn2an).

For inputs containing embedded ASCII (e.g. "你好，這是 MeloTTS 中文測試。") it
exercises the documented divergence: PT's `replace_punctuation` has a regex-
range bug that lets ASCII letters through and then crashes inside `_g2p`;
the MLX path strips ASCII cleanly at normalize time.

Run:

```bash
# Defaults assume MeloTTS-pytorch is cloned at ~/tts/mlx_explore/MeloTTS-pytorch
python tests/melotts/test_zh_g2p_parity.py
# Or:
MELO_PT_TEXT=/path/to/MeloTTS/melo/text python tests/melotts/test_zh_g2p_parity.py
```

Dependencies: `jieba`, `pypinyin`, `cn2an` (same as the vendored G2P).

## `test_bert_parity.py`

Compares the 3rd-to-last hidden state of the MLX `BertModel` (loaded from
`chinese_bert_weights.npz` + `chinese_bert_config.json`) against the PyTorch
`AutoModel.from_pretrained("hfl/chinese-roberta-wwm-ext-large")` reference,
for four short Chinese sentences.

Tolerance is set at `max|Δ| ≤ 5e-2`. Expected behavior: actual max ≈ 1.8e-2,
mean ≈ 1e-3. This is consistent with the 12-layer 768-dim English BERT that
shows max ≈ 5e-2 / mean ≈ 2e-3 under the same comparison — drift accumulates
through transformer layers in fp32 because PT and MLX reduce in slightly
different orders. Downstream MeloTTS reduces the BERT features through a
192-dim Conv1d and sums them with token/tone embeddings, so this level of
per-element drift does not affect audio.

Run:

```bash
# Pass the path to a converted MLX MeloTTS-Chinese directory
python tests/melotts/test_bert_parity.py ~/tts/models/MeloTTS-Chinese-MLX
```

The first run downloads `hfl/chinese-roberta-wwm-ext-large` (~1.3 GB) from
HuggingFace via the PT branch.
