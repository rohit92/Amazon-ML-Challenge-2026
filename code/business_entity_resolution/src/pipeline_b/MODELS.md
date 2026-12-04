# Pretrained models (all run offline after one download)

| Model | Used as | License | Parameters |
|---|---|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | bi-encoder for blocking (fine-tuned) | Apache-2.0 | 22.7M |
| sentence-transformers/all-MiniLM-L12-v2 | cross-encoder CE1 (fine-tuned) | Apache-2.0 | 33.4M |
| BAAI/bge-reranker-base | cross-encoder CE2 (fine-tuned) | MIT | 278M |

All other models (LightGBM stage 1 and stage 2) are trained from scratch on the provided data
(LightGBM library: MIT). All models are MIT/Apache-2.0 and far below 8B parameters.
