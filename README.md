# Fine-tune Thai ASR on two H100 GPUs

Fine-tuning code for the nine open-source automatic speech recognition (ASR) models of the study: five Whisper-based models, one Qwen-based model, and three transducer-based models. This repository contains the fine-tuning code only. It has no audio, no transcripts, and no model weights.

## Models

The folder `huggingface` holds the Whisper and Qwen models. The folder `nemo` holds the transducer models. Each model has a Python recipe and a Slurm script with the same name and the extension `.sbatch`.

| Model in the paper | Checkpoint on Hugging Face | Recipe | Array index |
|---|---|---|---|
| Thonburian Whisper Small | `biodatlab/whisper-th-small-combined` | `huggingface/train_whisper_th_small_combined.py` | 0 |
| Monsoon Whisper Medium | `typhoon-ai/monsoon-whisper-medium-gigaspeech2` | `huggingface/train_monsoon_whisper_medium_gigaspeech2.py` | 1 |
| Typhoon Whisper Medium | `typhoon-ai/typhoon-whisper-medium` | `huggingface/train_typhoon_whisper_medium.py` | 2 |
| Typhoon Whisper Turbo | `typhoon-ai/typhoon-whisper-turbo` | `huggingface/train_typhoon_whisper_turbo.py` | 3 |
| Typhoon Whisper Large-v3 | `typhoon-ai/typhoon-whisper-large-v3` | `huggingface/train_typhoon_whisper_large_v3.py` | 4 |
| Typhoon ASR Qwen-0.6B-ctx | `typhoon-ai/typhoon-asr-qwen-0.6b-ctx` | `huggingface/train_typhoon_asr_qwen_0_6b_ctx.py` | 5 |
| Typhoon ASR Real-time | `typhoon-ai/typhoon-asr-realtime` | `nemo/train_typhoon_asr_realtime.py` | 0 |
| Typhoon ASR Streaming-115M | `typhoon-ai/typhoon-asr-streaming-115m` | `nemo/train_typhoon_asr_streaming_115m.py` | 1 |
| Typhoon ASR Streaming Nemotron-0.6B | `typhoon-ai/typhoon-asr-streaming-nemotron-0.6b` | `nemo/train_typhoon_asr_streaming_nemotron_0_6b.py` | 2 |

The array index is the index of the model in the `submit.sbatch` of its folder.

## Training settings

| Model | Batch per GPU | Gradient accumulation | Effective batch | Learning rate | Maximum epochs |
|---|---|---|---|---|---|
| Thonburian Whisper Small | 32 | 2 | 128 | 1e-5 | 5 |
| Monsoon Whisper Medium | 16 | 4 | 128 | 1e-5 | 5 |
| Typhoon Whisper Medium | 64 | 1 | 128 | 1e-5 | 5 |
| Typhoon Whisper Turbo | 16 | 4 | 128 | 1e-5 | 5 |
| Typhoon Whisper Large-v3 | 32 | 2 | 128 | 5e-6 | 5 |
| Typhoon ASR Qwen-0.6B-ctx | 8 | 2 | 32 | 1e-5 | 5 |
| Typhoon ASR Real-time | 16 | 1 | 32 | 5e-5 | 20 |
| Typhoon ASR Streaming-115M | 16 | 1 | 32 | 5e-5 | 20 |
| Typhoon ASR Streaming Nemotron-0.6B | 8 | 2 | 32 | 1e-5 | 20 |

Effective batch = batch per GPU × 2 GPUs × gradient accumulation steps. For example, Typhoon Whisper Turbo uses 16 × 2 × 4 = 128. These values are in the recipe of each model. `decode_batch` and `loss_batch` in a recipe are the batch sizes per GPU for validation.

**Two H100 GPUs are required.** The batch sizes per GPU were calculated to fit the memory of an NVIDIA H100 GPU (80 GB). For this reason the trainer stops if the two GPUs are not H100.

All models use the same training and validation loop (`shared_trainer.py`):

- **Hardware.** Two NVIDIA H100 GPUs on one node, one process per GPU (`DistributedDataParallel`).
- **Precision.** bfloat16 autocast in training and validation.
- **Parameters.** All model parameters are updated.
- **Loss.** Whisper: token-level cross-entropy with padded target tokens masked. Qwen: token-level cross-entropy on the transcript tokens only; prompt, audio, and padding positions are masked. Transducers: RNN-Transducer loss.
- **Optimizer.** AdamW with β₁ = 0.9 and ε = 1e-8. Whisper and Qwen: β₂ = 0.999 and weight decay 0.01. Transducers: β₂ = 0.98 and weight decay 0.001. Bias and normalization parameters have no weight decay.
- **Learning rate.** Linear warm-up over the first 5% of the planned updates, then cosine decay to 10% of the peak learning rate.
- **Gradient clipping.** Norm 1.0.
- **Data order.** A new random order in each epoch with a fixed seed (42). The incomplete last batch of an epoch is not used.
- **Augmentation.** None. SpecAugment is off, and dither is 0 for the transducer models.
- **Validation.** Four times per epoch (every ⌈updates per epoch ÷ 4⌉ updates) and at the last update. Each validation gives the loss, the character error rate (CER), and the word error rate (WER) of the whole validation set. Decoding is greedy. Whisper and Qwen use a beam size of 1 without sampling and at most 440 new tokens (Whisper: language Thai, transcription task, no timestamps). The transducer models use the greedy batch strategy without an n-gram language model. CER is counted on the text without spaces. WER uses the `newmm` word tokenizer of PyThaiNLP.
- **Checkpoint.** The weights with the lowest validation CER are kept.
- **Early stopping.** After at least one epoch, training stops when the validation CER has not improved in four validations in a row.

## Software

| | `huggingface` | `nemo` |
|---|---|---|
| Python | 3.11.7 | 3.11.7 |
| PyTorch | 2.8.0 (CUDA 12.6) | 2.8.0 (CUDA 12.6) |
| Transformers | 5.14.1 | 5.20.1 |
| NVIDIA NeMo | not used | 2.8.0rc0 |
| PyThaiNLP | 5.3.4 | 5.3.4 |
| RapidFuzz | 3.14.6 | 3.14.6 |

The `requirements.txt` of each folder lists all versions, including the NeMo commit. NeMo installation requires Git and a C++ build toolchain.

## Data

Set `DATA_ROOT` to a folder with `manifests/train.jsonl` and `manifests/validation.jsonl`. Each line is one segment:

- `text`: the transcript (required).
- `audio_filepath`: path of a mono 16 kHz audio file, relative to `DATA_ROOT`. In place of this field, a row can give `audio_shard`, `audio_offset`, and `audio_bytes` to read one segment from a larger file.
- `call_id` (optional): the consultation of the segment. Loading stops if one `call_id` is in both splits.
- `audio_sha256` (optional): checked each time the audio is read.

Training records the checksums of both manifests. The study used 295,750 training segments and 12,204 validation segments.

`python dataset.py --demo` runs a self-contained example with generated tones. With `DATA_ROOT` set, the trainers and this example load the same data:

```python
from dataset import load_dataset

train, validation = load_dataset()
sample = train[0]
waveform, reference = sample["audio"], sample["text"]
```

## Pretrained models

Set `MODEL_ROOT` to a folder with one subfolder per model. The subfolder name is the last part of the checkpoint name, for example `typhoon-whisper-turbo`. A Whisper or Qwen subfolder holds the Hugging Face processor and weights. A transducer subfolder holds one `.nemo` file. The jobs run offline, so download the checkpoints first.

## Run

From the folder of the model family, install the requirements and submit one model:

```bash
python -m pip install -r requirements.txt
sbatch train_typhoon_whisper_turbo.sbatch
```

`sbatch submit.sbatch` trains all models of the folder, one at a time. To train directly inside an allocation with two H100 GPUs:

```bash
torchrun --standalone --nproc-per-node=2 train_typhoon_whisper_turbo.py \
  --data "$DATA_ROOT" --models "$MODEL_ROOT" --output results/turbo
```

The Slurm scripts ask for one node with two H100 GPUs, 16 CPU cores, 128 GB of memory, and 6 days. If the cluster advertises untyped GPUs, submit with `--gres=gpu:2` and the site's H100 node selector. `OUTPUT_ROOT` sets the parent folder of the results (default `results`). `HF_PYTHON` and `NEMO_PYTHON` set the Python executable of each environment (default `python`).

## Outputs

Each job writes one new folder:

- `recipe.json`: all training settings and the manifest checksums.
- `training.jsonl`: one line per update with the step, epoch, loss, learning rate, and elapsed time.
- `validation.jsonl`: one line per validation with the step, epoch, CER, WER, validation loss, best step, and elapsed time.
- `best.pt`: the model weights (state dictionary) with the lowest validation CER.

The optimizer state is not saved. A job that is stopped starts again from the first update.

## Files

| File | Purpose |
|---|---|
| `shared_trainer.py` | Training loop, validation, checkpoint selection, and early stopping for all models. |
| `dataset.py` | Loads the training and validation manifests and reads the audio. |
| `launch.sh` | Called by the Slurm scripts; starts one training process per GPU. |
| `huggingface/train.py` | Model loading, loss, and decoding for the Whisper and Qwen models. |
| `nemo/train.py` | Model loading, loss, and decoding for the transducer models. |
| `*/train_<model>.py` | Recipe (settings) of one model. |
| `*/train_<model>.sbatch` | Slurm script of one model. |
| `*/submit.sbatch` | Slurm array for all models of the folder. |
| `*/requirements.txt` | Package versions of the environment. |
