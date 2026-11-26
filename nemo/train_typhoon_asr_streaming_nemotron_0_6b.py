"""Fine-tune typhoon-ai/typhoon-asr-streaming-nemotron-0.6b on two H100 GPUs."""

# Batch sizes are per GPU. Accumulation counts microbatches per update.
SETTINGS = dict(
    model="typhoon-ai/typhoon-asr-streaming-nemotron-0.6b",
    family="nemo_rnnt",
    per_gpu=8,
    accumulation=2,
    lr=1e-05,
    epochs=20,
    decode_batch=32,
    loss_batch=8,
)


if __name__ == "__main__":
    from train import train_model

    train_model(SETTINGS)
