"""Fine-tune typhoon-ai/typhoon-whisper-large-v3 on two H100 GPUs."""

# Batch sizes are per GPU. Accumulation counts microbatches per update.
SETTINGS = dict(
    model="typhoon-ai/typhoon-whisper-large-v3",
    family="whisper",
    per_gpu=32,
    accumulation=2,
    lr=5e-06,
    epochs=5,
    decode_batch=2,
    loss_batch=1,
)


if __name__ == "__main__":
    from train import train_model

    train_model(SETTINGS)
