"""Fine-tune typhoon-ai/typhoon-whisper-turbo on two H100 GPUs."""

# Batch sizes are per GPU. Accumulation counts microbatches per update.
SETTINGS = dict(
    model="typhoon-ai/typhoon-whisper-turbo",
    family="whisper",
    per_gpu=16,
    accumulation=4,
    lr=1e-05,
    epochs=5,
    decode_batch=1,
    loss_batch=1,
)


if __name__ == "__main__":
    from train import train_model

    train_model(SETTINGS)
