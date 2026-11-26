"""Fine-tune typhoon-ai/monsoon-whisper-medium-gigaspeech2 on two H100 GPUs."""

# Batch sizes are per GPU. Accumulation counts microbatches per update.
SETTINGS = dict(
    model="typhoon-ai/monsoon-whisper-medium-gigaspeech2",
    family="whisper",
    per_gpu=16,
    accumulation=4,
    lr=1e-05,
    epochs=5,
    decode_batch=32,
    loss_batch=8,
)


if __name__ == "__main__":
    from train import train_model

    train_model(SETTINGS)
