"""Fine-tune typhoon-ai/typhoon-asr-streaming-115m on two H100 GPUs."""

# Batch sizes are per GPU. Accumulation counts microbatches per update.
SETTINGS = dict(
    model="typhoon-ai/typhoon-asr-streaming-115m",
    family="nemo_rnnt",
    per_gpu=16,
    accumulation=1,
    lr=5e-05,
    epochs=20,
    decode_batch=32,
    loss_batch=8,
)


if __name__ == "__main__":
    from train import train_model

    train_model(SETTINGS)
