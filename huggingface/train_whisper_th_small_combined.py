"""Fine-tune biodatlab/whisper-th-small-combined on two H100 GPUs."""

# Batch sizes are per GPU. Accumulation counts microbatches per update.
SETTINGS = dict(
    model="biodatlab/whisper-th-small-combined",
    family="whisper",
    per_gpu=32,
    accumulation=2,
    lr=1e-05,
    epochs=5,
    decode_batch=8,
    loss_batch=8,
)


if __name__ == "__main__":
    from train import train_model

    train_model(SETTINGS)
