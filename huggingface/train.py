"""Model adapter and family launcher for huggingface."""

import sys
from pathlib import Path

import torch
from torch import nn

# Load the shared trainer when this folder is used as a script directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared_trainer import Recipe, run


class HuggingFaceASR(nn.Module):
    def __init__(self, directory, family):
        super().__init__()
        from transformers import AutoProcessor

        self.whisper = family == "whisper"
        if self.whisper:
            from transformers import WhisperForConditionalGeneration as cls
        else:
            from transformers import AutoModelForMultimodalLM as cls
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        self.model = cls.from_pretrained(directory, local_files_only=True, dtype=torch.float32)
        self.model.requires_grad_(True)
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if self.whisper:
            self.model.config.apply_spec_augment = False
            self.processor.tokenizer.set_prefix_tokens(language="thai", task="transcribe", predict_timestamps=False)
            generation = self.model.generation_config
            generation.language, generation.task, generation.forced_decoder_ids = "thai", "transcribe", None
        else:
            core = self.model.model
            # Match audio and text dtypes before the masked scatter.
            core.multi_modal_projector.register_forward_hook(
                lambda module, args, output: output.to(core.get_input_embeddings().weight)
            )

    def _batch(self, rows, supervised):
        audio = [row["audio"].numpy() for row in rows]
        tokenizer = self.processor.tokenizer
        if self.whisper:
            batch = self.processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
            if supervised:
                tokens = tokenizer([row["text"] for row in rows], padding=True, return_tensors="pt")
                labels = tokens.input_ids.masked_fill(tokens.attention_mask == 0, -100)
                if (labels[:, 0] == self.model.config.decoder_start_token_id).all():
                    labels = labels[:, 1:]
                if labels.shape[1] > self.model.config.max_target_positions:
                    raise ValueError("Whisper target exceeds the decoder context")
                batch["labels"] = labels
            return batch

        padding = "right" if supervised else "left"
        tokenizer.padding_side = padding
        options = dict(tokenize=True, return_dict=True, return_tensors="pt",
                       processor_kwargs={"text_kwargs": {"padding": True, "padding_side": padding}})
        messages = [
            [{"role": "system", "content": [{"type": "text", "text": "Thai"}]},
             {"role": "user", "content": [{"type": "audio", "audio": signal}]}]
            for signal in audio
        ]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True, **options)
        if not supervised:
            return prompt
        for conversation, row in zip(messages, rows):
            conversation.append({"role": "assistant", "content": [{"type": "text", "text": "language Thai<asr_text>" + row["text"]}]})
        batch = self.processor.apply_chat_template(messages, add_generation_prompt=False, **options)
        labels = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
        # Only assistant tokens contribute to the Qwen loss.
        for i, length in enumerate(prompt["attention_mask"].sum(1).tolist()):
            if not torch.equal(batch["input_ids"][i, :length], prompt["input_ids"][i, :length]):
                raise ValueError("Qwen prompt and target prefixes differ")
            labels[i, :length] = -100
        if not (labels != -100).any(dim=1).all():
            raise ValueError("Missing supervised Qwen tokens")
        batch["labels"] = labels
        return batch

    def forward(self, rows, device):
        inputs = self._batch(rows, supervised=True).to(device)
        return self.model(**inputs).loss

    def decode(self, rows, device):
        inputs = self._batch(rows, supervised=False).to(device)
        ids = self.model.generate(**inputs, max_new_tokens=440, do_sample=False, num_beams=1, use_cache=True)
        if self.whisper:
            return self.processor.tokenizer.batch_decode(ids, skip_special_tokens=True)
        ids = ids[:, inputs["input_ids"].shape[1]:]
        texts = []
        for raw in self.processor.tokenizer.batch_decode(ids, skip_special_tokens=False):
            text = raw.split("<asr_text>", 1)[-1].split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0].strip()
            texts.append("" if text == "language None" else text)
        return texts


def train_model(settings):
    run(HuggingFaceASR, recipe=Recipe(**settings))


if __name__ == "__main__":
    from train_whisper_th_small_combined import SETTINGS as whisper_th_small_combined
    from train_monsoon_whisper_medium_gigaspeech2 import SETTINGS as monsoon_whisper_medium_gigaspeech2
    from train_typhoon_whisper_medium import SETTINGS as typhoon_whisper_medium
    from train_typhoon_whisper_turbo import SETTINGS as typhoon_whisper_turbo
    from train_typhoon_whisper_large_v3 import SETTINGS as typhoon_whisper_large_v3
    from train_typhoon_asr_qwen_0_6b_ctx import SETTINGS as typhoon_asr_qwen_0_6b_ctx

    # Slurm array indices, in the order of the README table.
    catalog = {
        0: Recipe(**whisper_th_small_combined),
        1: Recipe(**monsoon_whisper_medium_gigaspeech2),
        2: Recipe(**typhoon_whisper_medium),
        3: Recipe(**typhoon_whisper_turbo),
        4: Recipe(**typhoon_whisper_large_v3),
        5: Recipe(**typhoon_asr_qwen_0_6b_ctx),
    }
    run(HuggingFaceASR, catalog=catalog)
