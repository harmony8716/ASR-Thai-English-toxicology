"""Model adapter and family launcher for nemo."""

import sys
from pathlib import Path
from copy import deepcopy

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

# Load the shared trainer when this folder is used as a script directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared_trainer import Recipe, run


class NemoASR(nn.Module):
    def __init__(self, directory, family):
        super().__init__()
        from nemo.collections.asr.models import ASRModel
        from nemo.collections.common.tokenizers.aggregate_tokenizer import TokenizerWrapper
        from omegaconf import open_dict

        archives = list(Path(directory).glob("*.nemo"))
        if len(archives) != 1:
            raise ValueError("Expected one local NeMo acoustic checkpoint")
        archive = str(archives[0])
        self.model = ASRModel.restore_from(archive, map_location="cpu")
        self.tokenize = TokenizerWrapper(self.model.tokenizer)
        self.model.requires_grad_(True)
        self.model.spec_augmentation = None
        self.model.preprocessor.featurizer.dither = 0.0
        with open_dict(self.model.cfg):
            self.model.cfg.spec_augment = None
            self.model.cfg.preprocessor.dither = 0.0
            self.model.cfg.use_cer = True
        self.model.wer.use_cer = True
        decoding = deepcopy(self.model.cfg.decoding)
        with open_dict(decoding):
            decoding.strategy = "greedy_batch"
            decoding.greedy.ngram_lm_model = None
            decoding.greedy.ngram_lm_alpha = 0.0
        self.model.change_decoding_strategy(decoding)
        self.prompted = hasattr(self.model, "set_inference_prompt")
        if self.prompted:
            self.model.set_inference_prompt("th-TH")
            self.model.decoding.set_strip_lang_tags(True)

    def forward(self, rows, device):
        signals = [row["audio"] for row in rows]
        ids = [torch.tensor(self.tokenize(row["text"], "th-TH"), dtype=torch.long) for row in rows]
        if any(len(item) == 0 for item in ids):
            raise ValueError("Empty NeMo transcript target")
        targets = pad_sequence(ids, batch_first=True).to(device)
        lengths = torch.tensor([len(item) for item in ids], device=device)
        signal_lengths = torch.tensor([len(signal) for signal in signals], device=device)
        inputs = dict(input_signal=pad_sequence(signals, batch_first=True).to(device), input_signal_length=signal_lengths)
        if self.prompted:
            language = int(self.model.cfg.model_defaults.prompt_dictionary["th-TH"])
            inputs["prompt_indices"] = torch.full_like(signal_lengths, language)
        encoded, frames = self.model(**inputs)
        decoded, decoder_lengths, _ = self.model.decoder(targets=targets, target_length=lengths)
        if self.model.joint.fuse_loss_wer:
            loss, *_ = self.model.joint(encoder_outputs=encoded, decoder_outputs=decoded, encoder_lengths=frames,
                                       transcripts=targets, transcript_lengths=lengths, compute_wer=False)
            return loss
        joint = self.model.joint(encoder_outputs=encoded, decoder_outputs=decoded)
        return self.model.loss(log_probs=joint, targets=targets, input_lengths=frames, target_lengths=decoder_lengths)

    def decode(self, rows, device):
        options = {"target_lang": "th-TH"} if self.prompted else {}
        result = self.model.transcribe(audio=[row["audio"].numpy() for row in rows], batch_size=len(rows),
                                       return_hypotheses=True, num_workers=0, verbose=False, **options)
        if isinstance(result, tuple):
            result = result[0]
        return [hyp.text if hasattr(hyp, "text") else str(hyp) for hyp in result]


def train_model(settings):
    run(NemoASR, recipe=Recipe(**settings))


if __name__ == "__main__":
    from train_typhoon_asr_realtime import SETTINGS as typhoon_asr_realtime
    from train_typhoon_asr_streaming_115m import SETTINGS as typhoon_asr_streaming_115m
    from train_typhoon_asr_streaming_nemotron_0_6b import SETTINGS as typhoon_asr_streaming_nemotron_0_6b

    # Slurm array indices, in the order of the README table.
    catalog = {
        0: Recipe(**typhoon_asr_realtime),
        1: Recipe(**typhoon_asr_streaming_115m),
        2: Recipe(**typhoon_asr_streaming_nemotron_0_6b),
    }
    run(NemoASR, catalog=catalog)
