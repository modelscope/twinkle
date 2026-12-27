# Twinkle Client - Prepare a base model with a classification head
#
# Reranker and sequence-classification training put LoRA on a FIXED score head.
# The head must be saved with the base model, so every server worker (including
# one restarted later to resume a checkpoint) loads exactly the same head.
# This script adds a randomly initialized ``num_labels``-wide head to a causal LM
# and saves the result, together with the tokenizer.
#
# Run it once on the server machine, from the repository root:
#   python cookbook/client/twinkle/prepare_seq_cls_model.py --num-labels 1 --output-dir output/Qwen3.5-4B-reranker
#   python cookbook/client/twinkle/prepare_seq_cls_model.py --num-labels 3 --output-dir output/Qwen3.5-4B-seq-cls
#
# The output directories are the model_id values used in
# cookbook/client/server/transformer/server_config_seq_cls.yaml.

import argparse
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from twinkle.hub import HubOperation

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='ms://Qwen/Qwen3.5-4B')
parser.add_argument('--num-labels', type=int, required=True, help='1 for a reranker score, N for N classes')
parser.add_argument('--output-dir', required=True)
args = parser.parse_args()

model_dir = HubOperation.download_model(args.model)
tokenizer = AutoTokenizer.from_pretrained(model_dir)

# Build the classifier on the FULL config, not the nested text_config. A vision-language checkpoint
# (Qwen3.5 etc.) maps to a VL-aware *ForSequenceClassification on its full config (model_type qwen3_5
# -> Qwen3_5ForSequenceClassification) that keeps the vision tower, so images really enter forward;
# extracting text_config would build the text-only variant (Qwen3_5TextForSequenceClassification) and
# drop the vision weights, making a screenshot RM constructively blind to images.
config = AutoConfig.from_pretrained(model_dir)
config.num_labels = args.num_labels
# The classifier scores the last non-padding token; batched inputs need the pad id to find it. HF's
# seq_cls forward reads get_text_config().pad_token_id, so mirror it onto the nested text_config too.
pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
config.pad_token_id = pad_id
text_config = getattr(config, 'text_config', None)
if text_config is not None:
    text_config.num_labels = args.num_labels
    text_config.pad_token_id = pad_id

model = AutoModelForSequenceClassification.from_pretrained(model_dir, config=config, torch_dtype='auto')
# Initialize the new head explicitly instead of relying on implicit missing-weight initialization.
head = getattr(model, 'score', None)
if head is None:
    head = getattr(model, 'classifier')
torch.manual_seed(42)
init_std = getattr(config, 'initializer_range', None) or getattr(text_config, 'initializer_range', 0.02)
torch.nn.init.normal_(head.weight, mean=0.0, std=init_std)
model.save_pretrained(args.output_dir)
tokenizer.save_pretrained(args.output_dir)
print(f'Saved {type(model).__name__} with {args.num_labels} label(s) to {args.output_dir}')  # noqa: T201
