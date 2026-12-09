# Text Metrics

Text metrics score decoded text by comparing each prediction with its reference answer. They are used for text-level evaluation in evaluation runs and are not the same thing as `Accuracy` (token level, comparing logits against label ids); within one run the two values are not comparable with each other.

```python
from twinkle.metric import ExactMatch, RougeBleu

exact = ExactMatch(device_mesh=device_mesh, process_group=process_group)
exact.accumulate(predictions=[pred1, pred2], references=[ref1, ref2])   # the two lists must have equal length
result = exact.calculate()      # {'acc': 0.5}
```

`accumulate` does not read `inputs` / `outputs`; it only takes `predictions` and `references`, two string lists of equal length. `calculate` first uses `gather_results` to collect the sample pairs of each DP rank and then scores them, followed by `reset`. When `device_mesh=None`, only the sample pairs accumulated in this process are scored.

| Class | Output |
|---|---|
| `ExactMatch` | `acc`: proportion of predictions exactly equal to the reference |
| `RougeBleu` | `rouge-1`, `rouge-2`, `rouge-l` (F value) and `bleu-4`, as percentage values |

`RougeBleu` tokenizes with jieba first and requires the three packages `jieba`, `nltk` and `rouge` (imported only when used); a sample pair whose either side is empty after tokenization is skipped rather than scored 0. Returns `{}` when there are no sample pairs.
