"""Basic helpers for evaluation: tasks, models, data and input domains.

A task is one (model, dataset) pair from `configs/benchmarks.yaml`. The main entry point is

    model, loader, domain = load_data_model(task_id, data_num)

Conventions shared by every task:

* `model` is an `nn.Module` in eval mode, float32, whose `forward(*inputs)` returns one tensor.
  Image models take pixels in [0, 1]; the normalization is inside the model, so the input domain
  is in pre-normalization space as `configs/domains.yaml` requires.
* `loader` holds exactly `data_num` samples. Each batch is `(inputs, labels)`: `inputs` is a tuple
  of tensors passed as `model(*inputs)`, and `labels` is a LongTensor (-1 where a task has no
  class label).
* `domain` is an `InputDomain` (see below).

Samples are drawn with a fixed seed. Datasets are streamed, so only the selected samples are
downloaded. Gated sources need a Hugging Face token (`huggingface-cli login`):
ILSVRC/imagenet-1k and the Llama models. ImageNet can instead be read from a local folder in
torchvision ImageFolder layout: set `DLCLV_IMAGENET_DIR=/path/to/imagenet/val`.

Not supported yet: `vnncomp_small_nets` (needs the pinned VNN-COMP ONNX files) and
`text_classification_v2` (TFLite only).
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

SEED = 20261031            # configs/datasets.yaml sampling seed
SHUFFLE_BUFFER = 10_000    # streaming shuffle buffer
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Task:
    task_id: int
    model: str          # model id in configs/benchmarks.yaml
    dataset: str        # dataset id in configs/datasets.yaml
    tier: str           # core | ambitious
    seq_len: int = 0    # fixed sequence length for token inputs
    device: str = ""    # forced device; empty means the caller's choice


TASKS = [
    Task(0, "squeezenet_1_1", "imagenet_val", "core"),
    Task(1, "mobilenet_v2", "imagenet_val", "core"),
    Task(2, "resnet18", "imagenet_val", "core"),
    Task(3, "all_minilm_l6_v2", "sst2", "core", seq_len=128),
    Task(4, "resnet50", "imagenet_val", "ambitious"),
    Task(5, "whisper_tiny_encoder", "librispeech", "ambitious"),
    Task(6, "distilbert_sst2", "sst2", "ambitious", seq_len=128),
    Task(7, "vit_b_16", "imagenet_val", "ambitious"),
    Task(8, "smollm2_135m", "tinystories", "ambitious", seq_len=128),
    Task(9, "smollm2_135m", "open_orca", "ambitious", seq_len=128),
    Task(10, "gpt2", "tinystories", "ambitious", seq_len=128),
    Task(11, "gpt2", "open_orca", "ambitious", seq_len=128),
    Task(12, "bert_large_squad", "squad_1_1", "ambitious", seq_len=384),
    Task(13, "qwen3_0_6b", "open_orca", "ambitious", seq_len=128),
    Task(14, "llama_3_2_1b", "open_orca", "ambitious", seq_len=128),
    Task(15, "llama_3_1_8b", "cnn_dailymail", "ambitious", seq_len=128),
    # Quantized kernels exist only on CPU in PyTorch.
    Task(16, "quantized_mobilenet_v2_int8", "imagenet_val", "ambitious", device="cpu"),
]


def get_task(task_id: int) -> Task:
    if not 0 <= task_id < len(TASKS):
        raise ValueError(f"task_id {task_id} not in [0, {len(TASKS) - 1}]")
    return TASKS[task_id]


def list_tasks():
    return list(TASKS)


def set_random_seed(seed: int = SEED, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------------------------
# Input domains (configs/domains.yaml)
# --------------------------------------------------------------------------------------------

@dataclass
class InputDomain:
    """A box over each model input, without the batch dimension.

    `lower[i]` and `upper[i]` bound input i elementwise. They are Python numbers or tensors that
    broadcast to `shapes[i]`. Integer inputs (token ids, masks) take every integer in the box.
    """
    domain_id: str
    kind: str                       # box | finite_integer_vector
    names: list
    shapes: list
    dtypes: list
    lower: list
    upper: list
    note: str = ""
    meta: dict = field(default_factory=dict)

    def contains(self, inputs) -> bool:
        """True if every sample in a batched input tuple lies in the domain."""
        if len(inputs) != len(self.names):
            return False
        for x, shape, dt, lo, hi in zip(inputs, self.shapes, self.dtypes, self.lower, self.upper):
            if tuple(x.shape[1:]) != tuple(shape) or x.dtype != dt:
                return False
            lo = torch.as_tensor(lo, dtype=torch.float64, device=x.device)
            hi = torch.as_tensor(hi, dtype=torch.float64, device=x.device)
            xd = x.to(torch.float64)
            if not (torch.isfinite(xd).all() and (xd >= lo).all() and (xd <= hi).all()):
                return False
        return True

    def sample(self, n: int = 1, generator: Optional[torch.Generator] = None):
        """Draw n points uniformly from the box (for smoke tests, never for verification)."""
        out = []
        for shape, dt, lo, hi in zip(self.shapes, self.dtypes, self.lower, self.upper):
            lo = torch.as_tensor(lo, dtype=torch.float64).expand(shape)
            hi = torch.as_tensor(hi, dtype=torch.float64).expand(shape)
            u = torch.rand((n, *shape), dtype=torch.float64, generator=generator)
            if dt.is_floating_point:
                out.append(_into_box((lo + u * (hi - lo)).to(dt), lo, hi))
            else:
                out.append(torch.floor(lo + u * (hi - lo + 1)).clamp(max=hi).to(dt))
        return tuple(out)


def _into_box(y, lo, hi):
    """Clamp a floating-point tensor into [lo, hi] (float64 bounds). A cast or a clamp to a
    rounded bound may land just outside the box: such a value is moved to the next one inside."""
    lo = torch.as_tensor(lo, dtype=torch.float64, device=y.device)
    hi = torch.as_tensor(hi, dtype=torch.float64, device=y.device)
    y = torch.maximum(torch.minimum(y.to(torch.float64), hi), lo).to(y.dtype)
    inf = torch.tensor(float("inf"), dtype=y.dtype, device=y.device)
    y = torch.where(y.to(torch.float64) < lo, torch.nextafter(y, inf), y)
    return torch.where(y.to(torch.float64) > hi, torch.nextafter(y, -inf), y)


def image_domain(size: int = 224) -> InputDomain:
    return InputDomain(
        "D4_global_valid", "box", ["pixels"], [(3, size, size)], [torch.float32], [0.0], [1.0],
        note="RGB pixels in [0, 1] before normalization; local balls D1/D2 clip to this box")


def local_domain(base: InputDomain, sample, radius: float = 0.0) -> InputDomain:
    """D0 (radius 0: the sample itself) or D1/D2 (an L-inf ball of `radius` around the sample,
    clipped to `base`). `sample` is a tuple of tensors without the batch dimension. Integer
    inputs (token ids, masks) are always kept at the sample."""
    lower, upper = [], []
    for x, dt, lo, hi in zip(sample, base.dtypes, base.lower, base.upper):
        x = torch.as_tensor(x).to(torch.float64).cpu()
        r = radius if dt.is_floating_point else 0.0
        lo = torch.as_tensor(lo, dtype=torch.float64).expand(x.shape)
        hi = torch.as_tensor(hi, dtype=torch.float64).expand(x.shape)
        lower.append(torch.maximum(x - r, lo))
        upper.append(torch.minimum(x + r, hi))
    did = "D0_point" if radius == 0 else f"D_local_{radius:g}"
    return InputDomain(did, "linf_ball" if radius else "point", list(base.names),
                       list(base.shapes), list(base.dtypes), lower, upper,
                       note=f"radius {radius:g} around one sample, clipped to {base.domain_id}")


def token_domain(vocab_size: int, seq_len: int, token_type: bool = False) -> InputDomain:
    names = ["input_ids", "attention_mask"] + (["token_type_ids"] if token_type else [])
    n = len(names)
    return InputDomain(
        "D5_token_ids", "finite_integer_vector", names, [(seq_len,)] * n, [torch.long] * n,
        [0] * n, [vocab_size - 1, 1] + ([1] if token_type else []),
        note=f"token ids in [0, {vocab_size - 1}] at fixed sequence length {seq_len}; "
             "padding positions are masked",
        meta={"vocab_size": vocab_size, "seq_len": seq_len})


# --------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------

class Normalized(nn.Module):
    """Applies (x - mean) / std before the wrapped network, so inputs stay in [0, 1]."""

    def __init__(self, net, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


class HFLogits(nn.Module):
    """Returns `.logits` from a Hugging Face model called with token inputs."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, input_ids, attention_mask):
        return self.net(input_ids=input_ids, attention_mask=attention_mask).logits


class HFPixelLogits(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, pixel_values):
        return self.net(pixel_values=pixel_values).logits


class MeanPooledEmbedding(nn.Module):
    """sentence-transformers pipeline: encoder, mean pooling over unmasked tokens, L2 norm."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, input_ids, attention_mask):
        h = self.net(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return nn.functional.normalize(pooled, p=2, dim=1)


class SpanLogits(nn.Module):
    """Question answering: stacks start and end logits into shape [B, T, 2]."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, input_ids, attention_mask, token_type_ids):
        o = self.net(input_ids=input_ids, attention_mask=attention_mask,
                     token_type_ids=token_type_ids)
        return torch.stack([o.start_logits, o.end_logits], dim=-1)


class EncoderHidden(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_features):
        return self.encoder(input_features=input_features).last_hidden_state


def _torchvision(name):
    import torchvision.models as tvm
    net = getattr(tvm, name)(weights="IMAGENET1K_V1")
    return Normalized(net, IMAGENET_MEAN, IMAGENET_STD)


def _quantized_mobilenet_v2():
    from torchvision.models.quantization import mobilenet_v2, MobileNet_V2_QuantizedWeights
    net = mobilenet_v2(weights=MobileNet_V2_QuantizedWeights.IMAGENET1K_QNNPACK_V1, quantize=True)
    return Normalized(net, IMAGENET_MEAN, IMAGENET_STD)


HF_SOURCES = {
    "all_minilm_l6_v2": "sentence-transformers/all-MiniLM-L6-v2",
    "distilbert_sst2": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "vit_b_16": "google/vit-base-patch16-224",
    "whisper_tiny_encoder": "openai/whisper-tiny",
    "bert_large_squad": "google-bert/bert-large-uncased-whole-word-masking-finetuned-squad",
    "smollm2_135m": "HuggingFaceTB/SmolLM2-135M",
    "gpt2": "openai-community/gpt2",
    "qwen3_0_6b": "Qwen/Qwen3-0.6B",
    "llama_3_2_1b": "meta-llama/Llama-3.2-1B",
    "llama_3_1_8b": "meta-llama/Llama-3.1-8B-Instruct",
}
LLMS = {"smollm2_135m", "gpt2", "qwen3_0_6b", "llama_3_2_1b", "llama_3_1_8b"}


def _hf_model(name):
    import transformers as tf
    src = HF_SOURCES[name]
    kw = dict(dtype=torch.float32, attn_implementation="eager")
    if name == "all_minilm_l6_v2":
        return MeanPooledEmbedding(tf.AutoModel.from_pretrained(src, **kw))
    if name == "distilbert_sst2":
        return HFLogits(tf.AutoModelForSequenceClassification.from_pretrained(src, **kw))
    if name == "bert_large_squad":
        return SpanLogits(tf.AutoModelForQuestionAnswering.from_pretrained(src, **kw))
    if name == "vit_b_16":
        net = tf.ViTForImageClassification.from_pretrained(src, **kw)
        proc = tf.AutoImageProcessor.from_pretrained(src)
        return Normalized(HFPixelLogits(net), proc.image_mean, proc.image_std)
    if name == "whisper_tiny_encoder":
        return EncoderHidden(tf.WhisperModel.from_pretrained(src, **kw).get_encoder())
    if name in LLMS:
        net = tf.AutoModelForCausalLM.from_pretrained(src, **kw)
        net.config.use_cache = False
        return HFLogits(net)
    raise KeyError(name)


def load_model(task_id: int, device: Optional[str] = None) -> nn.Module:
    """Pretrained model for a task, in eval mode with gradients off."""
    task = get_task(task_id)
    device = task.device or device or default_device()
    name = task.model
    if name in ("squeezenet_1_1", "mobilenet_v2", "resnet18", "resnet50"):
        model = _torchvision({"squeezenet_1_1": "squeezenet1_1"}.get(name, name))
    elif name == "quantized_mobilenet_v2_int8":
        model = _quantized_mobilenet_v2()
    else:
        model = _hf_model(name)
    model.eval().requires_grad_(False)
    model.task = task
    # Eager is the reference: keep float32 exact (PyTorch allows TF32 for cuDNN conv by default).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return model.to(device)


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------

class SampleDataset(Dataset):
    """In-memory list of (inputs_tuple, label) pairs."""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate(batch):
    inputs = tuple(torch.stack(xs) for xs in zip(*(b[0] for b in batch)))
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return inputs, labels


def _take(stream, n, seed, label_key=None):
    """Seeded selection of n rows from a streamed split, stratified by label when given."""
    rows = stream.shuffle(seed=seed, buffer_size=SHUFFLE_BUFFER)
    if label_key is None:
        out = list(rows.take(n))
    else:
        pool = list(rows.take(max(10 * n, 200)))
        by_label = {}
        for r in pool:
            by_label.setdefault(r[label_key], []).append(r)
        groups = [by_label[k] for k in sorted(by_label)]
        out, i = [], 0
        while len(out) < n and any(i < len(g) for g in groups):
            out += [g[i] for g in groups if i < len(g)][: n - len(out)]
            i += 1
    if len(out) < n:
        raise ValueError(f"asked for {n} samples, source has {len(out)}")
    return out


def _stream(path, split, name=None):
    from datasets import load_dataset
    return load_dataset(path, name, split=split, streaming=True)


def _image_transform(model_name):
    import torchvision.transforms as T
    if model_name == "vit_b_16":   # ViTImageProcessor: resize to 224x224, no crop
        return T.Compose([T.Resize((224, 224)), T.ToTensor()])
    return T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])


def _imagenet_rows(n, seed):
    root = os.environ.get("DLCLV_IMAGENET_DIR")
    if root:
        from torchvision.datasets import ImageFolder
        ds = ImageFolder(root)
        idx = np.random.RandomState(seed).permutation(len(ds))[:n]
        if len(idx) < n:
            raise ValueError(f"asked for {n} samples, {root} has {len(ds)}")
        return [{"image": ds.loader(ds.samples[i][0]), "label": ds.samples[i][1]} for i in idx]
    return _take(_stream("ILSVRC/imagenet-1k", "validation"), n, seed)


def _tokenizer(model_name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF_SOURCES[model_name])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def _encode(tok, seq_len, *texts, token_type=False):
    enc = tok(*texts, padding="max_length", truncation="only_second" if len(texts) == 2 else True,
              max_length=seq_len, return_tensors="pt", return_token_type_ids=token_type)
    keys = ["input_ids", "attention_mask"] + (["token_type_ids"] if token_type else [])
    return tuple(enc[k][0].long() for k in keys)


def _vocab_size(tok, model):
    emb = model.modules()
    for m in emb:
        if isinstance(m, nn.Embedding):
            return m.num_embeddings     # first embedding is the token table in all HF models
    return len(tok)


def load_data(task_id: int, data_num: int, model: nn.Module, seed: int = SEED):
    """Return (samples, domain) for a task. `model` is used only to read the vocabulary size."""
    task = get_task(task_id)
    name, ds = task.model, task.dataset

    if ds == "imagenet_val":
        tfm = _image_transform(name)
        rows = _imagenet_rows(data_num, seed)
        samples = [((tfm(r["image"].convert("RGB")).float(),), int(r["label"])) for r in rows]
        return samples, image_domain()

    if ds == "librispeech":
        from transformers import WhisperFeatureExtractor
        fe = WhisperFeatureExtractor.from_pretrained(HF_SOURCES[name])
        rows = _take(_stream("openslr/librispeech_asr", "validation", "clean"), data_num, seed)
        samples = []
        for r in rows:
            a = r["audio"]
            feats = fe(a["array"], sampling_rate=a["sampling_rate"], return_tensors="pt")
            samples.append(((feats.input_features[0].float(),), -1))
        x = torch.stack([s[0][0] for s in samples])
        dom = InputDomain(
            "D3_data_hull", "box", ["input_features"], [tuple(x.shape[1:])], [torch.float32],
            [x.min(0).values], [x.max(0).values],
            note="per-feature min/max of log-mel features over the selected samples only")
        return samples, dom

    tok = _tokenizer(name)
    vocab = _vocab_size(tok, model)

    if ds == "sst2":
        rows = _take(_stream("stanfordnlp/sst2", "validation"), data_num, seed, label_key="label")
        samples = [(_encode(tok, task.seq_len, r["sentence"]), int(r["label"])) for r in rows]
        return samples, token_domain(vocab, task.seq_len)

    if ds == "squad_1_1":
        rows = _take(_stream("rajpurkar/squad", "validation"), data_num, seed)
        samples = [(_encode(tok, task.seq_len, r["question"], r["context"], token_type=True), -1)
                   for r in rows]
        return samples, token_domain(vocab, task.seq_len, token_type=True)

    text_of: Callable
    if ds == "tinystories":
        stream, text_of = _stream("roneneldan/TinyStories", "validation"), (lambda r: r["text"])
    elif ds == "open_orca":
        stream = _stream("Open-Orca/OpenOrca", "train")
        text_of = lambda r: (r["system_prompt"] + "\n\n" + r["question"]).strip()
    elif ds == "cnn_dailymail":
        stream = _stream("abisee/cnn_dailymail", "test", "3.0.0")
        text_of = lambda r: "Summarize the following news article:\n\n" + r["article"]
    else:
        raise NotImplementedError(f"dataset {ds}")
    rows = _take(stream, data_num, seed)
    samples = [(_encode(tok, task.seq_len, text_of(r)), -1) for r in rows]
    return samples, token_domain(vocab, task.seq_len)


def load_data_model(task_id: int, data_num: int, batch_size: int = 8,
                    device: Optional[str] = None, seed: int = SEED):
    """Load the model, a DataLoader with exactly `data_num` samples, and the input domain.

    Returns `(model, dataloader, input_domain)`. See the module docstring for conventions.
    """
    if data_num < 1:
        raise ValueError("data_num must be positive")
    set_random_seed(seed)
    model = load_model(task_id, device)
    samples, domain = load_data(task_id, data_num, model, seed)
    loader = DataLoader(SampleDataset(samples), batch_size=batch_size, shuffle=False,
                        collate_fn=collate)
    return model, loader, domain


# --------------------------------------------------------------------------------------------
# Compilers (implementations in compilers.py)
# --------------------------------------------------------------------------------------------

def list_compilers():
    from compilers import COMPILERS
    return dict(COMPILERS)


def load_compiler(compiler, **options):
    """Return `compile_fn(model, example_inputs) -> Compiled` for one GPU compilation path.

    `compiler` is an id or name from `compilers.COMPILERS`: 0 eager, 1 torch_compile,
    2 onnxruntime_gpu, 3 tensorrt, 4 triton, 5 tilelang, 6 tvm. `options` are that path's knobs,
    e.g. `load_compiler("triton", block_k=64, split_k=4)` or `load_compiler(1, mode="max-autotune")`.
    `example_inputs` is one batch of inputs from the loader; TensorRT engines accept batches up to
    its size. Every path runs float32 with TF32 off. The returned object is called like the model.
    """
    import compilers as C
    name = C.COMPILERS[compiler] if isinstance(compiler, int) else compiler
    if name not in C.BACKENDS:
        raise ValueError(f"unknown compiler {compiler!r}; choose from {C.COMPILERS}")
    backend = C.BACKENDS[name]

    def compile_fn(model, example_inputs):
        C.strict_fp32()
        dev = C._device_of(model)
        compiled = backend(model, tuple(x.to(dev) for x in example_inputs), **options)
        run = compiled.run
        compiled.run = lambda *xs: run(*(x.to(dev) for x in xs))
        return compiled

    compile_fn.compiler, compile_fn.options = name, options
    return compile_fn


# --------------------------------------------------------------------------------------------
# Differential testing
# --------------------------------------------------------------------------------------------

def _output_error(o1, o2):
    """Elementwise |o1 - o2| per sample, flattened to [B, -1].

    NaN in both outputs at the same place counts as agreement; a non-finite value in only one
    output, or infinities of opposite sign, count as an infinite error.
    """
    o1, o2 = o1.double().flatten(1), o2.double().flatten(1)
    err = (o1 - o2).abs()
    same = (o1 == o2) | (torch.isnan(o1) & torch.isnan(o2))
    err = torch.where(same, torch.zeros_like(err), err)
    return torch.nan_to_num(err, nan=float("inf"))


def diff_testing(tensor_prog_1, tensor_prog_2, test_num: int, input_domain: InputDomain,
                 batch_size: int = 4, seed: int = SEED, device: Optional[str] = None,
                 return_details: bool = False):
    """Run two tensor programs on `test_num` random points of `input_domain`; return max |out1 - out2|.

    `tensor_prog_1` and `tensor_prog_2` are callables taking the inputs of the domain, e.g. a
    model from `load_model` and a `Compiled` from `load_compiler`. Points are drawn uniformly from
    the domain box with a fixed seed, in batches of `batch_size` (a TensorRT engine accepts at most
    the batch size it was compiled with). Every point is checked to lie in the domain.

    Returns the maximum elementwise absolute output error over all tests, as a float. With
    `return_details=True` it returns a dict that also holds the maximum relative error
    (|diff| / max|out1| of that sample), the mean of the per-test maxima, and the witness: the
    whole batch that produced the maximum (`witness`, a tuple of CPU tensors) and the position of
    the worst sample in it (`witness_index`). The batch is kept because compiled programs choose
    kernels by batch size, so a sample run alone can give a different error.

    Sampling never proves a bound: the result is a lower bound on the true maximum error.
    """
    if test_num < 1:
        raise ValueError("test_num must be positive")
    device = device or default_device()
    gen = torch.Generator().manual_seed(seed)
    best, best_rel, per_test, witness, witness_index = -1.0, 0.0, [], None, -1
    with torch.no_grad():
        for start in range(0, test_num, batch_size):
            n = min(batch_size, test_num - start)
            xs = input_domain.sample(n, gen)
            assert input_domain.contains(xs), "sampled point outside the input domain"
            xs = tuple(x.to(device) for x in xs)
            o1, o2 = tensor_prog_1(*xs), tensor_prog_2(*xs)
            if o1.shape != o2.shape:
                raise ValueError(f"output shapes differ: {tuple(o1.shape)} vs {tuple(o2.shape)}")
            err = _output_error(o1, o2)                       # [n, numel]
            sample_max = err.max(1).values
            per_test += sample_max.tolist()
            i = int(sample_max.argmax())
            if sample_max[i].item() > best:
                best = sample_max[i].item()
                scale = o1[i].double().abs().max().clamp(min=1e-30).item()
                best_rel = best / scale
                witness, witness_index = tuple(x.cpu() for x in xs), i
    if not return_details:
        return best
    return {"max_abs_error": best, "max_rel_error": best_rel,
            "mean_max_abs_error": float(np.mean(per_test)), "test_num": test_num,
            "seed": seed, "batch_size": batch_size, "witness": witness,
            "witness_index": witness_index}


def search_max_diff(tensor_prog_1, tensor_prog_2, input_domain: InputDomain, budget: int = 2000,
                    seed: int = SEED, device: Optional[str] = None, model=None,
                    return_details: bool = False):
    """Search `input_domain` for a large |out1 - out2|: a stronger lower bound than uniform
    sampling (`diff_testing`), still never a certificate.

    Every point is run on its own (batch size 1, the certified shape). The budget of program
    runs is spent in five phases:

      uniform     uniform random points, as `diff_testing`
      structured  coherent extreme inputs (all-lo/hi, per-channel extremes, checkerboards,
                  stripes, block-constant corners, and random vertices) that align with conv/
                  linear kernels and inflate partial sums
      pgd         multi-step projected gradient ascent on `model` maximizing output logit
                  magnitudes, targeted worst-error classes, and internal layer activation
                  energy across all Conv/Linear layers
      gradient    signed-gradient box vertices at the center and best witness
      climb       directed SPSA (black-box 2-point finite-difference ascent on |out1 - out2|),
                  sensitivity-guided flips, spatial patch/channel moves, sparse resamples, and
                  ULP micro-perturbations from the top seeds

    Returns the largest difference found. With `return_details=True`: a dict with it, the
    uniform-only maximum, the phase that found it, the number of runs, and the witness input.
    """
    device = device or default_device()
    gen = torch.Generator().manual_seed(seed)
    los = [torch.as_tensor(lo, dtype=torch.float64).expand(sh).clone()
           for lo, sh in zip(input_domain.lower, input_domain.shapes)]
    his = [torch.as_tensor(hi, dtype=torch.float64).expand(sh).clone()
           for hi, sh in zip(input_domain.upper, input_domain.shapes)]
    floats = [dt.is_floating_point for dt in input_domain.dtypes]
    state = {"best": -1.0, "phase": "", "witness": None, "evals": 0, "uniform": -1.0,
             "worst_idx": 0}

    def run(xs, phase):
        assert input_domain.contains(xs), "search point outside the input domain"
        with torch.no_grad():
            dx = tuple(x.to(device) for x in xs)
            err_v = _output_error(tensor_prog_1(*dx), tensor_prog_2(*dx)).reshape(-1)
            idx = int(err_v.argmax().item())
            err = float(err_v[idx].item())
        state["evals"] += 1
        if err > state["best"]:
            state.update(best=err, phase=phase, witness=tuple(x.clone() for x in xs),
                         worst_idx=idx)
        return err

    is_point = all(bool((lo == hi).all()) for lo, hi in zip(los, his))
    n_uniform = 1 if is_point else max(1, budget // 6)
    pool = []
    for _ in range(n_uniform):
        xs = input_domain.sample(1, gen)
        pool.append((run(xs, "uniform"), xs))
    state["uniform"] = state["best"]

    if not is_point and state["evals"] < budget:
        base = input_domain.sample(1, gen)             # integer inputs stay at this sample

        def clamp_tuple(vals):
            return tuple(_into_box(v.to(dt), lo, hi)[None] if f else b
                         for v, lo, hi, dt, f, b in zip(vals, los, his,
                                                        input_domain.dtypes, floats, base))

        def vertex(choose_hi):
            return clamp_tuple([torch.where(c, hi, lo) if f else None
                                for c, lo, hi, f in zip(choose_hi, los, his, floats)])

        # Phase 2: Coherent structured extremes + random corners
        struct_cands = [
            [torch.zeros(lo.shape, dtype=torch.bool) for lo in los],
            [torch.ones(lo.shape, dtype=torch.bool) for lo in los],
        ]
        # Per-channel extreme combinations & spatial frequency patterns for 3D (C,H,W) inputs
        for c_pattern in range(1, 7):
            ch = []
            for lo, f in zip(los, floats):
                if f and lo.ndim == 3 and lo.shape[0] <= 8:
                    bits = torch.tensor([(c_pattern >> k) & 1 for k in range(lo.shape[0])],
                                        dtype=torch.bool).view(-1, 1, 1).expand(lo.shape)
                    ch.append(bits)
                else:
                    ch.append(torch.rand(lo.shape, generator=gen) < 0.5)
            struct_cands.append(ch)
        for pat_id in range(5):
            ch = []
            for lo, f in zip(los, floats):
                if f and lo.ndim == 3:
                    _, H, W = lo.shape
                    yy = torch.arange(H).view(1, H, 1)
                    xx = torch.arange(W).view(1, 1, W)
                    if pat_id == 0:
                        m = ((yy + xx) % 2 == 0)
                    elif pat_id == 1:
                        m = (yy % 2 == 0)
                    elif pat_id == 2:
                        m = (xx % 2 == 0)
                    elif pat_id == 3:
                        m = (((yy // 2) + (xx // 2)) % 2 == 0)
                    else:
                        m = (((yy // 4) + (xx // 4)) % 2 == 0)
                    ch.append(m.expand(lo.shape))
                else:
                    ch.append(torch.rand(lo.shape, generator=gen) < 0.5)
            struct_cands.append(ch)
        for ch in struct_cands:
            if state["evals"] >= budget:
                break
            xs = vertex(ch)
            pool.append((run(xs, "structured"), xs))

        # Block-constant random corners (spatially coherent) + random pixel corners
        n_corners = min(budget - state["evals"], max(8, budget // 10))
        for ci in range(n_corners):
            if state["evals"] >= budget:
                break
            ch = []
            for lo, f in zip(los, floats):
                if f and lo.ndim == 3 and ci % 2 == 0:
                    C, H, W = lo.shape
                    bh = int(torch.randint(2, max(3, min(9, H + 1)), (1,), generator=gen))
                    bw = int(torch.randint(2, max(3, min(9, W + 1)), (1,), generator=gen))
                    gh, gw = (H + bh - 1) // bh, (W + bw - 1) // bw
                    grid = torch.rand((C, gh, gw), generator=gen) < 0.5
                    m = grid.repeat_interleave(bh, dim=1).repeat_interleave(bw, dim=2)[:, :H, :W]
                    ch.append(m)
                else:
                    ch.append(torch.rand(lo.shape, generator=gen) < 0.5)
            xs = vertex(ch)
            pool.append((run(xs, "corners"), xs))

        # Phase 3: Multi-step PGD on eager model (logit magnitudes, worst classes, layer energy)
        sens_maps = None
        if model is not None and any(floats) and state["evals"] < budget:
            pgd_budget = min(budget - state["evals"], max(16, budget // 4))
            pgd_start_evals = state["evals"]
            los_d = [lo.to(device=device, dtype=dt) if f else None
                     for lo, dt, f in zip(los, input_domain.dtypes, floats)]
            his_d = [hi.to(device=device, dtype=dt) if f else None
                     for hi, dt, f in zip(his, input_domain.dtypes, floats)]
            spans_d = [(hi - lo) if f else None for lo, hi, f in zip(los_d, his_d, floats)]

            def to_cpu_tuple(cur):
                return tuple(_into_box(x[0].detach().cpu(), lo, hi)[None] if f else b
                             for x, lo, hi, f, b in zip(cur, los, his, floats, base))

            def run_pgd(init_xs, loss_fn, steps=12, eval_every=4):
                cur = [x.to(device).detach().clone() for x in init_xs]
                for step in range(steps):
                    if state["evals"] - pgd_start_evals >= pgd_budget or state["evals"] >= budget:
                        break
                    req = [c.detach().requires_grad_(f) for c, f in zip(cur, floats)]
                    try:
                        with torch.enable_grad():
                            loss = loss_fn(req)
                            f_req = [x for x, f in zip(req, floats) if f]
                            grads = torch.autograd.grad(loss, f_req, allow_unused=True)
                    except Exception:
                        break
                    it = iter(grads)
                    step_scale = 0.25 * (0.85 ** step)
                    nxt = []
                    for c, lo_d, hi_d, sp_d, f in zip(cur, los_d, his_d, spans_d, floats):
                        if not f:
                            nxt.append(c)
                            continue
                        g = next(it)
                        if g is None:
                            nxt.append(c)
                            continue
                        # Mix signed-gradient step (FGSM/PGD) with small noise escape
                        upd = c + (step_scale * sp_d) * torch.sign(g)
                        nxt.append(torch.clamp(upd, lo_d, hi_d).detach())
                    cur = nxt
                    if (step + 1) % eval_every == 0 or step == steps - 1:
                        xs_c = to_cpu_tuple(cur)
                        pool.append((run(xs_c, "pgd"), xs_c))

            # Collect top-magnitude output classes at center and best witness
            centre_xs = clamp_tuple([(lo + hi) / 2 for lo, hi in zip(los, his)])
            top_classes = [state["worst_idx"]]
            try:
                with torch.no_grad():
                    out_c = model(*tuple(x.to(device) for x in centre_xs)).flatten()
                    n_out = out_c.numel()
                    k_top = min(n_out, 6)
                    top_classes += out_c.abs().topk(k_top).indices.tolist()
                    if state["witness"] is not None:
                        out_w = model(*tuple(x.to(device) for x in state["witness"])).flatten()
                        top_classes += out_w.abs().topk(k_top).indices.tolist()
            except Exception:
                n_out = 1
            seen_c = []
            for c_idx in top_classes:
                if c_idx not in seen_c:
                    seen_c.append(c_idx)

            # 3a. PGD maximizing overall output L2 energy & L_inf magnitude from diverse starts
            starts = [centre_xs]
            if state["witness"] is not None:
                starts.append(state["witness"])
            for _ in range(3):
                starts.append(input_domain.sample(1, gen))
            for st_idx, s_xs in enumerate(starts):
                if state["evals"] - pgd_start_evals >= pgd_budget:
                    break
                if st_idx % 2 == 0:
                    run_pgd(s_xs, lambda req: model(*req).flatten().pow(2).sum(),
                            steps=12, eval_every=4)
                else:
                    run_pgd(s_xs, lambda req: model(*req).flatten().abs().max(),
                            steps=12, eval_every=4)

            # 3b. PGD maximizing internal Conv/Linear activation energy (inflates partial sums)
            act_buf = []
            hooks = []
            try:
                for mod in model.modules():
                    if isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Linear)):
                        hooks.append(mod.register_forward_hook(
                            lambda _m, _i, o: act_buf.append(o.pow(2).mean())
                        ))
                if hooks:
                    def act_energy_loss(req):
                        act_buf.clear()
                        out_t = model(*req)
                        return sum(act_buf) + out_t.flatten().pow(2).mean()

                    for s_xs in [centre_xs, state["witness"] or centre_xs,
                                 input_domain.sample(1, gen)]:
                        if state["evals"] - pgd_start_evals >= pgd_budget:
                            break
                        run_pgd(s_xs, act_energy_loss, steps=12, eval_every=4)
            finally:
                for h in hooks:
                    h.remove()

            # 3c. Targeted PGD + signed-gradient vertices for worst-error & top-magnitude classes
            for c_idx in seen_c[:8]:
                if state["evals"] - pgd_start_evals >= pgd_budget:
                    break
                for sign in (1.0, -1.0):
                    if state["evals"] - pgd_start_evals >= pgd_budget:
                        break
                    s_xs = state["witness"] if (sign > 0 and state["witness"] is not None) \
                        else centre_xs
                    run_pgd(s_xs, lambda req, ci=c_idx, sg=sign: sg * model(*req).flatten()[ci],
                            steps=8, eval_every=4)

            # 3d. Signed-gradient vertex jumps at center & best witness (fast 1-step corners)
            for base_xs in [centre_xs, state["witness"]]:
                if base_xs is None or state["evals"] >= budget:
                    continue
                req = [x.to(device).detach().requires_grad_(f) for x, f in zip(base_xs, floats)]
                try:
                    with torch.enable_grad():
                        out = model(*req).flatten()
                        f_req = [x for x, f in zip(req, floats) if f]
                        target_cs = list(dict.fromkeys([state["worst_idx"]] + seen_c[:6]))
                        grads = []
                        for c_idx in target_cs:
                            if c_idx < out.numel():
                                grads.append(torch.autograd.grad(
                                    out[c_idx], f_req, retain_graph=True, allow_unused=True))
                except Exception:
                    grads = []
                for gi, gr in enumerate(grads):
                    if gi == 0 and base_xs is state["witness"]:
                        # Cache sensitivity map from worst_idx at best witness for hill climbing
                        it_s = iter(gr)
                        sens_maps = []
                        for lo, f in zip(los, floats):
                            gk = next(it_s) if f else None
                            if gk is not None:
                                sm = gk[0].detach().abs().cpu().double()
                                ssum = float(sm.sum().item())
                                sens_maps.append((sm / ssum) if ssum > 0 else None)
                            else:
                                sens_maps.append(None)
                    for sign in (1.0, -1.0):
                        if state["evals"] >= budget:
                            break
                        it = iter(gr)
                        choose = []
                        for lo, f in zip(los, floats):
                            gk = next(it) if f else None
                            choose.append(torch.zeros(lo.shape, dtype=torch.bool) if gk is None
                                          else (sign * gk[0].cpu() > 0))
                        xs = vertex(choose)
                        pool.append((run(xs, "gradient"), xs))

        # Phase 4: Directed SPSA + Sensitivity-Guided + Patch/Channel + ULP Hill Climbing
        pool.sort(key=lambda t: -t[0])
        fronts = [[e, tuple(x.clone() for x in xs)] for e, xs in pool[:6]]
        climb_start = state["evals"]
        climb_total = max(1, budget - climb_start)
        k = 0
        while state["evals"] < budget and fronts:
            fr = fronts[k % len(fronts)]
            prog = (state["evals"] - climb_start) / climb_total
            move = k % 5
            k += 1

            if move == 0 and state["evals"] + 2 <= budget:
                # Black-box 2-point SPSA directly on |out1 - out2|
                alpha_frac = 0.15 * (0.002 ** prog)
                dirs = []
                plus_vals, minus_vals = [], []
                for x, lo, hi, f in zip(fr[1], los, his, floats):
                    if not f:
                        dirs.append(None)
                        plus_vals.append(None)
                        minus_vals.append(None)
                        continue
                    u = torch.where(torch.rand(lo.shape, generator=gen) < 0.5, 1.0, -1.0)
                    # Optionally sparsify direction half the time
                    if k % 2 == 0:
                        u = u * (torch.rand(lo.shape, generator=gen) < 0.15).double()
                    step = alpha_frac * (hi - lo) * u
                    x64 = x[0].double()
                    dirs.append(step)
                    plus_vals.append(x64 + step)
                    minus_vals.append(x64 - step)
                x_p = clamp_tuple(plus_vals)
                x_m = clamp_tuple(minus_vals)
                e_p = run(x_p, "climb_spsa")
                e_m = run(x_m, "climb_spsa")
                best_e, best_x = (e_p, x_p) if e_p >= e_m else (e_m, x_m)
                if e_p != e_m and state["evals"] < budget:
                    sg = 1.0 if e_p > e_m else -1.0
                    step_vals = [x[0].double() + (2.0 * sg) * d if f else None
                                 for x, d, f in zip(fr[1], dirs, floats)]
                    x_s = clamp_tuple(step_vals)
                    e_s = run(x_s, "climb_spsa")
                    if e_s > best_e:
                        best_e, best_x = e_s, x_s
                if best_e >= fr[0]:
                    fr[0], fr[1] = best_e, best_x
                continue

            new = []
            for idx_in, (x, lo, hi, dt, f) in enumerate(
                    zip(fr[1], los, his, input_domain.dtypes, floats)):
                if not f:
                    new.append(x)
                    continue
                x0 = x[0].clone()
                if move == 1:
                    # Coherent spatial patch / channel mutation (or contiguous slice)
                    if lo.ndim == 3:
                        C, H, W = lo.shape
                        ph = int(torch.randint(1, max(2, H // 2 + 1), (1,), generator=gen))
                        pw = int(torch.randint(1, max(2, W // 2 + 1), (1,), generator=gen))
                        r0 = int(torch.randint(0, max(1, H - ph + 1), (1,), generator=gen))
                        c0 = int(torch.randint(0, max(1, W - pw + 1), (1,), generator=gen))
                        ch_sel = int(torch.randint(0, C + 1, (1,), generator=gen))
                        mode_p = int(torch.randint(0, 3, (1,), generator=gen))
                        slc = (slice(None) if ch_sel == C else ch_sel,
                               slice(r0, r0 + ph), slice(c0, c0 + pw))
                        if mode_p == 0:
                            x0[slc] = hi[slc].to(dt)
                        elif mode_p == 1:
                            x0[slc] = lo[slc].to(dt)
                        else:
                            t_r = float(torch.rand(1, generator=gen))
                            x0[slc] = (lo[slc] + t_r * (hi[slc] - lo[slc])).to(dt)
                    else:
                        n_el = x0.numel()
                        span_s = int(torch.randint(1, max(2, n_el // 4 + 1), (1,), generator=gen))
                        st_s = int(torch.randint(0, max(1, n_el - span_s + 1), (1,), generator=gen))
                        xf, lof, hif = x0.reshape(-1), lo.reshape(-1), hi.reshape(-1)
                        if float(torch.rand(1, generator=gen)) < 0.5:
                            xf[st_s:st_s + span_s] = hif[st_s:st_s + span_s].to(dt)
                        else:
                            xf[st_s:st_s + span_s] = lof[st_s:st_s + span_s].to(dt)
                    new.append(_into_box(x0, lo, hi)[None])
                elif move == 2 and sens_maps is not None and sens_maps[idx_in] is not None:
                    # Sensitivity-guided boundary flip on highest-|grad| coordinates
                    sm = sens_maps[idx_in].reshape(-1)
                    n_pick = max(1, int(sm.numel() * (float(torch.rand(1, generator=gen)) * 0.05 + 0.002)))
                    inds = torch.multinomial(sm.clamp(min=1e-12), min(n_pick, sm.numel()),
                                             replacement=False, generator=gen)
                    xf, lof, hif = x0.reshape(-1), lo.reshape(-1), hi.reshape(-1)
                    choose_hi = torch.rand(inds.shape, generator=gen) < 0.5
                    xf[inds] = torch.where(choose_hi, hif[inds], lof[inds]).to(dt)
                    new.append(_into_box(x0, lo, hi)[None])
                elif move == 3:
                    # Sparse random resample or boundary push
                    frac = float(torch.rand(1, generator=gen)) * 0.1 + 0.002
                    pick = torch.rand(lo.shape, generator=gen) < frac
                    if float(torch.rand(1, generator=gen)) < 0.5:
                        val = (lo + torch.rand(lo.shape, dtype=torch.float64, generator=gen)
                               * (hi - lo)).to(dt)
                    else:
                        val = torch.where(torch.rand(lo.shape, generator=gen) < 0.5, lo, hi).to(dt)
                    new.append(_into_box(torch.where(pick, val, x0), lo, hi)[None])
                else:
                    # ULP micro-perturbation (1..8 ulps via nextafter)
                    frac = float(torch.rand(1, generator=gen)) * 0.08 + 0.002
                    pick = torch.rand(lo.shape, generator=gen) < frac
                    val = x0.clone()
                    up = torch.rand(lo.shape, generator=gen) < 0.5
                    inf = torch.tensor(float("inf"), dtype=dt)
                    for _ in range(int(torch.randint(1, 9, (1,), generator=gen))):
                        val = torch.where(up, torch.nextafter(val, inf),
                                          torch.nextafter(val, -inf))
                    new.append(_into_box(torch.where(pick, val, x0), lo, hi)[None])
            new = tuple(new)
            e = run(new, "climb")
            if e >= fr[0]:
                fr[0], fr[1] = e, new
    if not return_details:
        return state["best"]
    return {"max_abs_error": state["best"], "uniform_max": state["uniform"],
            "phase": state["phase"], "evals": state["evals"], "seed": seed,
            "witness": state["witness"]}
