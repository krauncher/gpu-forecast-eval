# gpu-forecast-eval — reference for coding agents

**This stand measures the quality of Krauncher's forecast. It does not execute
code.** Tasks are never submitted to a GPU, and the stand is not a way to run
them: it only checks the analyzer's pre-run forecast of a task against
reference values. For a task it asks the analyzer for two answers and compares
each with a reference value:

1. **Assay (passport)** — the work on the reference card, RTX PRO 6000
   Blackwell: `work.reference_sec` (whole task, seconds) and
   `requirements.min_vram_gb`.
2. **Ladder** — for every GPU, `compute_ratio`: the compute phase on that GPU
   over the compute phase on the reference card. Other phases (warmup,
   download, setup) do not depend on the GPU and are not in the ladder.

The analyzer reads the task's source code and the call arguments; it does not
execute them. The task code therefore does not need to run anywhere, its data
need not be downloaded, and no GPU time is spent. Do not add code that submits
or executes the task.

Client API reference: https://github.com/krauncher/krauncher/blob/main/AGENTS.md

---

## Deploy

```bash
git clone https://github.com/krauncher/gpu-forecast-eval.git
cd gpu-forecast-eval
./setup.sh                 # clones the krauncher client into client/, installs it into .venv
cp .env.example .env       # then set KRAUNCHER_API_KEY=cas_...
```

- Python 3.11+ and `git`.
- The API key comes from https://krauncher.com → Account → API Keys. Ask the
  user for it; never invent or search for one.
- The ladder needs **ladder access** on the account. It is not public: the user
  requests it from admin@krauncher.com with the account's email. Without it a
  run stops at the ladder with
  `KrauncherError: Ladder access is not enabled for this account.`
- `./setup.sh <ref>` pins the client to a branch, tag or commit.

## Run

```bash
.venv/bin/python run.py <task> [--service krauncher]   # <task> = <source>/<task>, as tasks/<source>/<task>.json
```

Output: reference / service pairs on stdout, and
`results/<service>/<task>_<UTC time>.json` with the normalised forecast:
`version` (Krauncher: `calibration_id`, client commit), `fields` (the stand's
fields: workload_type, mode, precision, ..., reference_sec, min_vram_gb,
compute_ratio per GPU), `raw` (the service's answer as received: assay,
ladder) and `request` (task options and arguments).
**Never edit or delete a result file**: its UTC time and `calibration_id` prove
the forecast predates the runs it is compared with. Run again for a new one.
`results/` is not tracked by git; do not commit result files.

Report over all tasks: `.venv/bin/python report.py [--service <name>] [--version <id>] [--out DIR]`
→ `report.json`, `report.md`, `report.html` (latest result per task; comparison rules and
status thresholds in `scoring.py`, shared with `run.py`).

Errors:

| Message | Meaning |
|---|---|
| `Missing API key` | `.env` has no `KRAUNCHER_API_KEY` |
| `Ladder access is not enabled for this account.` | ladder not granted (see Deploy) |
| `AssayOutdated` | the analyzer was recalibrated between assay and ladder: run again |
| `Analyzer failed and CU estimation is unavailable` | the analyzer could not read the task |

---

## Services

A service under test is an adapter in `adapters/` implementing
`ServiceInterface` (`interface.py`): `name`, `capabilities()` (the stand
fields it answers) and `forecast(task)` (its pre-run forecast, normalised to
a `Forecast`, `models.py`). `adapters/__init__.py` registers adapters by name
for `run.py --service`.

## Wrapping your own example as a task

A task is labelled data: its neutral code `tasks/<name>.py` (a plain script
runnable on a GPU machine: the task function, `KWARGS`, models and datasets by
public ids, `python tasks/<name>.py` runs it) and its description
`tasks/<name>.json` (the expected forecast, see "The description" below).
Each service takes the task in its own form, a prepared file
`variants/<service>/<name>.py` (by hand, script or LLM from the neutral code;
reviewed and committed). The Krauncher variant `variants/krauncher/<name>.py`
is what the Krauncher adapter submits and needs three names:

```python
"""<What the task is>.

FUNC is the task, OPTIONS the arguments of its @client.task decorator,
KWARGS the arguments of the call.
The expected forecast and its sources are in <name>.json.
"""

OPTIONS = dict(
    timeout=3600,
    data_urls=["hf://datasets/stanfordnlp/imdb", "hf://models/google-bert/bert-base-uncased"],
    pip=["datasets"],
    dataset_size=84,          # MB of input data, when data_urls do not say it
    disk_gb=20,
)

KWARGS = dict(num_epochs=3, batch_size=16)


def train(num_epochs: int = 3, batch_size: int = 16):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification

    ds = load_dataset("/data/stanfordnlp__imdb")
    model = AutoModelForSequenceClassification.from_pretrained(
        "/data/google-bert__bert-base-uncased", num_labels=2).cuda()
    ...
    return {"loss": 0.1}


FUNC = train
```

### FUNC — the task function

- The code the user wants checked, as close to the original as possible: the
  analyzer reads the model, the dataset, batch size, epochs and steps off the
  source. A simplified rewrite is a different task.
- Defined at module top level, **self-contained**: imports and helper
  functions go inside it; no module-level globals or closures.
- Parameters the run depends on (epochs, batch size, sample count, sequence
  length, tokens to generate) should be function parameters: their values
  from `KWARGS` are sent to the analyzer.

### OPTIONS — the `@client.task` arguments

Parameters of the decorator (full table in the client's AGENTS.md):
`timeout`, `data_urls`, `data`, `pip`, `dataset_size`, `disk_gb`,
`stream_stderr`.

- **Do not set `vram_gb`.** It overrides the analyzer's VRAM requirement, and
  that requirement is one of the things under test.
- Do not set `gpu_name` / `gpu_arch`: the ladder covers every GPU.
- Keep the rest of the original example's decorator as it is.

### KWARGS — the call arguments

Keyword arguments of the call, `dict()` for the defaults. Only scalar values
(int, float, bool, str) reach the analyzer.

### The description — `tasks/<name>.json`

The expected classification / assay fields, where they come from, and sets of
measured values:

```json
{
  "task": "<name>",
  "fields": {
    "workload_type": "ai_training", "mode": "training", "framework": "pytorch",
    "precision": "fp16", "params_billions": 0.11, "batch_size": 16, "epochs": 3,
    "dataset_samples": 25000, "seq_len": 256, "cpu_only": false
  },
  "sources": {"classification": "labelled from the task code, <date>"},
  "measurements": [
    {
      "id": "krauncher-calibration-2026", "independent": false,
      "source": "...", "date": "2026-03..2026-09",
      "reference_sec": 143, "reference_sec_note": "...",
      "min_vram_gb": 3.9, "min_vram_gb_note": "...",
      "compute_ratio": {"b200": 0.667, "rtx_6000_blackwell": 1.0}, "compute_ratio_note": "..."
    }
  ]
}
```

| Field | Compared with (Krauncher) | How to obtain |
|---|---|---|
| `fields`: `workload_type`, `mode`, `framework`, `inference_engine`, `precision`, `params_billions`, `batch_size`, `epochs`, `steps`, `dataset_samples`, `seq_len`, `cpu_only` | `assay.workload` (`steps`: `assay.work.steps`) / `assay.requirements.cpu_only`; ok / DIFF (`params_billions` within ±25 %, no precision = fp32); a numeric value off by < 10 % is a warning, not a match | read from the task code: what the task is, not what any service answers. Meanings and the provenance of `steps` / `dataset_samples`: `doc/reference_values.md` |
| `reference_sec` | `assay.work.reference_sec` | whole task, seconds, on RTX PRO 6000 Blackwell |
| `min_vram_gb` | `assay.requirements.min_vram_gb` | peak VRAM of the run, GB |
| `compute_ratio` | ladder `compute_ratio` per `gpu_id`, on the GPU's own part (the host part of the calls, compute phase − `work.gpu_sec`, is flat across cards) | the GPU's own time on the GPU / on the reference card, without download, setup, warm-up and the host part |
| `anchor_compute_sec` | the GPU's own time on `anchor_gpu` (from `work.gpu_sec` and the ladder) | compute time on the anchor GPU, e.g. work / published throughput |
| `call_sec` | the host part: `call_sec[g]` − `anchor_compute_sec` × `compute_ratio[g]` against the forecast range (reference host up to the spread of the whole time: compute phase − `work.gpu_sec` … + (`spread.factor` − 1) × `work.reference_sec`) | per GPU, the published whole call, where the same source also gives the GPU's own time |
| `anchor_time_kind` | `compute_phase`: the source times only the whole call; `anchor_compute_sec` is compared with the whole compute phase (GPU + host on the reference host) | left out otherwise |
| `vram_gb_at_most` | `assay.requirements.min_vram_gb` | an upper bound: the run completed on a card of that memory |

A task can carry several measurement sets (own runs, published results, a
validator's runs); `independent` says whether the set is independent of the
service's calibration. A set measured without the reference card names an
`anchor_gpu`: its ratios are relative to that GPU, and the stand divides each
forecast by the forecast for the anchor. Procedure for new samples,
including published benchmarks: `doc/adding_samples.md`.
`run.py --measurement <id>` picks the set to print
(default: the first); `report.py` reports levels 2–4 per set. Leave out a
value that is not known. `gpu_id` keys are the ladder's own: run the task once
and take them from `raw.ladder.rows[].gpu_id` in the result file.

### DATA_SOURCES — optional

A task that names a registered data source (`OPTIONS["data"]`) lists it so
`run.py` registers it on the account when missing; the analyzer gets the
dataset size from it. A training set defined by a file the code reads (a
file list, a CSV / JSON-lines manifest) is passed as a `krauncher.DataManifest`
argument in `KWARGS`, counted from a copy of the file in `data/` (see the
LJSpeech variants):

```python
DATA_SOURCES = [
    dict(name="food-101", urls=["http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"], size_gb=5.0),
]
```

### Check

```bash
.venv/bin/python -c "from variants.krauncher.<source> import <name> as t; print(t.FUNC.__name__, t.OPTIONS, t.KWARGS)"
.venv/bin/python run.py <source>/<name>
```

Then read `results/krauncher/<name>_<UTC time>.json`: `raw.assay.workload` shows what the
analyzer recognized (model, precision, knobs); a `null` in `knobs` for a value
the code sets means the analyzer did not read it — a finding to report, not a
reason to rewrite the task.

---

## Existing tasks

`tasks/` (with their Krauncher variants in `variants/krauncher/`) holds ten
examples with reference values from Krauncher's own
calibration runs (the data the analyzer is calibrated on, so not an independent
check): `bert_imdb`, `qwen25_7b_lora_alpaca`, `qwen25_7b_gsm8k`,
`qwen25_7b_batched`, `qwen25_7b_long`, `phi3_inference`, `qwen15_inference`,
`bert_batch_inference`, `vit_batch_inference`, `resnet152_food101`. Use them as
templates. Tasks with independent published measurements (Lambda, timm, TensorRT-LLM,
Wan2.1 / Wan2.2, CogVideoX, SDXL) are listed in README.md.

Do not commit `.env`, `.venv/` or `client/`.
