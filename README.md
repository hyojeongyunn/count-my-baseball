# count-my-baseball

**472 baseballs**, each marked in [`results/answer.jpg`](results/answer.jpg), counted automatically
with no training and no manual correction.

![The answer: one ring per counted baseball](results/answer.jpg)

Asked directly, multimodal LLMs *estimate* the number of small objects. On procedural scenes with
exact counts, the plain answers of Claude Opus 5.5 and Haiku 5.5 miss by 54 % and 40 % on average,
and 39 of the 40 plain answers we collected are multiples of ten. Yet the same models count a small
cell correctly. What is missing
is **where** the baseballs are and **how large** they are. This repository finds both without
labels, then asks only questions small enough to count.

| Method | Error on the scenes | Answer on the target |
|---|---|---|
| Direct question, Opus 5.5 | 54 % | 500–600 |
| Direct question, Haiku 5.5 | 40 % | 600–1500 |
| **Locate → Partition → Count + verify (ours)** | **13 %** | **472**, every mark drawn |

The paper is in [`paper/main.pdf`](paper/main.pdf); its LaTeX source is in `paper/`.

## How it works

1. **Locate** (no annotation, no detector). k-means on the image's own DINOv3 features proposes
   96 crops. The MLLM only *names* the object in each crop, and the 9 crops named baseball become
   the seeds. Cosine similarity to the seeds' mean feature, cut at Otsu's threshold, gives the area.
   Packed balls form a periodic texture, and the first peak of its autocorrelation gives the ball
   spacing *d* (16 px on the target) without detecting a ball.
2. **Partition**. The area is cut into square cells sized by *d* to hold at most *K* balls. *K* is
   the most balls per cell a model counts within tolerance on target-like synthetic cells (6 for
   Opus, 12 for Haiku).
3. **Count**. The MLLM marks one point per baseball whose centre lies in the cell.
4. **Verify**. Every point is named again from a wide view and a close-up, and look-alikes are
   dropped.
5. **Choose the rule** (which passes, how many votes, which verifier) on three procedural scenes
   with exact ground truth, never on the target.

On the scenes, the area holds 99.6–100 % of the baseballs in 36–45 % of the image, and *d* is
within 0.77–1.15 times the true diameter.

## Results

- `results/answer.jpg`: the target at 2x, one ring per mark.
- `results/answer.json`: the count, the rule and all 472 marks in pixels.
- `results/rules.csv`: all 120 rules, with their precision, recall and F1 on the scenes and their
  count on the target.

The scenes barely separate the best rules: the 9 rules within 0.01 F1 of the best give 312–472 on
the target. 472 is the rule picked by the criterion fixed before any scene was scored.

## Reproduce

You need Docker with an NVIDIA GPU (DINOv3 ViT-H+/16 runs in fp16) and an Anthropic API key.

```bash
cp .env.example .env        # set ANTHROPIC_API_KEY
make build && make shell    # PyTorch 2.7.1 + CUDA 12.6, repo mounted at /workspace
```

Inside the container, run the steps in order. Each writes `outputs/<timestamp>_<name>/` with its
config, git hash, every model answer, and a cost ledger (`calls.jsonl`).

```bash
python -m cmb direct        --config configs/direct.yaml          # direct questions on the target
python -m cmb range         --config configs/range.yaml           # reliable range K (and range_clean.yaml)
python -m cmb locate        --config configs/lpc.yaml             # seeds, area, scale, exemplars
python -m cmb gdino         --config configs/lpc.yaml             # area for the LVLM-Count-style baseline
python -m cmb count         --config configs/lpc.yaml --locate outputs/<locate> --model claude-opus-5-5
python -m cmb count         --config configs/lpc.yaml --locate outputs/<locate> --model claude-haiku-5-5
python -m cmb scenes        --config configs/scenes.yaml          # 3 scenes: Locate and 8 counting passes each
python -m cmb direct-scenes --config configs/direct_scenes.yaml   # direct questions on the scenes
python -m cmb select        --config configs/rules.yaml           # score the 120 rules on the scenes, pick one
python -m cmb answer        --config configs/rules.yaml           # apply it to the target
QWEN_HELPER=<path>/qwen3_vl_embedding.py \
  python scripts/embed_probe.py outputs/probe_terrain/emb         # window embeddings for the peaks analysis
```

Later steps read earlier runs by path. The configs point to the runs reported in the paper
(`scenes_run`, `locate_run`, `selection_run`, `target_passes`, and the GroundingDINO `mask:`);
point them at your own runs. All reported runs cost US$128. The answer alone takes about 531 calls
and US$4.14. A budget guard stops a run before it can exceed its `budget_usd`.

`bash scripts/figures/make_all.sh` regenerates every figure, table and number of the paper, and
`results/`, from the runs listed in `paper/runs.yaml`, without calling any model. `make paper`
builds the PDF, and `make test` runs the unit tests (CPU only, no API calls).

## Layout

```
src/cmb/locate/      DINOv3 features, seed map, area, scale; peak analysis; GroundingDINO area
src/cmb/partition/   cells sized by the scale, query image of one cell
src/cmb/count/       naming and exemplars, cell queries, reliable range K, counting passes,
                     propose -> verify rules, procedural scenes and rule selection
src/cmb/data/        synthetic cells and procedural scenes with exact ground truth
src/cmb/mllm/        direct questions, Claude client with cost ledger, strict parsing
configs/             one YAML file per command
scripts/             figures, tables and released results; the embedding probe
results/             the answer and every rule's count
paper/               the paper (CVPR format), its figures, tables and run list
data/target/         the image to count
```

## Rules

- Counting is fully automatic. No detection is added, removed, moved or relabelled by hand, and
  the code has no per-image override.
- The target image never trains or tunes anything. Constants are fixed in advance, and every choice
  between rules is made on synthetic data with exact ground truth.
- Invalid model answers stay invalid; they are never repaired or asked again.

License: MIT.
