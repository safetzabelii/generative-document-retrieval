# Generative Document Retrieval

Safet Zabeli · Information Retrieval

Qwen3-0.6B generates document IDs. The final pipeline uses hierarchical semantic IDs and reranks 100 candidates with MiniLM. The paper compares this pipeline with original IDs, T5 and two BM25 baselines.

Run commands from the repository root. Use `./run.sh --help` to list commands and `./run.sh COMMAND --help` for options.

## 1. View saved results

```bash
./run.sh
```

Requires Python 3 only. Prints the saved Study and Test scores without loading the dataset or models.

## 2. Reproduce the analysis on CPU

```bash
./install.sh
./run.sh tests
./run.sh check
./run.sh reproduce
```

The course server uses the shared IR26 directory and your netstore automatically. Elsewhere, set `IR_DATA_DIR` and `IR_PROJECT_STORAGE` or use `data/raw` and `artifacts`. Include the official `Test_paper_qrels.tsv` in the data directory.

`reproduce` runs three commands. Each also works separately with `./run.sh`.

- `analysis` rebuilds the Study table from saved reports, rescores five Test rankings and writes paired tests and examples to `results/analysis/final/`.
- `significance` compares original IDs, semantic IDs and reranking on Study using saved per-query scores.
- `checks` verifies candidate overlap, recall and oracle rankings on Test.

To rebuild BM25, run `./run.sh bm25 --fields full --split Study`. Repeat with `abstract` and with `--split Test`. Study is scored automatically. For Test, use the new run path in the scoring command below. Use `--rebuild` after changing the collection.

## 3. Reproduce the neural experiments on CUDA

The recorded environment used Python 3.12 and CUDA 12.6. On other servers, set `IR_PROJECT_STORAGE` before running these steps. Checkpoints are external. Use a fresh output directory for each ID build. Replace paths in angle brackets with the paths printed by the preceding stages.

```bash
./install.sh --cuda
./run.sh check --gpu
./run.sh prepare
IDS="${IR_PROJECT_STORAGE:-$HOME/netstore1/generative-document-retrieval}/semantic_ids_reproduction"
./run.sh build-semantic --recorded --output "$IDS"
./run.sh train-semantic --semantic-data "$IDS" --passes 3
```

Use `--recorded` to verify and reuse the paper mapping. Omit it to embed and cluster the collection again. Always evaluate with the mapping saved in the checkpoint.

```bash
CKPT="<semantic pass 3 checkpoint>"
QRELS="<path to Test_paper_qrels.tsv>"
./run.sh evaluate-semantic --checkpoint "$CKPT" --split Study
./run.sh rerank --split Study --candidates "<Study run directory>"
./run.sh evaluate-semantic --checkpoint "$CKPT" --split Test --qrels "$QRELS"
./run.sh rerank --split Test --candidates "<Test run directory>" --qrels "$QRELS"
```

Fresh runs use timestamped directories. The analysis commands above read the paper's saved runs.

### Baselines and supporting experiments

- **T5** — Run `./run.sh train-t5 --passes 3`, then `./run.sh index-t5 --checkpoint "$T5" --passes 10` from epoch 3. Run `./run.sh evaluate-t5 --checkpoint "$T5"` for each checkpoint.
- **Original Qwen** — Run `./run.sh train-qwen --passes 3`. Set `QWEN` to pass 3. Use `./run.sh evaluate-qwen --checkpoint "$QWEN"` for Study and `./run.sh generate-test --checkpoint "$QWEN"` for unscored Test rankings. Use `rerank --split Study` on the Study run.
- **Training mix** — Continue pass 3 with `./run.sh train-qwen --mode documents --resume "$QWEN" --passes 3`, then pass 6 with `./run.sh train-qwen --mode recovery --resume "$PASS6" --passes 1`. Run `evaluate-qwen` and `diagnose-qwen` with `--checkpoint` for passes 3, 6 and 7.
- **Teacher pilots** — For each pass 3 model, evaluate with `--split Train` and run `./run.sh rerank --split Train --candidates "$TRAIN_RUN"`. Use that model's teacher output as `TEACHER`. For semantic IDs, first run `./run.sh prepare-pairs --checkpoint "$CKPT" --teacher-dir "$TEACHER" --output "$PAIRS"`. Run `distill-qwen` or `distill-semantic` with `--checkpoint`, `--teacher-dir`, `--steps 500` and each of `--weight 0` and `--weight 0.1`. Semantic runs also require `--pairs-dir "$PAIRS" --semantic-data "$IDS"`. Evaluate both arms on Study.

To score a new Test run, choose a new output file and set the data paths.

```bash
DATA="${IR_DATA_DIR:-/mnt/netstore1_datasets/IR26}"
QRELS="$DATA/Test_paper_qrels.tsv"
./run.sh score --run "<run.tsv>" --topics "$DATA/Test.json" --qrels "$QRELS" --output scores.json
```

## Layout

- [scripts/run.py](scripts/run.py) launches commands implemented in [src/](src/).
- [config/](config/) records environment versions, training settings, checksums and the ID mapping.
- [results/](results/) contains the paper's saved evidence. [tests/](tests/) contains CPU regression tests.
