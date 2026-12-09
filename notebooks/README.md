# Dataset discovery notebooks

One notebook per dataset the project depends on, each following the six phases
of Google's Data Analytics framework (Ask, Prepare, Process, Analyze, Share,
Act). They are written to be read in order, and each ends with an **Act**
section listing the decisions it locks in and who is blocked on them.

| Notebook | Dataset | Role in the project | Downloads |
|---|---|---|---|
| [data_analysis_hg38.ipynb](data_analysis_hg38.ipynb) | GRCh38/hg38 reference genome | the pre-training corpus | 11 KB |
| [data_analysis_conservation.ipynb](data_analysis_conservation.ipynb) | phyloP + phastCons 470-way | per-position loss weights, and the baseline we expect to lose to | a few hundred KB |
| [data_analysis_clinvar.ipynb](data_analysis_clinvar.ipynb) | ClinVar `variant_summary` | the supervised labels | ~90 MB |
| [data_analysis_eval_sets.ipynb](data_analysis_eval_sets.ipynb) | TraitGym, BRCA1 saturation, precomputed baselines | the transfer tests and the context column | a few MB |

None of them download a full dataset. Between them they cover 3.1 Gb of
genome, 16.6 GB of conservation tracks and 437 MB of ClinVar by reading
headers, indexes and prefixes instead. The real downloads happen once, on the
cluster front-end, in week 2.

## Running them

```bash
./setup.sh                      # from the repo root
source .venv/bin/activate
jupyter lab notebooks/          # then select the AAIT Project kernel
```

Every notebook makes live network calls to UCSC, NCBI and HuggingFace, so the
committed outputs are a record of what those services returned on the day they
were run. Re-running may produce slightly different numbers, most obviously for
ClinVar, which is rebuilt weekly.

## `nbtools/`

Shared plumbing, so the notebooks are about the data rather than about HTTP.

- `nbtools/http.py` — retrying requests, HEAD probes, byte ranges, and
  `stream_gzip_prefix` for reading the top of a large `.gz` without storing it.
- `nbtools/bigwig.py` — `RemoteBigWig`, a bigWig reader built on HTTP range
  requests. It exists because `pyBigWig` can only open URLs when its C
  extension was compiled against libcurl, which the usual wheel was not. The
  conservation notebook explains the format it walks.

## What they found

Each notebook's Act section has the full list. The findings that change code:

- **The tutorial's phyloP download URL is a 404.** `phyloP241way` does not
  exist for hg38. The correct pair is `phyloP470way` + `phastCons470way`, and
  they must come from the same alignment because the loss formula multiplies
  them. Corrected script in `data/conservation/download_conservation.sh`.
- **`build_variants.py` has three issues**: unknown `ReviewStatus` strings
  default to 0 stars silently, `chrMT` is dropped by a set-membership miss
  rather than an explicit decision, and the consequence bucketing makes
  `nonsense` unreachable while `missense` absorbs splice variants. The last one
  blocks the per-category reporting the risk analysis requires. Corrections in
  `data/variants/build_variants_corrections.py`.
- **Caduceus and HyenaDNA score at or below random on TraitGym zero-shot.**
  Both are candidates for arm B of the three-way table, so arm B's comparison
  has to rest on the fine-tuned rows, not the zero-shot one.
- **TraitGym ships precomputed scores for every baseline**, including Evo 2 at
  40B. The entire context column of the results table is a download, measured
  in `data/eval/traitgym_baselines.csv`.
- **Conservation beats the large models.** Measured on TraitGym Mendelian:
  CADD 0.694 and phyloP 0.673 AUPRC against Evo 2 40B at 0.498, with a 0.100
  random baseline.
