# Dataset discovery notebooks

One notebook per dataset the project depends on. They are written for someone
who can read Python but has never worked with DNA data, so each one explains
the biology it needs in plain terms before using it.

Read them in this order. Each ends with an **Act** section listing the
decisions it settles and who is waiting on each.

| Notebook | Dataset | What it gives the project | Downloads |
|---|---|---|---|
| [data_analysis_hg38.ipynb](data_analysis_hg38.ipynb) | the human reference genome | the text our model reads | 11 KB |
| [data_analysis_conservation.ipynb](data_analysis_conservation.ipynb) | phyloP + phastCons | which parts of that text matter, and the competitor we expect to lose to | a few hundred KB |
| [data_analysis_clinvar.ipynb](data_analysis_clinvar.ipynb) | ClinVar | the answers we train on | ~90 MB |
| [data_analysis_eval_sets.ipynb](data_analysis_eval_sets.ipynb) | TraitGym, BRCA1, published competitor scores | what we are judged on, and the context column | a few MB |

Each follows the six phases of Google's Data Analytics framework: Ask,
Prepare, Process, Analyze, Share, Act.

None of them download a full dataset. Between them they cover 3.1 billion
letters of genome, 15 GiB of conservation scores and a 437 MB label file, by
reading file headers, indexes and partial streams instead. The real downloads
happen once, on the cluster, when the corpus is built.

## Running them

```bash
./setup.sh                      # from the repo root
source .venv/bin/activate
jupyter lab notebooks/          # then pick the project kernel
```

They make live network calls to UCSC, NCBI and HuggingFace, so the saved
outputs are a record of what those services returned on the day they ran.
Re-running can give slightly different numbers, most obviously for ClinVar,
which is rebuilt every week.

## `nbtools/`

Shared plumbing, so the notebooks are about the data rather than about HTTP.

- `nbtools/http.py`: requests that retry, HEAD probes, byte ranges, and
  `stream_gzip_prefix` for reading the top of a large `.gz` without storing it.
- `nbtools/bigwig.py`: `RemoteBigWig`, which reads a bigWig file over plain
  HTTP range requests. It exists because `pyBigWig` can only open URLs when
  its C extension was compiled with networking support, and the version pip
  installs usually was not. The conservation notebook walks through the file
  format it reads.

## What they found

Full lists are in each notebook's Act section. The findings that change code:

**The tutorial's conservation download is broken, twice.** The `phyloP241way`
URL returns 404, and the two files it pairs come from different species
alignments. Our loss formula multiplies them together position by position, so
a mismatched pair produces silently wrong training weights and no error. Use
`phyloP470way` + `phastCons470way`. Corrected script written to
`data/conservation/download_conservation.sh`.

**Three problems in `build_variants.py`.** Unrecognised review-status text
silently becomes 0 stars and gets dropped; `chrMT` disappears in a set
comparison instead of an explicit decision; and the mutation-category guesser
can never produce `nonsense` while `missense` swallows splice mutations. That
last one is blocking, because the per-category breakdown is specifically how
we detect a model that only learned the splice pattern. Fixes in
`data/variants/build_variants_corrections.py`.

**Caduceus and HyenaDNA score no better than random on TraitGym.** Both are
candidates for version B of our three-way table, so that comparison has to
rest on the fine-tuned numbers rather than the zero-shot ones. Also worth
knowing before someone spends two days debugging an evaluation harness that
is working correctly.

**Every competitor score we need is already published.** TraitGym ships
per-mutation scores for 60 models, including Evo 2 at 40B parameters, row
aligned to the test set. The whole context column of our results table is a
download, measured into `data/eval/traitgym_baselines.csv`.

**Simple conservation beats the giant models.** Measured on TraitGym
Mendelian: CADD 0.694 and phyloP 0.673 AUPRC, against Evo 2 40B at 0.498, with
random guessing at 0.100.

**Missing conservation data is treated as "unimportant".** A position with no
data, a position measured as unimportant, and a position evolving faster than
chance all receive training weight 0.100. About 3.4% of the genome has no
phyloP data, so this is roughly 100 million positions.
