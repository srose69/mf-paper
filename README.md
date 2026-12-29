# MultiFloat: Piecewise-Uniform Number Formats for Low-Precision Inference

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25727245.svg)](https://doi.org/10.5281/zenodo.25727245)

The paper ([`mf.pdf`](mf.pdf)) with its LaTeX source, data and the scripts behind every number, table and figure.

The formats and the exact CPU and CUDA kernels are a separate library, [srose69/mf](https://github.com/srose69/mf). The paper describes the library as of tag [`v1.0`](https://github.com/srose69/mf/tree/v1.0) (commit `b0b124e`); later changes and fixes of the code are in the library.

## Contents

```
mf.tex  refs.bib  mf.pdf        the paper
figs/  tables/                   generated figures and tables (read by mf.tex)
data/                            results of the searches and evaluations (JSON) and the kernel benchmarks (txt)
scripts/                         the generators of figs/, tables/ and data/
make_arxiv.sh                    the arXiv source package
```

Every number in the text is a macro from `tables/*.tex`.

## Build

```
pdflatex mf && bibtex mf && pdflatex mf && pdflatex mf
```

`./make_arxiv.sh` builds `mf-arxiv.tar.gz`: `mf.tex`, `mf.bbl` and exactly the figures and tables the paper reads (the list comes from a LaTeX run). It fails on an undefined reference or citation.

## Reproduce

Requirements: Python 3.12 with the packages of `requirements.txt`; the searches and the BSMF quantizer need PyTorch with a CUDA device.

The evaluation uses [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) at revision `2fc06364715b967f1860aea9cf38778875588b17` (the single file `model.safetensors-00001-of-00001.safetensors`, 1.7 GB, SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`):

```
hf download Qwen/Qwen3.5-0.8B model.safetensors-00001-of-00001.safetensors --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir model
```

Run the scripts from `scripts/`, GPU scripts as `CUDA_VISIBLE_DEVICES=0 python3 ...`. `<M>` is `../model/model.safetensors-00001-of-00001.safetensors`; `--layer` defaults to 11, the layer of the paper. Run the generators first, then `main_ggml.py` (it adds rows to the table of `make_results.py`), then `mk_text.py`, and `fmt_tables.py` last (bold rows, underlined best entries, row order; idempotent).

| script | produces |
|---|---|
| `make_results.py qwen <M>` | Tables 10, 11, 14, 15, 16 (weights: BSMF, MX, NVFP4) |
| `main_ggml.py qwen <M>` | the llama.cpp rows of Table 10 (`ggml_quants.py`: Q4_K, Q8_K) |
| `make_figs.py qwen <M>` | Figures 5 to 8, Tables 12, 13 |
| `unit_table.py`, `q_table.py`, `mk_unit_tex.py`, `figs_unscaled.py qwen` | Tables 8, 21, Figures 1 to 4 |
| `real_unscaled.py qwen <M>` | Table 9 |
| `layer_stats.py qwen <M>` | Table 7 |
| `act_dyn.py` | Table 17 (activation formats; no model) |
| `wa_eval.py qwen <M>` | Table 18, Figure 9 (layer output, W4A16 / W4A8 / W8A8); `--redraw qwen` rebuilds both from `data/wa_qwen.json` |
| `swiglu_one.py qwen <M>`, `mk_swiglu.py qwen`, `fig_swiglu.py qwen` | Tables 19, 20, Figure 10 (SwiGLU chain; `swiglu_defs.py` holds the scheme lists of the three) |
| `q_search4.py <M>` | the step-table search of section 7.3 (console output in `data/q_search4_qwen.txt`; the SQNR moves by about 0.01 dB between GPUs) |
| `range_search.py <M>` | the range of the relative code, section 7.3 (console output in `data/range_search_qwen.txt`) |
| `arith_table.py` | Tables 2 and 4 (accumulator bounds) |
| `mk_bench_tex.py` | Tables 5, 6 and the kernel numbers of section 6, from `data/bench_*.txt` |
| `mk_text.py qwen` | the numbers quoted in the text; after `act_dyn.py` and `wa_eval.py` |
| `mxref.py selftest`, `bsmf_bytes.py selftest`, `gpuq.py selftest` | checks of the reference formats, the byte layout, and the GPU code against the CPU code |
| `crosscheck.py` | an independent decoder of every code of every MF format, against the code list of `tests/dump_codes` of the library |

The kernel measurements in `data/bench_*.txt` come from `tests/bench_bsmf_cuda` (Tesla P4) and `tests/bench_bsmf` (Core i5-14600KF) of the library at tag `v1.0`: MF8-A activations and MF16-A outputs, the `_staticout` files with the static output of the same session, the `_static` files with static activation scales.

## Citation

```bibtex
@misc{mf2026,
  title        = {{MultiFloat}: Piecewise-Uniform Number Formats for Low-Precision Inference},
  author       = {Ivan K.},
  year         = {2026},
  howpublished = {Zenodo},
  doi          = {10.5281/zenodo.25727245}
}
```

## License

Text, figures and tables (`mf.tex`, `figs/`, `tables/`, `mf.pdf`): [CC BY 4.0](LICENSE). Scripts (`scripts/`, `make_arxiv.sh`): [Apache License 2.0](LICENSE-APACHE). `scripts/ggml_quants.py` reimplements the Q4_K and Q8_K quantizers of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT License) from their algorithms; see [`NOTICE`](NOTICE).
