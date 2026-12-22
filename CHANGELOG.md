# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [Unreleased]

## [0.5.0] - 2026-12-22

Existing behaviour is unchanged.

- New `CellPin.batch_correct`: adds a batch-corrected embedding (`obsm['X_cellpin_bc']`) for spatial
  cells, without labels and without changing the model. scVI-style: the pretrained panel-encoder body
  stays frozen, copies of its mean/variance heads are fine-tuned with a new decoder that reconstructs
  the panel counts from the latent and the batch. Defaults: 12 epochs (2 decoder-only), KL weight 2,
  at most 250,000 training cells per epoch, split evenly across batches, with new cells every epoch
  (`max_train_cells=None` uses all cells in every epoch).
- New batch correction tutorial (Xenium v1 vs Xenium Prime 5K), and notes on when to use batch
  correction in the best practices and the agent skill.

## [0.4.0] - 2026-12-04

All new options are off by default; existing behaviour is unchanged.

- `impute` / `embed_and_impute` gain `return_var` (per-cell, per-gene variance of the decoded rate
  across Monte Carlo passes, stored in `layers['imputed_var']`) and `mc_latent_sample`
  (`False` = posterior mean per pass, i.e. masking-only MC). `impute` now exposes `mc_impute`
  (`False` = a single deterministic pass).
- New ablation switches in the model config:
  - `training_mode`: `"two_stage"` (default), `"plain_ae"` (no teacher; panel encoder and decoder
    trained end-to-end) or `"single_stage"` (teacher and student optimised jointly).
  - `library_mode`: `"encoder"` (default, variational library-size encoder) or `"observed_panel"`
    (log total panel count, no library encoder).
  - `lambda_pearson_train`: Stage-2-only Pearson weight (`None` = same as `lambda_pearson`).
  - `freeze_library_train`: keep the Stage-1 library encoder fixed in Stage 2.
- `batch_infer_mode="index:<k>"` decodes all query cells with one fixed reference batch.
- Fix: `fit(freeze_pretrained=True)` now actually freezes the decoder in Stage 2.

- Added the `cellpin` agent skill (`skills/cellpin/`, also shipped in the package as
  `cellpin/skills/cellpin/`): intake checklist, preflight input checker, workflow, best practices
  and troubleshooting for coding agents.
- `tl.label_transfer` gains `sc_layer` / `sp_layer` (default `None` = `.X`) to choose the raw-count
  layer used when `X_cellpin` has to be computed. Previously `.X` was always used, which gave a wrong
  reference embedding when `.X` held normalised values.

## [0.3.0] - 2026-08-21

- Added `kl_free_bits`, an opt-in per-latent-dimension floor on the KL term
  (default `0.0`, unchanged behavior). Useful to ablate (e.g. 2.0) for more granular reconstruction.

## [0.2.0] - 2026-07-29
 
- Significant (>10x) speed up in impute function, specifically
  parallelisation and GPU support for normalisation


## [0.1.1] - 2026-06-10

- Changed to sparse outputs
- Removed dead code

### Added

- Initial release with basic tool, preprocessing and plotting functions

## [0.0.1] - 2026-05-29

### Added

- Initial release with basic tool, preprocessing and plotting functions
