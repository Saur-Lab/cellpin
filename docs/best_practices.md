# Best Practices

```{image} _static/cellpin_bestpractices.png
:align: right
:width: 220px
:class: no-bg
```

A few recommendations to get the most out of cellpin before you dive in.

## How we recommend using cellpin

cellpin is designed to complement, rather than replace, experimentally measured expression and established image-analysis workflows. Reconstructed expression can be highly useful for denoising, visualization, hypothesis generation, and extending information beyond a targeted spatial panel, but imputed values should be interpreted as model-derived estimates rather than ground truth.

In many applications, the most powerful output of cellpin is the learned cellular representation itself. By integrating information from the spatial panel with a high-quality single cell reference, cellpin can generate embeddings that capture substantially richer biological structure than the measured panel alone. These representations are particularly useful for resolving fine-grained cellular heterogeneity, identifying rare or transitional cell states, and supporting downstream tasks such as clustering, neighborhood analysis, and label transfer.

Similarly, cellpin is not intended to replace dedicated cell-segmentation methods. Its denoising and representation-learning capabilities can make downstream analyses substantially more robust, but the quality of the input cell boundaries still matters.

## Reference data

We recommend using at least **20,000 reference cells** for reliable imputation. In our experience, cellpin performs well with a wide range of scRNA-seq reference datasets, but **10X Chromium Flex data** tends to yield the best results, likely due to its high sensitivity and high capture efficiency across diverse cell types. As a general rule: the better the reference, the better the spatial reconstruction.

## Batch size for large atlases

When training against large-scale cell atlases, consider increasing the batch size to **512 or 1024**. The default batch size is optimized for typical reference sizes, but larger batches give the SNN-loss more within-batch diversity to work with, which improves training stability at scale.

## Default parameters

Default parameters have been shown to work robustly across a broad range of tissue types and spatial platforms. That said, they are a starting point, and if results are not as expected it is worth exploring the learning rate, number of epochs, loss weights, or `distillation_mode`. The [API reference](api.md) documents all tunable parameters.

## Integer counts for denoised expression

We strongly recommend setting `return_int=True` when retrieving reconstructed expression profiles. This rounds the output to integer counts, making the denoised matrix directly compatible with tools that expect raw-count-like input, including differential expression methods, trajectory inference, and most standard Scanpy/Seurat workflows. However, we advice to be careful when interpreting down-stream results based on purely imputed values.

## Accounting for batch effects

If your reference contains strong batch effects, make use of the `batch_key` parameter during setup. Passing a batch annotation allows cellpin to account for technical variation during training and typically leads to cleaner cell-type assignments and more accurate expression reconstruction.

## Working with many slides

If you combine several spatial samples and the **embedding** is what you are after (clustering, neighbour graphs, UMAPs), compare it with and without batch correction. [`model.batch_correct()`](api.md) adds a corrected embedding, `obsm["X_cellpin_bc"]`, next to the original `obsm["X_cellpin"]`:

```python
model.batch_correct(dataloader, sp_adata, batch_key="sample")  # obs column with the slide or sample
```

Keep the corrected version only if slides separate for technical reasons in `X_cellpin` and known cell types stay distinct after correction. Batch correction can also hide subtle biological differences. See the [batch correction tutorial](notebooks/batch_correction.ipynb).

This does not matter for reconstruction: `batch_correct` leaves the model unchanged, so imputed and denoised expression stay the same.

## Inspect label transfer results

Label transfer results are only as good as the reference and the biological similarity between reference and query. As with any label-transfer method, accuracy can vary by dataset, tissue, and cell-type composition. We recommend always inspecting the assigned labels (e.g. against known marker genes or spatial context) before using them in downstream analyses.

## Reading the loss curves

`model.pl.losses()` is a quick sanity check after training. Two things help you read it correctly.

**It shows Stage 2.** Training runs in two stages: Stage 1 pretrains the full-gene VAE on the reference, Stage 2 distills the panel encoder against it. After `fit()`, `pl.losses()` reads the Stage 2 log. To inspect Stage 1, pass its log directory via `log_path=`.

**Flat or shaky curves are usually fine.** When the panel already carries most of the reference signal, Stage 1 has done the job and Stage 2 only fine-tunes, so the curve flattens. Jagged curves are often just a narrow y-axis, so check the value range first.

Use the plot to rule out real problems (divergence, `NaN`s, a steadily climbing loss), then judge the model on what matters: imputation correlation on panel genes, known markers behaving as expected, and whether the embedding separates the cell types you expect.

## Sharper reconstructions

If reconstructions look over-smoothed (e.g. cells of the same type losing fine-grained heterogeneity), try a free-bits floor on the KL term via `kl_free_bits`. This isn't a guaranteed fix and the best value is dataset-dependent, but it's worth a small sweep — in our own tests `2.0` sharpened panel-gene reconstruction noticeably without hurting accuracy.

```python
model = cellpin.CellPin(sc_dataset, config={"kl_free_bits": 2.0})
model.fit(sc_dataset, checkpoint_monitor="val_reconst_loss")
```

When using the KL floor, set early stopping to monitor the reconstruction loss (`checkpoint_monitor="val_reconst_loss"`) instead of the default `val_loss`. With the floor, the KL part of `val_loss` cannot drop below the floor, so the total validation loss is no longer a reliable stopping signal.

## Getting the most out of cellpin

Feed reasonably well-segmented cells into cellpin. While cellpin significantly helps denoise expression data, it is not, per se, a segmentation method. We recommend either using **10x Genomics' multi-stain segmented cells** or running a dedicated image-based segmentation algorithm before feeding data to cellpin. We had the best experience with **Cellpose**-segmented data.
