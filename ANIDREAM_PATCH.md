# AniDream training features for Anima Standalone Trainer

These changes build on upstream commit `7f5c336`. The main implementation files are
`training-ui/server.js`, `training-ui/public/index.html`, `training-ui/public/js/app.js`
and `networks/lora_anima.py`. Search for `[AniDream patch]` to locate the original additions.

## 1. Choose a base model for each job

In **Network → Base Model (DiT) for this job**, leave the field empty to use the global
DiT. To select a different model, use the picker or enter its full path.

The picker looks for large `.safetensors` files (over 1 GiB) in the global DiT directory
and the scan directories under **Global Settings → Application**. It checks each directory
and one level of subdirectories. The job stores the selection as `dit_path` under
`[model_override]` in `config.toml`. Training and sample generation use this model.
If the file is missing, correct the path or clear the override before starting.

## 2. Settings that accept zero

| Setting | Meaning of zero |
| --- | --- |
| Text Encoder LR | Preserve an explicit zero when reopening the job. |
| Network Alpha | Use the network dimension. Fractional values are also accepted. |
| Save Every N Epochs / Steps | Save only the final model. The server omits the interval to avoid division by zero. |
| Max Grad Norm | Disable gradient clipping. |

## 3. Advanced Anima LoRA settings

Open **Network → Advanced (Anima LoRA)**. The UI stores these options in
`network_args` and populates the corresponding controls when loading an existing job.

- **Blocks to Train** accepts ranges such as `14-27` in `train_block_indices`.
- Set separate ranks for self-attention, cross-attention, MLP and modulation with
  `self_attn_dim`, `cross_attn_dim`, `mlp_dim` and `mod_dim`. Zero skips that layer type.
- **LoRA+** sets `loraplus_lr_ratio`. A UNet-only ratio stays scoped to the UNet.
- **Rank Dropout** must be at least zero and less than one. **Module Dropout**
  controls how often the trainer skips a whole adapter module.
- **Train LLM Adapter** sets `train_llm_adapter=True`.

## 4. Memory and validation

- **FP8 Base Model** is experimental and available for adapter training only.
  Memory savings depend on the model and hardware.
- Use **Validation Split** and **Validate Every N Steps** to track validation loss in TensorBoard.
- Flash Attention requires the `flash-attn` package.

## 5. Disk Usage & Cleanup

Review the space used by checkpoints, optimizer states and samples in the test generation area.
Check **Keep** beside every checkpoint you want to retain. The final and latest numbered
checkpoints are selected by default. You can also remove older step states.

The latest usable state has a separate deletion control. Removing it may prevent automatic
resume. Check the job name and file list before confirming permanent deletion.
Cleanup is unavailable while the job runs.

## 6. Network types

Choose **Network → Advanced → Network Type**. Standard LoRA is the default.
The other choices set `algo=lokr`, `algo=loha` or `algo=dora` in `network_args`.

| Adapter | Starting point | Weight keys |
| --- | --- | --- |
| LoKr | For a character dataset in one style, try factor 8–16 or -1 for automatic selection. | `lokr_w1` with `lokr_w2` or `lokr_w2_a` and `lokr_w2_b` |
| LoHa | For detailed styles, try rank 8–16 and monitor samples for overfitting. | `hada_w1_a`, `hada_w1_b`, `hada_w2_a`, `hada_w2_b` |
| DoRA | Learns a separate magnitude. Set Network Dropout to zero. | LoRA weights plus `dora_scale` |

Test Generation supports these adapters. Use plain LoRA for TP/SP and Rank Dropout.
LoRA+ supports LoRA and DoRA. Weight-norm clipping is unsupported for LoHa and LoKr.

## 7. Presets and step calculator

1. In **Training**, select a goal under **What are you training?**. Presets cover styles,
   characters, objects and concepts. Use **Base already knows it** when the base model
   already recognizes your trigger. This reduces the epoch and step targets and, where
   applicable, the rank and alpha.
2. **Apply preset** sets the adapter type, rank, alpha, flow shift and learning rate.
   Prodigy and DAdapt retain their learning rate. Review the captioning guidance before training.
3. **Count** scans the folders on the Dataset tab, applies repeats, skips regularization
   subsets and reports missing captions using the configured extension. You can also
   enter the total manually. The local endpoint is `POST /api/count-images`.
4. Check the epochs and recommended steps. **Fill in steps** switches to step scheduling
   and fills in **Max Steps**, the save interval and the sample interval. Review and save the job.

```text
effective batch = batch size × gradient accumulation × data replicas
steps ≈ images including repeats × epochs / effective batch
```

DDP uses the selected replica count. TP/SP counts as one replica. The calculator rounds
to multiples of 50 and applies the preset limits using the effective batch. The save interval
is about one eighth of the run. The sample interval targets one sixth with a minimum of
250 steps, capped at roughly one quarter of the run rounded to 50. A 50-step run therefore
samples every 50 steps.

## 8. Sequential training queue

Use **+ Queue** beside **Train** to save pending changes and add the current job.
In the Jobs sidebar, choose **Start**. If training is already running, the queue waits.
After a job finishes, the queue normally waits about eight seconds for GPU memory to clear.

- **Pause** lets the current job finish and holds pending jobs.
- Use the arrows to reorder jobs, **×** to remove one or **Clear** to remove all waiting jobs.
- **Stop on error** pauses the queue after a nonzero exit code.
- **Stop** on a job started by the queue also pauses the queue.
- Pending jobs persist in `training-ui/queue.json`. After a server restart, press **Start** to continue.

The server exposes `GET /api/queue` and `POST /api/queue/{add,remove,move,clear,start,pause,options}`.
