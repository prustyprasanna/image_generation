# HIGVA: Hybrid AI Image Generation & Validation Algorithm

HIGVA is a self-evaluating image pipeline that:
1. **Generates** an image from a prompt.
2. **Detects** realism/artifacts with heuristic metrics.
3. **Improves** generation hyperparameters via feedback.
4. Repeats until a target realism score is reached.

## Why this is different
Most image pipelines stop after generation. HIGVA adds an explicit validation stage and closes the loop with automatic parameter adaptation.

## Algorithm

### Generation module
- Prompt-conditioned latent seed (`SHA-256(prompt, seed)`).
- Structured synthesis using sinusoidal fields + controlled stochastic texture.
- Palette anchoring from prompt hash for semantic consistency.
- Denoising by box blur based on `denoise_strength`.

### Detection module
Each generated frame is scored on:
- **Entropy** (information richness of luminance histogram).
- **Edge continuity** (whether edges form coherent structures).
- **Saturation balance** (natural color intensity distribution).
- **Blockiness penalty** (compression-like artifact estimator).

A weighted realism score in `[0, 100]` is computed.

### Feedback controller
On each iteration, HIGVA updates:
- `detail_boost`
- `cfg_scale`
- `palette_smoothness`
- `denoise_strength`

Adjustments are metric-specific and bounded.

## Usage

```bash
python3 higva.py \
  --prompt "portrait of a person in natural daylight" \
  --seed 42 \
  --target-score 80 \
  --max-iters 6
```

Outputs:
- Iteration images as `.ppm` in `outputs/`.
- Full run report in `outputs/higva_report.json`.

## Pipeline output format
The report contains per-iteration:
- generator parameters,
- detection metrics,
- realism score,
- image path.

This makes the process auditable and easy to plug into larger workflows.
