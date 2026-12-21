# Diffusion Models for Image Generation

- **Category:** AI Model
- **Language:** Python (Standard Library only)
- **Built from:** [Build Your Own X](https://github.com/codecrafters-io/build-your-own-x) ([Build your own AI Model](https://github.com/codecrafters-io/build-your-own-x#build-your-own-ai-model))
- **Original Tutorial:** [Hugging Face Diffusion Models Course (Unit 1/3)](https://huggingface.co/learn/diffusion-course/en/unit1/3)

A pure-Python Denoising Diffusion Probabilistic Model (DDPM) built from scratch using only the Python standard library. This repository follows an incremental build covering the synthetic 8x8 image dataset, forward/reverse noise scheduler, sinusoidal time embeddings, spatial UNet-lite denoiser with analytical backpropagation and Adam, and ancestral reverse sampling.

## Current Progress

- Synthetic 8x8 dataset generator (`cross` and `box` patterns normalized to `[-1, 1]`), ASCII image renderer, and cosine similarity helper.
- `DDPMScheduler` with linear and cosine beta schedules, closed-form forward diffusion `q_sample`, SNR tracking, and reverse posterior `step_reverse` with `x_0` clipping.
- Sinusoidal timestep positional encoding (`sinusoidal_embedding`) and 3x3 spatial neighborhood smoothing (`box_blur_2d`) in `ddpm/features.py`.

## How to Run

```bash
python main.py
```

## Running Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
