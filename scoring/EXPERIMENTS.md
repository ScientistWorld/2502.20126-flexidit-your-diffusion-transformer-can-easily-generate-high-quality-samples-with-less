# Experiment Overview

## t2i_quality_at_reduced_compute

Tests the central text-to-image claim: whether a system can generate images from the fixed caption benchmark with much lower denoising compute while remaining competitive with the full-compute reference on distributional quality and text alignment. This experiment exists to measure the benefit side of the paper's image-generation claim and must always be interpreted together with the quality-preservation constraint metrics.

## t2i_quality_preservation

Tests whether reduced text-to-image compute preserves the properties users care about in the full-compute model. It checks that improved efficiency is not obtained by sacrificing image fidelity, prompt alignment, or VQA-based text faithfulness.

## imagenet_quality_preservation

Tests class-conditioned image fidelity under the standard ImageNet generation benchmark. This establishes whether the system remains competitive with the full-compute class-conditioned generator when evaluated with a large sample count and a standard distributional metric.

## human_equal_compute_preference

Tests whether high-resolution image outputs are perceptually competitive against a baseline that uses a similar compute budget in a simpler way. This experiment captures human-facing quality differences that may not be fully reflected by automatic metrics.

## video_quality_at_reduced_compute

Tests whether the same efficiency goal transfers from still images to text-conditioned video generation. The purpose is to evaluate whether lower denoising compute can preserve video quality, temporal behavior, and prompt consistency under a standard video benchmark.
