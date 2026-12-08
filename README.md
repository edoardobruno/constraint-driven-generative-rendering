# Constraint-Driven Generative Interior Rendering

**A data-centric workflow connecting computer graphics, controlled synthetic
datasets, and generative image models for architectural visualization.**

How can computer graphics support the training, conditioning, and evaluation of
generative image models through controlled synthetic data?

This project explores that question through an experimental pipeline built
around **3ds Max, V-Ray render elements, and open-weight diffusion models**.
Scene geometry, semantic organization, object and material identities, and
technical render passes become operational assets for dataset construction
and controlled generation.

The workflow brings together:

- **Structured scene data and control maps:** Cryptomatte masks,
  ADE20K-compatible semantic segmentation, depth maps, surface normals, and
  edges.
- **Purpose-built synthetic training datasets:** controlled visual variations
  associated with source images, editing masks, structured captions, and
  traceability metadata.
- **Model adaptation and guided inference:** Stable Diffusion 1.5 and SDXL,
  ControlNet conditioning, LoRA fine-tuning of attention projections in the
  U-Net and text encoders, and custom denoising loops.
- **Comparative evaluation:** a six-scene benchmark combining quantitative
  metrics and rubric-based assessment with a Vision-Language Model, alongside
  comparisons with API-based image editing systems.

The central contribution is an integrated methodology: **using computer graphics
to build the data and explicit constraints with which generative models are
adapted, guided, and evaluated**. The experiments study the relationship between
visual transformation, structural preservation, and image credibility within
a defined interior-editing benchmark.

## Project Presentation

The complete project methodology, pipeline, experiments, and results are
documented in the presentation below.

[![Open the complete project presentation](docs/constraint-driven_generative_rendering_cover.png)](docs/constraint-driven_generative_rendering_presentation.pdf)

**[Open the complete PDF presentation](docs/constraint-driven_generative_rendering_presentation.pdf)**

**[Open the technical documentation PDF](docs/constraint-driven_generative_rendering_theoretical_technical_documentation_ITA.pdf)**

> **Project status:** academic proof of concept. The repository is not a
> production-ready rendering system and does not include the full original input
> and output corpus. Only selected samples and representative artifacts are kept
> in the repository to make the structure and workflow inspectable.

## Research Context And Contribution

The project was developed during the **AI & Data Analytics for Business**
Master's programme at the University of Milano-Bicocca, academic year
2024-2025.

In architectural visualization, an image represents design intent, spatial
relationships, materials, and lighting. Generative variations must therefore
be assessed for their consistency with the project as well as their visual
quality.

The research explores how the information already available in a 3D workflow
can support this control. Scene metadata and render passes provide a common
foundation for synthetic dataset construction, spatial conditioning, model
adaptation, and evaluation.

The experiments compare prompt-only generation, localized inpainting,
semantic and structural conditioning, LoRA-adapted models, and API-based image
editing. The broader workflow is investigated through a controlled
interior-editing case study; its results apply to the documented experimental
conditions and do not establish general performance across arbitrary design
transformations.

### Objectives

The project aims to:

- transform V-Ray render elements into a structured dataset for controlled
  image editing;
- generate accurate edit masks from Cryptomatte object, material, and layer
  information;
- build semantic segmentation maps compatible with ADE20K-based ControlNet
  conditioning;
- generate edge, depth, normal, segmentation, and tile controls for diffusion
  models;
- construct purpose-built synthetic training datasets with controlled
  variations, masks, structured captions, and traceability metadata;
- investigate LoRA adaptation of attention projections in the U-Net and text
  encoders, alongside explicit control of the denoising process;
- compare Stable Diffusion 1.5, Stable Diffusion XL, LoRA-enhanced variants,
  OpenAI Image Edit models, and Google Gemini Native Image Generation models;
- evaluate results with quantitative pixel, color, boundary, and texture
  metrics;
- complement numerical metrics with a qualitative VLM judge based on
  Qwen3-VL;
- aggregate results across multiple interior scenes.

### Key Contribution

The project turns a problem that is often handled empirically and visually into
a repeatable benchmark. It connects four layers that are usually treated
separately:

- **computer graphics data**, extracted from V-Ray and 3ds Max;
- **synthetic training data**, constructed from controlled variations and
  structured annotations;
- **generative model control**, implemented through masks, ControlNet signals,
  LoRA adapters, and API-based image editing;
- **evaluation protocols**, combining quantitative metrics and structured
  perceptual assessment.

This makes the system interpretable and auditable: every generated image can be
linked back to its source render, edit mask, structural controls, prompt,
model configuration, run metadata, and evaluation outputs.

## Methodology Overview

The workflow is organized as a sequence of reproducible stages.

```text
V-Ray / 3ds Max render
    - beauty image
    - EXR render elements
    - Cryptomatte channels
    - scene metadata

Preprocessing
    - EXR to PNG conversion
    - Cryptomatte mask extraction
    - object-mask merge
    - border-mask generation
    - dataset mask assembly
    - ADE20K segmentation map
    - grayscale SDXL segmentation map
    - edge map

Synthetic training data and model adaptation
    - controlled target variations from rendered source images
    - original images, masks, and structured captions
    - traceability manifests and dataset checks
    - LoRA training for SD 1.5 and SDXL
    - checkpoint evaluation and selection

Generative benchmark
    - SD 1.5 + ControlNet
    - SD 1.5 custom denoising loop
    - SD 1.5 + ControlNet + LoRA
    - SDXL + ControlNet
    - SDXL custom denoising loop
    - SDXL + ControlNet + LoRA
    - OpenAI image editing
    - Gemini image editing

Evaluation
    - region metrics
    - color adherence
    - boundary leakage
    - surface texture metrics
    - multi-scene aggregation
    - Qwen3-VL qualitative judge
```

## Scene Data And Control Maps

V-Ray render elements are used as machine-readable information about the 3D
scene. The most important source is Cryptomatte, which stores stable object,
material, and layer identifiers inside EXR channels. These identifiers make it
possible to recover precise masks without manual annotation.

The extracted masks define three operational regions:

- the **edit region**, where the model is allowed to modify pixels;
- the **protect region**, where the original image should remain unchanged;
- the **border region**, used to study edge artifacts and transition quality.

Other scene information and preprocessing outputs supply complementary
conditioning signals:

| Asset | Construction or source | Role in the workflow |
|---|---|---|
| ADE20K-compatible semantic map | V-Ray WireColor output mapped to semantic classes using scene metadata and the ADE20K palette. | Describes the spatial distribution of scene categories for semantic conditioning. |
| Depth map | V-Ray ZDepth data, normalized for the receiving pipeline. | Provides guidance on spatial layout and relative distance. |
| Surface normals | Normal maps used by the configured generation branch. | Provide guidance on surface orientation. |
| Edge map | Aggregated Cryptomatte borders or the edge preprocessing used by the selected branch. | Provides guidance on contours and architectural boundaries. |
| Tile conditioning | Image-based control in the supported configurations. | Supports local detail and visual consistency. |

ControlNet supplies these spatial conditions to the diffusion model alongside
text conditioning. The available controls and their encoding depend on the
model family and selected configuration. The semantic preprocessing includes
the ADE20K RGB map and a separate grayscale representation used by the SDXL
branch.

## Synthetic Dataset Construction

The project treats **synthetic training data as a designed resource**. Rendered
source scenes and their masks support controlled target variations, while
structured captions describe the intended transformation. Dataset manifests
preserve the relationship between scene, source image, target, and instruction.

Two preparation routes are documented:

- **Rendered-variant organization:** `00c_dataset_vray_labels_lora.py` parses
  scene, edited object, action, target, and variant identifiers from filenames,
  then produces LoRA-ready images, captions, and a traceability manifest.
- **Synthetic target generation:** `00d_dataset_vray_wall_generation_repaint.py`
  builds masked color variations from five rendered baseline scenes and a
  dictionary of 300 colors. This produces 1,500 target images associated with
  source scenes, masks, and structured captions. These targets are generated
  through image processing of the renders; they are not individually
  re-rendered with physically simulated material and lighting changes.

`00e_dataset_sanity_check.py` supports dataset validation before training.
Captions use a consistent vocabulary for the domain, edit region, action, and
target attribute, including the `pwarchviz` trigger token. The inference
pipeline reuses this vocabulary to align instructions with the learned adapters.

The implemented training experiment focuses on localized surface-color
variations. Broader material transformations and reference-guided adaptation
remain directions for future work.

## Model Adaptation And Controlled Generation

### LoRA Fine-Tuning

The LoRA branch investigates whether adaptation on the dedicated synthetic
dataset improves task-specific behavior. Pretrained backbone weights remain
frozen, while trainable low-rank adapters specialize selected attention
projections:

- **U-Net:** query, key, value, and output projections (`to_q`, `to_k`, `to_v`,
  `to_out.0`).
- **Text conditioning:** attention projections (`q_proj`, `k_proj`, `v_proj`,
  `out_proj`) in the SD 1.5 text encoder and both SDXL text encoders.

This connects the dataset and caption design to the mechanisms through which
text conditions denoising. Training loss is complemented by checkpoint-level
inference evaluation of the edited and protected regions.

| Stage | Scripts | Purpose |
|---|---|---|
| SD 1.5 adaptation | `08a_train_lora_inpaint_sd15.py`, `08b_infer_lora_inpaint_sd15.py` | Train adapters and evaluate them through inpainting inference. |
| SDXL adaptation | `09a_train_lora_inpaint_sdxl.py`, `09b_infer_lora_inpaint_sdxl.py` | Adapt the U-Net and dual text encoders and run inference. |
| Training analysis | `10_plot_lora_training_and_benchmark.py` | Inspect training behavior and checkpoint benchmark results. |

### ControlNet And Latent-Space Control

ControlNet introduces spatial guidance from the prepared maps. The custom
denoising implementations additionally expose the iterative latent-space
process: at each step, the original latent, noised to the same timestep, is
reinserted outside the edit mask. This explicitly enforces a preservation
constraint during denoising.

The experimental `original_croma` mode introduces a masked chromatic prior
during initialization. Its role is to guide the editable region while retaining
the source image's local shading and structure as far as possible.

### Checkpoint Availability

The repository does not include LoRA checkpoint weights. Full training outputs,
intermediate checkpoints, and large model artifacts are stored externally and
are intentionally not required to understand the pipeline structure, inspect
the methodology, or review the experimental reports.

To reproduce LoRA-based inference, place the required external checkpoint in
the path expected by the corresponding configuration file, or update the LoRA
configuration to point to the local checkpoint location.

## Generative Benchmark

The benchmark compares open-weight diffusion pipelines and black-box API
systems as different ways of controlling an architectural edit.

| Family | Main scripts | Description |
|---|---|---|
| SD 1.5 ControlNet | `06_sd15_CN.py` | Diffusers-native SD 1.5 inpainting with explicit structural conditioning. |
| SD 1.5 custom loop | `06_sd15_ui_loop_CN.py` | A1111-like denoising loop with stronger control over masked and protected regions. |
| SD 1.5 LoRA | `06b_sd15_CN_lora.py` | SD 1.5 ControlNet pipeline enhanced with task-specific LoRA weights. |
| SDXL ControlNet | `07_sdxl_CN.py` | SDXL inpainting with SDXL-compatible structural controls. |
| SDXL custom loop | `07_sdxl_ui_loop_CN.py` | SDXL custom denoising loop with explicit latent handling. |
| SDXL LoRA | `07b_sdxl_CN_lora.py` | SDXL ControlNet pipeline enhanced with task-specific LoRA weights. |
| OpenAI image models | `11a_openai_mask_rgba.py`, `11b_openai_models.py` | API-based image editing with OpenAI Image Edit models. |
| Gemini image models | `12a_gemini_models.py`, `12b_gemini_models_multirun_compare.py` | API-based single-turn and multi-turn editing with Google Gemini Native Image Generation. |

The custom open-weight implementations also explore two control mechanisms
that are useful in localized repainting:

- **latent reinjection outside the mask**, used to improve preservation of
  protected areas during the denoising process;
- **original_croma conditioning**, used to guide color changes while retaining
  scene structure and local visual coherence.

The Stable Diffusion families use centralized configuration files:

- `sd15_config.py` for the SD 1.5 scripts;
- `sdxl_config.py` for the SDXL scripts;
- `Qwen3VL_judge_config.py` for the VLM judge pipeline.

## Quantitative Evaluation

The evaluation system is multidimensional. It avoids reducing image quality to
one opaque score and instead measures separate failure modes that matter in
architectural editing.

| Metric family | Scripts | Purpose |
|---|---|---|
| Region metrics | `13a_prepare_metric_regions.py`, `13b_compute_region_metrics_single.py` | Measures pixel changes in edit, border, and protect regions. |
| Color adherence | `13c_compute_color_adherence.py` | Measures distance from the requested target color in perceptual color space. |
| Surface texture | `13d_compute_surface_texture_metrics.py` | Measures whether high-frequency wall texture is preserved after editing. |
| Aggregation | `13e_aggregate_scene_metrics.py`, `13f_visualize_scene_metrics.py` | Builds scene-level summaries, rankings, plots, and visual panels. |
| Packaging | `14_package_metric_report.py`, `14b_metrics_presentation.py` | Collects selected results into report-ready artifacts. |

The quantitative layer studies:

- how much the target region actually changes;
- how well protected regions remain unchanged;
- whether color leaks across edit boundaries;
- how close the edited area is to the requested target color;
- whether surface texture and microstructure remain plausible.

The multi-scene report summarizes performance across six interior scenes. The
results are intentionally interpreted by metric family: different models can be
strong on different axes, and the benchmark keeps those axes visible instead of
hiding them behind a single universal ranking.

## Qualitative VLM Judge

Pixel-wise metrics are useful but incomplete: a result may have good numerical
scores while still showing visual artifacts, implausible lighting, weak
material realism, or poor professional quality.

For this reason, the project adds a qualitative and perceptual evaluation layer
based on Qwen3-VL-8B-Instruct. The judge receives the original and generated
images and produces rubric-based scores using six independent criteria:

- perceptual localization of the edit;
- global structural preservation;
- local boundary continuity;
- perceptual color correctness;
- surface and microstructural plausibility;
- overall professional archviz credibility.

The judge pipeline is implemented by scripts `15a` to `15f`, which prepare the
manifest, run the VLM, aggregate scores, and generate presentation-ready
summaries.

The qualitative judge is a complement to the quantitative benchmark, not a
replacement for it. Scores are reported separately so that the evaluation
remains interpretable, auditable, and methodologically defensible.

## Future Work

The most relevant future developments include:

- extending the benchmark to additional interior scenes and editing tasks;
- testing further open-weight and black-box generative models;
- strengthening structural conditioning strategies for architectural editing;
- expanding LoRA fine-tuning toward more specific repainting and material-edit
  tasks;
- consolidating the comparison between quantitative metrics and VLM-based
  perceptual evaluation.

In this perspective, the project is not only an experiment on individual
models. It is a methodological base for future research and industrial
workflows at the intersection of computer graphics, computer vision, and
Generative AI for controlled architectural visualization.

## Preprocessing Pipeline

The preprocessing pipeline converts raw renderer output into a dataset that can
be used by generative models and by the evaluation system.

| Step | Script | Purpose |
|---|---|---|
| 00 | `00_export_dataset_3dsmax_script.py` | Exports scene metadata from 3ds Max through `pymxs`. |
| 01 | `01_exr_to_png.py` | Converts V-Ray EXR render elements into PNG files. |
| 02 | `02_generate_masks_from_exr_raw.py` | Decodes Cryptomatte EXR data into per-object, per-material, and per-layer masks. |
| 03 | `03_merge_cryptomatte_node_name.py` | Merges fragmented object masks into semantic object groups. |
| 04 | `04_generate_cryptomatte_borders.py` | Generates border masks around Cryptomatte regions. |
| 05a | `05a_define_mask_dataset.py` | Builds the final dataset masks: edit, protect, and border. |
| 05b | `05b_define_mask_segmentation.py` | Converts V-Ray wire colors into an ADE20K semantic segmentation map. |
| 05b2 | `05b2_define_mask_segmentation_bn.py` | Produces the grayscale segmentation map used by SDXL ControlNet. |
| 05c | `05c_define_mask_edges.py` | Aggregates border masks into a global edge-control map. |

The main dataset unit contains:

```text
dataset_v1/
|-- rgb.png
|-- mask_edit.png
|-- mask_protect.png
|-- mask_border.png
|-- mask_segmentation_ade20k.png
|-- mask_segmentation_bn.png
|-- edge_map.png
`-- sample.json
```

The preprocessing scripts are coordinated by `pipeline_config.py`, which keeps
scene identifiers, frame identifiers, input folders, and output folders aligned
across the whole pipeline.

## Repository Structure

```text
constraint-driven-generative-rendering/
|-- README.md
|-- docs/
|   |-- constraint-driven_generative_rendering_cover.png
|   |-- constraint-driven_generative_rendering_presentation.pdf
|   `-- constraint-driven_generative_rendering_theoretical_technical_documentation_ITA.pdf
|-- input/
|   |-- dataset_mask/
|   |-- dataset_lora_vray_wall/
|   |-- dataset_lora_vray_wall_color300/
|   |-- dataset_varianti_vray/
|   |-- dataset_varianti_vray_lora/
|   `-- render_XX_in/
|-- output/
|   |-- lora/
|   |-- render_01_out/
|   |-- multiscene_report/
|   `-- judge_global/
`-- src/
    |-- ADE20K/
    |-- colors_dictionary/
    |-- notebook/
    |-- pipeline_config.py
    |-- metrics_config.py
    |-- sd15_config.py
    |-- sdxl_config.py
    |-- Qwen3VL_judge_config.py
    `-- requirements.txt
```

## Data Availability

The repository is organized to show the complete project structure, but it does
not include every original input file, generated image, intermediate artifact,
or full experiment output. The full-resolution working corpus is stored
externally.

This keeps the repository easier to inspect and avoids unnecessarily large
GitHub uploads while preserving representative samples, documentation, scripts,
and selected outputs. The `input/` and `output/` folders should therefore be
read as sample folders: they document the expected layout and include selected
examples, not the complete experimental corpus.

### Demonstration Sample And Visual Confidentiality

The public dataset is a small demonstration sample of the original project corpus, derived from commissioned architectural visualization work. Selected input images have been pixelated to reduce fine visual detail while keeping the scenes, composition, and overall color relationships recognizable.

The published inputs are illustrative assets, not the original inputs used for the reported experiments. Re-running the pipeline on these modified samples is not expected to reproduce the reported images or quantitative results. Selected project images in the public presentation have also been pixelated, replacing the overlaid confidentiality stamps.

The published sample was processed with approximately 64 mosaic cells along the long side (8 x 8 pixel blocks for images with a 512 pixel long side).

Large model files are also excluded. In particular, LoRA .safetensors checkpoints are not committed to the repository; they should be kept in the external project archive or distributed separately if needed for reproduction.

## Secrets And API Keys

API keys and access tokens are not included in the repository.

The scripts can use local text files or environment variables for services such
as OpenAI, Gemini, and Hugging Face. The local `src/secrets/` directory is
ignored by Git. Example secret files should contain only the corresponding key
value and should never be committed.

Typical local files are:

```text
src/secrets/api_openai.txt
src/secrets/api_gemini.txt
src/secrets/hf_master_pw.txt
```

## Environment

Install the Python dependencies from:

```bash
pip install -r src/requirements.txt
```

PyTorch is intentionally managed separately so the CUDA build can match the
available GPU. `pymxs` is not installed through pip because it is provided by
the Autodesk 3ds Max runtime and is needed only for the 3ds Max export script.

## Notes On Large Files

Some model artifacts, especially `.safetensors` LoRA weights and compressed
checkpoint archives, can be large. They are excluded from this repository.

The current repository intentionally keeps only selected artifacts needed to
document the experimental workflow.

## Copyright

© 2026 Edoardo Bruno. All rights reserved.

This repository is publicly available for academic and professional reference.
No license for reuse, modification, redistribution, or commercial exploitation
is granted beyond applicable law and GitHub's Terms of Service.

Third-party components and materials remain subject to their respective
licenses and ownership rights.
