# Metric Report Package Summary

- Scene ID: `render_01`
- Dataset unit: `render_01__cam_01__material_walls_v1__layer`
- Timestamp: `2026-04-02T12:52:28`
- Aggregated rows (final): `42`
- Aggregated rows (complete): `42`

## Methodological Notes
- This package does not recompute benchmark outputs.
- No composite final score is defined.
- The package highlights two principal benchmark axes: M4 and M6.
- M4 represents the chromatic axis (target-relative).
- M6 is original-relative and non target-relative.
- M6 is not material target adherence.
- M4 primary metric used for ranking: `distance_lab_generated_to_target`.
- M6 primary metric used for ranking: `highpass_rmse`.
- M6 secondary indicator for interpretation: `highpass_correlation`.

## Included Families
- Available in this package: `M1, M2, M3, M4, M6`
- `M1`: ROI edit magnitude
- `M2`: Protected region preservation
- `M3`: Border leakage
- `M4`: Color adherence
- `M5`: Run stability (if present)
- `M6`: Surface texture consistency relative to original

## M4-M6 Asset Balance
- M4 assets found: `ranking, chart, panel`
- M4 assets missing: ``
- M6 assets found: `ranking, chart, panel`
- M6 assets missing: ``

## Key Files To Read
- `selected_tables` | `aggregated_csv` | `selected_tables/scene_metrics_aggregated.csv`
- `selected_tables` | `aggregated_json` | `selected_tables/scene_metrics_aggregated.json`
- `selected_tables` | `summary_global_scene_csv` | `selected_tables/summary_global_scene.csv`
- `selected_tables` | `summary_global_scene_json` | `selected_tables/summary_global_scene.json`
- `selected_tables` | `summary_by_model_csv` | `selected_tables/summary_by_model.csv`
- `selected_tables` | `summary_by_model_json` | `selected_tables/summary_by_model.json`
- `selected_tables` | `summary_m6_primary_secondary_by_model_csv` | `selected_tables/summary_m6_primary_secondary_by_model.csv`
- `selected_tables` | `summary_m6_primary_secondary_by_model_json` | `selected_tables/summary_m6_primary_secondary_by_model.json`
- `selected_rankings` | `ranking_m4_primary_csv` | `selected_rankings/ranking_m4_color_adherence_by_model.csv`
- `selected_rankings` | `ranking_m4_primary_json` | `selected_rankings/ranking_m4_color_adherence_by_model.json`
- `selected_rankings` | `ranking_m6_primary_csv` | `selected_rankings/ranking_m6_surface_texture_consistency_relative_to_original_by_model.csv`
- `selected_rankings` | `ranking_m6_primary_json` | `selected_rankings/ranking_m6_surface_texture_consistency_relative_to_original_by_model.json`
- `selected_charts` | `chart_m4_primary` | `selected_charts/chart_m4_color_adherence_top_models_bar.png`
- `selected_charts` | `chart_m6_primary` | `selected_charts/chart_m6_surface_texture_consistency_relative_to_original_top_models_bar.png`
- `selected_charts` | `chart_m6_secondary` | `selected_charts/chart_m6_surface_texture_consistency_relative_to_original_highpass_correlation_secondary_histogram.png`
- `selected_panels` | `panel_overview` | `selected_panels/panel_overview_scene_01.png`
- `selected_panels` | `panel_m4` | `selected_panels/panel_m4_color_adherence.png`
- `selected_panels` | `panel_m6` | `selected_panels/panel_m6_surface_texture.png`
