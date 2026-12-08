"""
Aggregazione multi-scena dei risultati judge gia prodotti da 15c.

Obiettivo
- Raccogliere in un'unica root i risultati aggregati di tutte le scene.
- Produrre tabelle globali compatibili con 15d (stessi filename canonici).
- Aggiungere una ranking finale "best model" su base qualitativa.

Nota metodologica
- Questo script non esegue inferenza judge (non usa 15b).
- Questo script non rigenera manifest (non usa 15a).
- Questo script lavora esclusivamente su output gia presenti in aggregations/current.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import Qwen3VL_judge_config as cfg


AGG_ITEMS_STEM = "judge_items_aggregated"
AGG_SUMMARY_RUN_FAMILY_STEM = "judge_summary_by_run_family"
AGG_SUMMARY_SOURCE_TYPE_STEM = "judge_summary_by_source_type"
AGG_SUMMARY_SCENE_ID_STEM = "judge_summary_by_scene_id"
AGG_SUMMARY_SCENE_RUN_FAMILY_STEM = "judge_summary_by_scene_id_run_family"
AGG_COVERAGE_SUMMARY_STEM = "judge_coverage_summary"
AGG_PRESENTATION_TABLE_STEM = "judge_presentation_table"

AGG_SUMMARY_VARIANT_STEM = "judge_summary_by_variant"
AGG_SUMMARY_SCENE_VARIANT_STEM = "judge_summary_by_scene_id_variant"
AGG_BEST_MODEL_RANKING_STEM = "judge_best_model_ranking"
AGG_SCENE_SOURCES_STEM = "judge_multiscene_sources"

AGG_ITEMS_JSON_FILENAME = f"{AGG_ITEMS_STEM}.json"
AGG_AUDIT_JSON_FILENAME = "judge_aggregation_audit.json"

DEFAULT_SCENE_AGGREGATION_SUBPATH = Path("judge_results") / "aggregations" / "current"

GLOBAL_OUTPUT_DIRNAME = "judge_global"
GLOBAL_AGGREGATIONS_DIRNAME = "aggregations"
GLOBAL_CURRENT_DIRNAME = "current"

VARIANT_GROUP_FIELDS: Tuple[str, ...] = ("run_family", "run_id", "source_type", "mode")
SCENE_VARIANT_GROUP_FIELDS: Tuple[str, ...] = ("scene_id", "run_family", "run_id", "source_type", "mode")


def log_info(message: str) -> None:
    """Stampa messaggi informativi con formato uniforme."""
    print(f"[INFO] {message}")


def log_warning(message: str) -> None:
    """Stampa warning non bloccanti con formato uniforme."""
    print(f"[WARN] {message}")


def normalize_string(value: Any) -> Optional[str]:
    """Normalizza valori testuali in stringa pulita o None."""
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    cleaned = value.strip()
    return cleaned or None


def to_int_if_possible(value: Any) -> Optional[int]:
    """Converte in int quando possibile."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def to_float_if_possible(value: Any) -> Optional[float]:
    """Converte in float quando possibile."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(int(value))
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_ratio(numerator: int, denominator: int) -> Optional[float]:
    """Calcola rapporto con fallback None su denominatore nullo."""
    if denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def mean_or_none(values: Sequence[float]) -> Optional[float]:
    """Calcola media o None se input vuoto."""
    if not values:
        return None
    return float(sum(values) / len(values))


def safe_read_json(path_value: Path) -> Optional[Any]:
    """Legge JSON in modo robusto restituendo None in caso di errore."""
    try:
        return json.loads(path_value.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def to_project_relative_str(path_value: Path) -> str:
    """Converte path in forma relativa al progetto quando possibile."""
    return str(cfg.to_project_relative(path_value, cfg.PROJECT_ROOT))


def load_15c_module() -> Any:
    """Carica dinamicamente il modulo 15c per riuso logica aggregazione."""
    script_path = Path(__file__).resolve().parent / "15c_aggregate_judge_results.py"
    spec = importlib.util.spec_from_file_location("judge15c_helpers", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Impossibile caricare helper 15c da {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_scene_id_from_scene_output_dir(scene_output_dir: Path) -> Optional[str]:
    """
    Estrae scene_id da cartella output scena con formato render_xx_out.
    """
    name = scene_output_dir.name.strip().lower()
    match = re.fullmatch(r"(render_[a-z0-9]+(?:_[a-z0-9]+)*)_out", name)
    if not match:
        return None
    return match.group(1)


def discover_scene_aggregation_roots(input_root: Path, aggregation_subpath: Path) -> List[Path]:
    """
    Scopre automaticamente le root aggregazioni per-scena.
    """
    roots: List[Path] = []
    if not input_root.exists():
        return roots

    for scene_output_dir in sorted(input_root.glob("render_*_out")):
        if not scene_output_dir.is_dir():
            continue
        candidate = scene_output_dir / aggregation_subpath
        if (candidate / AGG_ITEMS_JSON_FILENAME).exists():
            roots.append(candidate)
    return roots


def enrich_item_rows_with_source_metadata(
    item_rows: Sequence[Mapping[str, Any]],
    aggregation_root: Path,
    scene_output_dir: Path,
    scene_id_hint: Optional[str],
) -> List[Dict[str, Any]]:
    """
    Aggiunge metadati sorgente multi-scena ai record item-level.
    """
    out: List[Dict[str, Any]] = []
    for row in item_rows:
        if not isinstance(row, Mapping):
            continue
        enriched = dict(row)
        if not normalize_string(enriched.get("scene_id")) and scene_id_hint:
            enriched["scene_id"] = scene_id_hint
        enriched["_multiscene_source_aggregation_root"] = str(aggregation_root)
        enriched["_multiscene_source_aggregation_root_relative"] = to_project_relative_str(aggregation_root)
        enriched["_multiscene_source_scene_output_root"] = str(scene_output_dir)
        enriched["_multiscene_source_scene_output_root_relative"] = to_project_relative_str(scene_output_dir)
        out.append(enriched)
    return out


def load_scene_aggregation_payload(aggregation_root: Path) -> Optional[Dict[str, Any]]:
    """
    Carica payload principale per una scena da aggregations/current.
    """
    items_path = aggregation_root / AGG_ITEMS_JSON_FILENAME
    if not items_path.exists():
        log_warning(f"File items aggregati mancante: {items_path}")
        return None

    items_payload = safe_read_json(items_path)
    if not isinstance(items_payload, list):
        log_warning(f"Payload items aggregati non valido: {items_path}")
        return None

    audit_path = aggregation_root / AGG_AUDIT_JSON_FILENAME
    audit_payload = safe_read_json(audit_path)
    if audit_payload is not None and not isinstance(audit_payload, Mapping):
        log_warning(f"Audit non valido (ignorato): {audit_path}")
        audit_payload = None

    # .../output/render_01_out/judge_results/aggregations/current
    # scene_output_dir = .../output/render_01_out
    scene_output_dir = aggregation_root.parent.parent.parent
    scene_id_hint = parse_scene_id_from_scene_output_dir(scene_output_dir)

    enriched_rows = enrich_item_rows_with_source_metadata(
        item_rows=items_payload,
        aggregation_root=aggregation_root,
        scene_output_dir=scene_output_dir,
        scene_id_hint=scene_id_hint,
    )

    return {
        "aggregation_root": aggregation_root,
        "scene_output_dir": scene_output_dir,
        "scene_id_hint": scene_id_hint,
        "items": enriched_rows,
        "audit": audit_payload,
    }


def deduplicate_items(item_rows: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Deduplica item-level rows su chiave stabile multi-scena.
    """
    seen: Set[str] = set()
    out: List[Dict[str, Any]] = []
    duplicate_keys: List[str] = []

    for row in item_rows:
        item_id = normalize_string(row.get("item_id")) or "na_item"
        scene_id = normalize_string(row.get("scene_id")) or "na_scene"
        generated = normalize_string(row.get("generated_image_path")) or "na_generated"
        key = "|".join((scene_id, item_id, generated))
        if key in seen:
            duplicate_keys.append(key)
            continue
        seen.add(key)
        out.append(dict(row))

    return out, duplicate_keys


def build_scene_global_counts_fallback(item_rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """
    Deriva conteggi globali fallback per una scena partendo dagli item.
    """
    selected = len(item_rows)
    processed = sum(1 for row in item_rows if normalize_string(row.get("parse_status")) != "skipped_existing_valid")
    valid = sum(1 for row in item_rows if row.get("is_json_valid") is True)
    invalid = selected - valid
    repair_attempted = sum(1 for row in item_rows if row.get("was_repair_attempted") is True)
    repair_success = sum(1 for row in item_rows if row.get("was_repair_successful") is True)
    semantic_drift = sum(1 for row in item_rows if row.get("semantic_drift_suspected") is True)
    return {
        "total_available_manifest_items": selected,
        "total_selected_items": selected,
        "total_present_items": selected,
        "total_processed_items": processed,
        "total_valid_items": valid,
        "total_invalid_items": invalid,
        "repair_attempted_items": repair_attempted,
        "repair_success_items": repair_success,
        "semantic_drift_suspected_items": semantic_drift,
    }


def resolve_scene_global_counts(scene_payload: Mapping[str, Any]) -> Dict[str, int]:
    """
    Risolve conteggi globali scena da audit con fallback item-level.
    """
    fallback = build_scene_global_counts_fallback(scene_payload.get("items", []))
    audit_payload = scene_payload.get("audit")
    if not isinstance(audit_payload, Mapping):
        return fallback

    global_counts = audit_payload.get("global_counts")
    if not isinstance(global_counts, Mapping):
        return fallback

    out = dict(fallback)
    for key in out.keys():
        parsed = to_int_if_possible(global_counts.get(key))
        if parsed is not None and parsed >= 0:
            out[key] = parsed
    return out


def combine_global_counts(scene_payloads: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """
    Somma i conteggi globali scena per ottenere conteggi globali multi-scena.
    """
    keys = [
        "total_available_manifest_items",
        "total_selected_items",
        "total_present_items",
        "total_processed_items",
        "total_valid_items",
        "total_invalid_items",
        "repair_attempted_items",
        "repair_success_items",
        "semantic_drift_suspected_items",
    ]
    total = {key: 0 for key in keys}
    for scene_payload in scene_payloads:
        scene_counts = resolve_scene_global_counts(scene_payload)
        for key in keys:
            total[key] += int(scene_counts.get(key, 0) or 0)
    return total


def build_subset_note(scene_payloads: Sequence[Mapping[str, Any]], total_items: int) -> str:
    """
    Costruisce una nota subset esplicita per il contesto multi-scena.
    """
    scene_ids: List[str] = []
    subset_scenes = 0
    for payload in scene_payloads:
        scene_id = normalize_string(payload.get("scene_id_hint")) or "unknown_scene"
        scene_ids.append(scene_id)
        audit_payload = payload.get("audit")
        if isinstance(audit_payload, Mapping) and bool(audit_payload.get("is_subset_run")):
            subset_scenes += 1

    scene_ids_unique = sorted(set(scene_ids))
    base = (
        "Aggregazione multi-scena post-run su output 15c gia prodotti: "
        f"{len(scene_ids_unique)} scene, {len(scene_payloads)} root aggregazione, {total_items} item presenti."
    )
    if subset_scenes > 0:
        return (
            f"{base} Sono presenti {subset_scenes} scene con run subset dichiarata; "
            "la copertura puo non rappresentare l'universo completo di tutte le varianti."
        )
    return f"{base} Nessuna scena e marcata come subset nei metadata audit disponibili."


def build_variant_scene_coverage(
    item_rows: Sequence[Mapping[str, Any]],
    variant_group_fields: Sequence[str],
) -> Dict[Tuple[Any, ...], Set[str]]:
    """
    Mappa variante -> insieme scene coperte.
    """
    coverage: Dict[Tuple[Any, ...], Set[str]] = {}
    for row in item_rows:
        key = tuple(row.get(field) for field in variant_group_fields)
        scene_id = normalize_string(row.get("scene_id")) or "na_scene"
        coverage.setdefault(key, set()).add(scene_id)
    return coverage


def build_best_model_ranking_rows(
    summary_by_variant: Sequence[Mapping[str, Any]],
    variant_scene_coverage: Mapping[Tuple[Any, ...], Set[str]],
    total_scenes_count: int,
    active_criteria: Sequence[str],
    min_valid_items: int,
    min_valid_ratio: float,
    min_scenes_covered: int,
) -> List[Dict[str, Any]]:
    """
    Costruisce ranking best model qualitativo su varianti globali.
    """
    rows: List[Dict[str, Any]] = []

    for entry in summary_by_variant:
        key = tuple(entry.get(field) for field in VARIANT_GROUP_FIELDS)
        scene_set = set(variant_scene_coverage.get(key, set()))
        scenes_covered_count = len(scene_set)
        scenes_covered_ratio = safe_ratio(scenes_covered_count, total_scenes_count)

        valid_items_count = int(entry.get("valid_items_count", 0) or 0)
        selected_items_count = int(entry.get("selected_items_count", 0) or 0)
        valid_ratio_on_selected = to_float_if_possible(entry.get("valid_ratio_on_selected"))
        if valid_ratio_on_selected is None:
            valid_ratio_on_selected = safe_ratio(valid_items_count, selected_items_count)

        criterion_means: List[float] = []
        total_failure_true = 0
        for criterion_id in active_criteria:
            mean_value = to_float_if_possible(entry.get(f"{criterion_id}_score_mean"))
            if mean_value is not None:
                criterion_means.append(mean_value)
            total_failure_true += int(entry.get(f"{criterion_id}_failure_true_count", 0) or 0)

        mean_j1_to_j6_support = mean_or_none(criterion_means)
        failure_denominator = valid_items_count * len(active_criteria)
        failure_rate = safe_ratio(total_failure_true, failure_denominator)

        quality_index = None
        if (
            mean_j1_to_j6_support is not None
            and valid_ratio_on_selected is not None
            and failure_rate is not None
        ):
            quality_index = mean_j1_to_j6_support * valid_ratio_on_selected * (1.0 - failure_rate)

        is_eligible = bool(
            quality_index is not None
            and valid_items_count >= int(min_valid_items)
            and (valid_ratio_on_selected is not None and valid_ratio_on_selected >= float(min_valid_ratio))
            and scenes_covered_count >= int(min_scenes_covered)
        )

        rows.append(
            {
                **dict(entry),
                "variant_key": "|".join(str(entry.get(field) or "na") for field in VARIANT_GROUP_FIELDS),
                "scene_ids_covered": sorted(scene_set),
                "scenes_covered_count": scenes_covered_count,
                "scenes_covered_ratio": scenes_covered_ratio,
                "mean_j1_to_j6_support": mean_j1_to_j6_support,
                "failure_true_count_total_j1_j6": total_failure_true,
                "failure_rate_across_j1_j6": failure_rate,
                "quality_index_experimental": quality_index,
                "is_eligible_for_best_model": is_eligible,
                "rank_global_quality": None,
                "is_best_model_global": False,
            }
        )

    eligible_rows = [row for row in rows if row.get("is_eligible_for_best_model") is True]
    eligible_rows_sorted = sorted(
        eligible_rows,
        key=lambda row: (
            -(to_float_if_possible(row.get("quality_index_experimental")) or -1.0),
            -(to_float_if_possible(row.get("mean_j1_to_j6_support")) or -1.0),
            -int(row.get("valid_items_count", 0) or 0),
            -int(row.get("scenes_covered_count", 0) or 0),
            (to_float_if_possible(row.get("failure_rate_across_j1_j6")) or 1.0),
            str(row.get("run_family") or ""),
            str(row.get("run_id") or ""),
            str(row.get("source_type") or ""),
            str(row.get("mode") or ""),
        ),
    )

    for rank, row in enumerate(eligible_rows_sorted, start=1):
        row["rank_global_quality"] = rank
        row["is_best_model_global"] = rank == 1

    return sorted(
        rows,
        key=lambda row: (
            int(row.get("rank_global_quality", 10**9) or 10**9),
            str(row.get("run_family") or ""),
            str(row.get("run_id") or ""),
            str(row.get("source_type") or ""),
            str(row.get("mode") or ""),
        ),
    )


def write_dataset(
    agg15c: Any,
    output_root: Path,
    stem: str,
    rows: Sequence[Mapping[str, Any]],
    preferred_fields: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """
    Scrive dataset JSON/CSV con schema colonne stabile.
    """
    json_path = output_root / f"{stem}.json"
    csv_path = output_root / f"{stem}.csv"

    agg15c.write_json(json_path, rows, compact=False)
    fieldnames = agg15c.compute_fieldnames(rows, preferred=list(preferred_fields or []))
    if fieldnames:
        agg15c.write_csv(csv_path, rows, fieldnames)
    else:
        csv_path.write_text("", encoding="utf-8")

    return {
        f"{stem}_json": str(json_path),
        f"{stem}_csv": str(csv_path),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Costruisce parser CLI per aggregazione multi-scena."""
    parser = argparse.ArgumentParser(
        description="Aggregate per-scene judge 15c outputs into one global multi-scene package."
    )
    parser.add_argument(
        "--input-root",
        type=str,
        default=str(cfg.OUTPUT_ROOT),
        help="Root output progetto che contiene render_*_out (default: cfg.OUTPUT_ROOT).",
    )
    parser.add_argument(
        "--scene-aggregation-subpath",
        type=str,
        default=str(DEFAULT_SCENE_AGGREGATION_SUBPATH),
        help="Subpath relativo sotto render_*_out che punta all'aggregazione scena.",
    )
    parser.add_argument(
        "--scene-aggregation-root",
        action="append",
        default=[],
        help="Override ripetibile: root aggregazione scena esplicita da includere.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help=(
            "Root output aggregazione globale. "
            "Default: <cfg.OUTPUT_ROOT>/judge_global/aggregations/current"
        ),
    )
    parser.add_argument(
        "--min-valid-items-for-best-model",
        type=int,
        default=int(getattr(cfg, "MIN_VALID_ITEMS_FOR_COMPARATIVE_PLOT", 3)),
        help="Soglia minima valid_items_count per eligibility ranking best model.",
    )
    parser.add_argument(
        "--min-valid-ratio-for-best-model",
        type=float,
        default=0.5,
        help="Soglia minima valid_ratio_on_selected per eligibility ranking best model.",
    )
    parser.add_argument(
        "--min-scenes-covered-for-best-model",
        type=int,
        default=1,
        help="Soglia minima scene coperte da una variante per eligibility ranking best model.",
    )
    return parser


def main() -> None:
    """Entry point aggregazione multi-scena."""
    args = build_arg_parser().parse_args()

    input_root = Path(args.input_root)
    aggregation_subpath = Path(args.scene_aggregation_subpath)
    output_root = (
        Path(args.output_root)
        if args.output_root
        else (
            Path(cfg.OUTPUT_ROOT)
            / GLOBAL_OUTPUT_DIRNAME
            / GLOBAL_AGGREGATIONS_DIRNAME
            / GLOBAL_CURRENT_DIRNAME
        )
    )
    output_root.mkdir(parents=True, exist_ok=True)

    explicit_roots = [Path(path_value) for path_value in args.scene_aggregation_root]
    if explicit_roots:
        aggregation_roots = sorted(set(explicit_roots))
    else:
        aggregation_roots = discover_scene_aggregation_roots(
            input_root=input_root,
            aggregation_subpath=aggregation_subpath,
        )

    if not aggregation_roots:
        raise FileNotFoundError(
            "Nessuna aggregazione scena trovata. "
            "Verifica --input-root / --scene-aggregation-subpath o usa --scene-aggregation-root."
        )

    log_info(f"Input root: {input_root}")
    log_info(f"Scene aggregation roots trovate: {len(aggregation_roots)}")
    for root in aggregation_roots:
        log_info(f"- {root}")

    scene_payloads: List[Dict[str, Any]] = []
    for aggregation_root in aggregation_roots:
        payload = load_scene_aggregation_payload(aggregation_root)
        if payload is None:
            continue
        scene_payloads.append(payload)
        log_info(
            "Caricata aggregazione scena: "
            f"scene_hint={payload.get('scene_id_hint')} | items={len(payload.get('items', []))}"
        )

    if not scene_payloads:
        raise FileNotFoundError("Nessun payload scena valido disponibile dopo il caricamento.")

    all_item_rows_raw: List[Dict[str, Any]] = []
    for payload in scene_payloads:
        all_item_rows_raw.extend(payload.get("items", []))

    all_item_rows, duplicate_keys = deduplicate_items(all_item_rows_raw)
    if duplicate_keys:
        log_warning(
            "Trovati duplicati item multi-scena: "
            f"{len(duplicate_keys)} record scartati in deduplica."
        )

    if not all_item_rows:
        raise RuntimeError("Aggregazione multi-scena vuota: nessun item dopo deduplica.")

    agg15c = load_15c_module()
    active_criteria = list(getattr(agg15c.cfg, "JUDGE_ACTIVE_CRITERIA", ("J1", "J2", "J3", "J4", "J5", "J6")))

    # In contesto multi-scena post-15c, selected/index coincidono con i record disponibili.
    available_rows: List[Dict[str, Any]] = []
    selected_rows: List[Dict[str, Any]] = [dict(row) for row in all_item_rows]
    index_rows: List[Dict[str, Any]] = [dict(row) for row in all_item_rows]

    summary_by_run_family = agg15c.build_group_summary_rows(
        item_rows=all_item_rows,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=index_rows,
        group_fields=("run_family",),
    )
    summary_by_source_type = agg15c.build_group_summary_rows(
        item_rows=all_item_rows,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=index_rows,
        group_fields=("source_type",),
    )
    summary_by_scene_id = agg15c.build_group_summary_rows(
        item_rows=all_item_rows,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=index_rows,
        group_fields=("scene_id",),
    )
    summary_by_scene_run_family = agg15c.build_group_summary_rows(
        item_rows=all_item_rows,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=index_rows,
        group_fields=("scene_id", "run_family"),
    )
    summary_by_variant = agg15c.build_group_summary_rows(
        item_rows=all_item_rows,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=index_rows,
        group_fields=VARIANT_GROUP_FIELDS,
    )
    summary_by_scene_variant = agg15c.build_group_summary_rows(
        item_rows=all_item_rows,
        available_rows=available_rows,
        selected_rows=selected_rows,
        index_rows=index_rows,
        group_fields=SCENE_VARIANT_GROUP_FIELDS,
    )

    global_counts = combine_global_counts(scene_payloads)
    subset_note = build_subset_note(scene_payloads, total_items=len(all_item_rows))
    coverage_summary_rows = agg15c.build_coverage_summary_rows(
        global_counts=global_counts,
        summary_by_run_family=summary_by_run_family,
        summary_by_source_type=summary_by_source_type,
        subset_note=subset_note,
    )
    presentation_rows = agg15c.build_presentation_table(summary_by_run_family)

    scene_ids = sorted(
        {
            normalize_string(row.get("scene_id")) or "unknown_scene"
            for row in all_item_rows
        }
    )
    variant_scene_coverage = build_variant_scene_coverage(
        item_rows=all_item_rows,
        variant_group_fields=VARIANT_GROUP_FIELDS,
    )
    best_model_rows = build_best_model_ranking_rows(
        summary_by_variant=summary_by_variant,
        variant_scene_coverage=variant_scene_coverage,
        total_scenes_count=max(1, len(scene_ids)),
        active_criteria=active_criteria,
        min_valid_items=max(0, int(args.min_valid_items_for_best_model)),
        min_valid_ratio=max(0.0, float(args.min_valid_ratio_for_best_model)),
        min_scenes_covered=max(1, int(args.min_scenes_covered_for_best_model)),
    )

    scene_sources_rows: List[Dict[str, Any]] = []
    for payload in scene_payloads:
        audit_payload = payload.get("audit")
        scene_sources_rows.append(
            {
                "scene_id_hint": payload.get("scene_id_hint"),
                "aggregation_root": str(payload.get("aggregation_root")),
                "aggregation_root_relative": to_project_relative_str(payload.get("aggregation_root")),
                "scene_output_root": str(payload.get("scene_output_dir")),
                "scene_output_root_relative": to_project_relative_str(payload.get("scene_output_dir")),
                "items_loaded_count": len(payload.get("items", [])),
                "is_subset_run": (
                    bool(audit_payload.get("is_subset_run"))
                    if isinstance(audit_payload, Mapping)
                    else None
                ),
                "subset_note": (
                    audit_payload.get("subset_note")
                    if isinstance(audit_payload, Mapping)
                    else None
                ),
            }
        )

    preferred_fields_items = [
        "item_id",
        "short_item_id",
        "selection_order",
        "scene_id",
        "sample_id",
        "run_family",
        "run_id",
        "mode",
        "source_type",
        "model_id",
        "task_type",
        "instruction_text",
        "instruction_source",
        "instruction_reliability",
        "target_object",
        "target_attribute",
        "target_attribute_type",
        "target_attribute_value",
        "target_color_name",
        "target_color_rgb",
        "edit_protocol_type",
        "external_mask_usage_mode",
        "mask_usage_semantics_source",
        "use_mask",
        "input_fidelity",
        "judge_output_version",
        "parse_status",
        "schema_status",
        "is_json_valid",
        "was_repair_attempted",
        "was_repair_successful",
        "semantic_drift_suspected",
        "overall_band",
        "recommended_use",
        "presentation_reason",
        "selection_mode",
        "selection_source",
        "is_subset_run",
        "subset_reason",
        "texture_preservation_status",
        "lighting_consistency_status",
        "attribute_fidelity_status",
    ] + [
        item
        for criterion_id in active_criteria
        for item in (f"{criterion_id}_score", f"{criterion_id}_rationale", f"{criterion_id}_failure_flag")
    ] + [
        "_multiscene_source_aggregation_root_relative",
        "_multiscene_source_scene_output_root_relative",
    ]

    preferred_fields_best_model = [
        "rank_global_quality",
        "is_best_model_global",
        "is_eligible_for_best_model",
        "run_family",
        "run_id",
        "source_type",
        "mode",
        "variant_key",
        "scenes_covered_count",
        "scenes_covered_ratio",
        "scene_ids_covered",
        "valid_items_count",
        "selected_items_count",
        "valid_ratio_on_selected",
        "quality_index_experimental",
        "mean_j1_to_j6_support",
        "failure_rate_across_j1_j6",
        "overall_band_mode",
        "recommended_use_mode",
    ]

    output_registry: Dict[str, str] = {}
    datasets = [
        (AGG_ITEMS_STEM, all_item_rows, preferred_fields_items),
        (AGG_SUMMARY_RUN_FAMILY_STEM, summary_by_run_family, None),
        (AGG_SUMMARY_SOURCE_TYPE_STEM, summary_by_source_type, None),
        (AGG_SUMMARY_SCENE_ID_STEM, summary_by_scene_id, None),
        (AGG_SUMMARY_SCENE_RUN_FAMILY_STEM, summary_by_scene_run_family, None),
        (AGG_COVERAGE_SUMMARY_STEM, coverage_summary_rows, None),
        (AGG_PRESENTATION_TABLE_STEM, presentation_rows, None),
        (AGG_SUMMARY_VARIANT_STEM, summary_by_variant, None),
        (AGG_SUMMARY_SCENE_VARIANT_STEM, summary_by_scene_variant, None),
        (AGG_BEST_MODEL_RANKING_STEM, best_model_rows, preferred_fields_best_model),
        (AGG_SCENE_SOURCES_STEM, scene_sources_rows, None),
    ]
    for stem, rows, preferred_fields in datasets:
        output_registry.update(
            write_dataset(
                agg15c=agg15c,
                output_root=output_root,
                stem=stem,
                rows=rows,
                preferred_fields=preferred_fields,
            )
        )

    best_model_row = next((row for row in best_model_rows if row.get("is_best_model_global") is True), None)

    audit_payload = {
        "script": "15e_aggregate_judge_multiscene.py",
        "judge_output_version_target": cfg.TARGET_JUDGE_OUTPUT_VERSION,
        "judge_system_version": cfg.JUDGE_SYSTEM_VERSION,
        "judge_prompt_version": cfg.JUDGE_PROMPT_VERSION,
        "judge_rubric_version": cfg.JUDGE_RUBRIC_VERSION,
        "active_criteria": active_criteria,
        "input_root": str(input_root),
        "input_root_relative": to_project_relative_str(input_root),
        "scene_aggregation_subpath": str(aggregation_subpath),
        "output_root": str(output_root),
        "output_root_relative": to_project_relative_str(output_root),
        "scenes_included_count": len(scene_ids),
        "scene_ids_included": scene_ids,
        "aggregation_roots_count": len(scene_payloads),
        "total_items_loaded_raw": len(all_item_rows_raw),
        "total_items_after_dedup": len(all_item_rows),
        "duplicate_items_dropped_count": len(duplicate_keys),
        "subset_note": subset_note,
        "global_counts": global_counts,
        "best_model_policy": {
            "min_valid_items_for_best_model": int(args.min_valid_items_for_best_model),
            "min_valid_ratio_for_best_model": float(args.min_valid_ratio_for_best_model),
            "min_scenes_covered_for_best_model": int(args.min_scenes_covered_for_best_model),
            "quality_index_formula": "mean_j1_to_j6_support * valid_ratio_on_selected * (1 - failure_rate_across_j1_j6)",
            "quality_index_note": (
                "Indice sperimentale ordinabile di supporto. "
                "Non sostituisce la lettura rubric-based criterio per criterio."
            ),
        },
        "best_model_global": best_model_row,
        "output_files": output_registry,
    }
    audit_path = output_root / AGG_AUDIT_JSON_FILENAME
    agg15c.write_json(audit_path, audit_payload, compact=False)
    output_registry["judge_aggregation_audit_json"] = str(audit_path)

    log_info("Aggregazione multi-scena completata.")
    log_info(f"Item finali: {len(all_item_rows)}")
    if best_model_row is not None:
        log_info(
            "Best model globale (qualitativo): "
            f"{best_model_row.get('run_family')} | {best_model_row.get('run_id')} "
            f"| quality_index={best_model_row.get('quality_index_experimental')}"
        )
    else:
        log_warning("Nessun best model eleggibile secondo le soglie impostate.")
    log_info(f"Output root: {output_root}")
    log_info(f"Audit: {audit_path}")


if __name__ == "__main__":
    main()

