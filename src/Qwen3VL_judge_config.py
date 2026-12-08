"""
Central configuration for the Qwen3-VL judge subsystem.

Purpose
- Provide one shared configuration source for all future judge scripts.
- Keep runtime, paths, scene selection, protocol settings, and model settings
  in a single module.
- Avoid hard-coded paths in operational scripts.

Scope
- This module intentionally contains only constants and lightweight helper
  functions related to configuration.
- This module does not implement file scanning, manifest generation,
  or model inference.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple


# -----------------------------------------------------------------------------
# 1) RUNTIME GENERALE
# -----------------------------------------------------------------------------

# The runtime mode selects the active project root and cache behavior.
RUNTIME_MODE: Literal["local", "colab"] = "local"

# The Google Drive toggle expresses whether the Colab runtime should use
# the mounted Drive project root.
USE_GOOGLE_DRIVE: bool = True

# This path represents the production project root in Colab with Drive mounted.
GOOGLE_DRIVE_PROJECT_ROOT: Path = Path(
    "/content/drive/MyDrive/constraint-driven-generative-rendering"
)

# This path represents the local project root where scripts are authored.
# The value is resolved from this file location to avoid manual edits.
LOCAL_PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# This path is the target Hugging Face cache in Colab.
HF_CACHE_COLAB_ROOT: Path = Path("/content/hf_cache")

# This path represents the primary local Windows Hugging Face cache.
HF_CACHE_LOCAL_WINDOWS_ROOT: Path = Path(r"C:\Users\edoar\.cache\huggingface\hub")

# This path provides a local fallback cache when the Windows cache is unavailable.
HF_CACHE_LOCAL_FALLBACK_ROOT: Path = LOCAL_PROJECT_ROOT / ".cache" / "hf_cache"


def _resolve_local_hf_cache_root() -> Path:
    """Resolve the local HF cache root with deterministic fallback."""
    if HF_CACHE_LOCAL_WINDOWS_ROOT.exists():
        return HF_CACHE_LOCAL_WINDOWS_ROOT
    return HF_CACHE_LOCAL_FALLBACK_ROOT


# -----------------------------------------------------------------------------
# 2) STRUTTURA PRINCIPALE DEI PERCORSI
# -----------------------------------------------------------------------------

PROJECT_ROOT: Path = (
    GOOGLE_DRIVE_PROJECT_ROOT
    if (RUNTIME_MODE == "colab" and USE_GOOGLE_DRIVE)
    else (Path("/content") / "constraint-driven-generative-rendering" if RUNTIME_MODE == "colab" else LOCAL_PROJECT_ROOT)
)
INPUT_ROOT: Path = PROJECT_ROOT / "input"
OUTPUT_ROOT: Path = PROJECT_ROOT / "output"
SRC_ROOT: Path = PROJECT_ROOT / "src"
HF_CACHE_ROOT: Path = (
    HF_CACHE_COLAB_ROOT
    if RUNTIME_MODE == "colab"
    else _resolve_local_hf_cache_root()
)

# The judge output roots are resolved after scene-selection constants are known.
# These names remain module-level constants for backward compatibility.
JUDGE_RESULTS_ROOT: Path
JUDGE_MANIFEST_ROOT: Path
JUDGE_RUNS_ROOT: Path
JUDGE_AGGREGATIONS_ROOT: Path
JUDGE_VISUALIZATIONS_ROOT: Path

# The manifest path mode declares how future judge manifests should store paths.
MANIFEST_PATH_MODE: Literal["project_relative", "absolute"] = "project_relative"

# Run ID naming keeps compact human-readable timestamps while avoiding
# second-level verbosity in folder names.
JUDGE_RUN_ID_TIME_FORMAT: str = "%y%m%d_%H%M"
JUDGE_RUN_ID_COLLISION_WIDTH: int = 2

# Item folder naming is optimized for readability and Windows path safety.
JUDGE_ITEM_DIR_PREFIX: str = "i"
JUDGE_ITEM_DIR_SLUG_MAX_LEN: int = 24
JUDGE_ITEM_DIR_MAX_PATH_SAFE_LEN: int = 220


# -----------------------------------------------------------------------------
# 3) SELEZIONE SCENE
# -----------------------------------------------------------------------------

# The declared registry documents baseline scenes expected in the project.
# The runtime discovery layer can extend this set with newly available scenes.
DECLARED_SCENE_REGISTRY: Dict[str, Dict[str, str]] = {
    f"render_{idx:02d}": {
        "input_dirname": f"render_{idx:02d}_in",
        "output_dirname": f"render_{idx:02d}_out",
    }
    for idx in range(1, 7)
}

# Backward-compatible alias kept for modules that still import SCENE_REGISTRY.
SCENE_REGISTRY: Dict[str, Dict[str, str]] = dict(DECLARED_SCENE_REGISTRY)

# This regex validates scene IDs without forcing a closed numeric range.
SCENE_ID_REGEX = re.compile(r"^render_[a-z0-9]+(?:_[a-z0-9]+)*$")

# Static tuple retained for compatibility metadata while active discovery
# is resolved at runtime by dedicated helper functions.
SUPPORTED_SCENES: Tuple[str, ...] = tuple(sorted(DECLARED_SCENE_REGISTRY.keys()))

def _normalize_rel_path(path: str) -> str:
    """
    Convert Windows-style separators to forward slashes in project-relative paths.
    """
    return path.replace("\\", "/").strip()


def normalize_non_empty_text(value: Any) -> Optional[str]:
    """Normalizza valori eterogenei in testo non vuoto o None."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


# -----------------------------------------------------------------------------
# 3A) PANNELLO OPERATIVO JUDGE (SCENA + INPUT MANUALI)
# -----------------------------------------------------------------------------

# Configurazione scena in un solo punto.
JUDGE_PANEL_SCENE_ID: str = "render_01"

# Modalita input manifest:
# - folders: selezione manuale per cartelle (consigliato per run complete controllate).
# - items: selezione manuale per path immagine specifici.
# - discover_all: fallback legacy, discovery completa senza filtri manuali.
JUDGE_MANIFEST_INPUT_MODE: Literal["folders", "items", "discover_all"] = "folders"

# Cartelle manuali da includere quando JUDGE_MANIFEST_INPUT_MODE='folders'.
# Ogni folder_rel e relativo a output/<scene>_out.
# source_type e opzionale ma consigliato per evitare inclusioni ambigue.
JUDGE_MANIFEST_INPUT_FOLDERS: Tuple[Dict[str, str], ...] = (
    {"source_type": "open_run", "folder_rel": "runs/06_sd15_CN/run_0001/masked_inpaint"},
    {"source_type": "open_run", "folder_rel": "runs/06_sd15_ui_loop_CN/run_0001/masked_inpaint"},
    {"source_type": "open_run", "folder_rel": "runs/06b_sd15_CN_lora/run_0001/masked_inpaint"},
    {"source_type": "open_run", "folder_rel": "runs/07_sdxl_CN/run_0001/masked_inpaint"},
    {"source_type": "open_run", "folder_rel": "runs/07_sdxl_ui_loop_CN/run_0001/masked_inpaint"},
    {"source_type": "open_run", "folder_rel": "runs/07b_sdxl_CN_lora/run_0001/masked_inpaint"},
    {"source_type": "gemini_single_turn", "folder_rel": "runs_gemini/single_turn_001/gemini-2.5-flash-image"},
    {"source_type": "gemini_single_turn", "folder_rel": "runs_gemini/single_turn_001/gemini-3-pro-image-preview"},
    {"source_type": "openai_run", "folder_rel": "runs_openai/run_openai_001"},
    {"source_type": "openai_run", "folder_rel": "runs_openai/run_openai_002"},
)

# Path immagine manuali da includere quando JUDGE_MANIFEST_INPUT_MODE='items'.
JUDGE_MANIFEST_INPUT_ITEMS: Tuple[str, ...] = ()

# The selection mode can activate all scenes, one scene, or an explicit list.
SCENE_SELECTION_MODE: Literal["all", "single", "list"] = "single"
SELECTED_SCENE_SINGLE: str = JUDGE_PANEL_SCENE_ID
SELECTED_SCENES_LIST: Tuple[str, ...] = (JUDGE_PANEL_SCENE_ID,)

# This optional override pins judge output roots to one specific scene.
JUDGE_OUTPUT_SCENE_ID: Optional[str] = JUDGE_PANEL_SCENE_ID


def is_valid_scene_id(scene_id: str) -> bool:
    """
    Validate scene ID format without relying on a closed registry.

    The validation keeps typos detectable while allowing future scenes such as
    render_03, render_10, or render_20_variant.
    """
    return bool(SCENE_ID_REGEX.fullmatch(str(scene_id).strip().lower()))


def _extract_scene_id_from_dirname(dirname: str) -> Optional[str]:
    """
    Extract scene ID from canonical folder names render_xx_in/out.
    """
    lowered = str(dirname).strip().lower()
    match = re.fullmatch(r"(render_[a-z0-9]+(?:_[a-z0-9]+)*)_(in|out)", lowered)
    if not match:
        return None
    scene_id = match.group(1)
    if not is_valid_scene_id(scene_id):
        return None
    return scene_id


def discover_scene_registry(
    input_root: Optional[Path] = None,
    output_root: Optional[Path] = None,
    include_declared: bool = True,
) -> Dict[str, Dict[str, str]]:
    """
    Discover scene registry dynamically from local input/output folders.

    The function preserves declared baseline scenes and augments them with
    newly discovered scene IDs found on disk.
    """
    resolved_input_root = input_root if input_root is not None else INPUT_ROOT
    resolved_output_root = output_root if output_root is not None else OUTPUT_ROOT

    discovered: Dict[str, Dict[str, str]] = {}
    if include_declared:
        discovered.update({scene_id: dict(entry) for scene_id, entry in DECLARED_SCENE_REGISTRY.items()})

    for root_dir, suffix in ((resolved_input_root, "_in"), (resolved_output_root, "_out")):
        if not root_dir.exists() or not root_dir.is_dir():
            continue
        for child in root_dir.iterdir():
            if not child.is_dir():
                continue
            scene_id = _extract_scene_id_from_dirname(child.name)
            if not scene_id:
                continue
            entry = discovered.setdefault(
                scene_id,
                {
                    "input_dirname": f"{scene_id}_in",
                    "output_dirname": f"{scene_id}_out",
                },
            )
            if child.name.lower().endswith(suffix):
                key = "input_dirname" if suffix == "_in" else "output_dirname"
                entry[key] = child.name

    return discovered


def discover_available_scene_ids(
    input_root: Optional[Path] = None,
    output_root: Optional[Path] = None,
) -> List[str]:
    """
    Discover scene IDs that are physically present in input/output roots.
    """
    registry = discover_scene_registry(
        input_root=input_root,
        output_root=output_root,
        include_declared=False,
    )
    return sorted(registry.keys())


def get_active_scene_ids(
    selection_mode: Optional[str] = None,
    selected_single: Optional[str] = None,
    selected_list: Optional[Iterable[str]] = None,
) -> List[str]:
    """
    Return the active scene IDs according to the configured selection mode.

    Validation is strict on scene ID format while remaining open to new scenes.
    The function avoids closed scene lists so filesystem discovery can scale
    with newly added render folders.
    """
    resolved_selection_mode = selection_mode if selection_mode is not None else SCENE_SELECTION_MODE
    resolved_selected_single = selected_single if selected_single is not None else SELECTED_SCENE_SINGLE
    resolved_selected_list = list(selected_list) if selected_list is not None else list(SELECTED_SCENES_LIST)

    if resolved_selection_mode == "all":
        discovered = discover_available_scene_ids()
        if discovered:
            return discovered
        # Fallback preserva il comportamento storico quando discovery e vuota.
        return list(sorted(discover_scene_registry(include_declared=True).keys()))

    if resolved_selection_mode == "single":
        if not is_valid_scene_id(resolved_selected_single):
            raise ValueError(
                f"Unsupported scene '{resolved_selected_single}'. "
                "Expected format similar to 'render_01'."
            )
        return [resolved_selected_single]

    if resolved_selection_mode == "list":
        requested = list(resolved_selected_list)
        invalid = [scene_id for scene_id in requested if not is_valid_scene_id(str(scene_id))]
        if invalid:
            raise ValueError(
                f"Unsupported scenes in list: {invalid}. "
                "Expected values with format similar to 'render_01'."
            )
        # Duplicates are removed while preserving the user-specified order.
        deduplicated: List[str] = []
        seen = set()
        for scene_id in requested:
            scene_text = str(scene_id)
            if scene_text in seen:
                continue
            seen.add(scene_text)
            deduplicated.append(scene_text)
        return deduplicated

    raise ValueError(
        f"Unsupported SCENE_SELECTION_MODE '{resolved_selection_mode}'. "
        "Expected 'all', 'single', or 'list'."
    )


# -----------------------------------------------------------------------------
# 4) PERCORSI CANONICI PER SCENA
# -----------------------------------------------------------------------------

DATASET_VERSION_DIRNAME: str = "dataset_v1"
RUNS_DIRNAME: str = "runs"
RUNS_GEMINI_DIRNAME: str = "runs_gemini"
RUNS_OPENAI_DIRNAME: str = "runs_openai"
METRICS_DIRNAME: str = "metrics"


def build_scene_paths(scene_id: str) -> Dict[str, Path]:
    """
    Build canonical paths for one scene.

    The function does not assume any single variant under the scene tree.
    The function only resolves canonical root folders used by judge scripts.
    """
    if not is_valid_scene_id(scene_id):
        raise ValueError(
            f"Unsupported scene '{scene_id}'. Expected format similar to 'render_01'."
        )
    scene_registry = discover_scene_registry(include_declared=True)
    scene_entry = scene_registry.get(scene_id, {})
    input_dirname = str(scene_entry.get("input_dirname") or f"{scene_id}_in")
    output_dirname = str(scene_entry.get("output_dirname") or f"{scene_id}_out")

    scene_input_root = INPUT_ROOT / input_dirname
    scene_output_root = OUTPUT_ROOT / output_dirname

    return {
        "scene_input_root": scene_input_root,
        "scene_output_root": scene_output_root,
        "dataset_v1_root": scene_output_root / DATASET_VERSION_DIRNAME,
        "runs_root": scene_output_root / RUNS_DIRNAME,
        "runs_gemini_root": scene_output_root / RUNS_GEMINI_DIRNAME,
        "runs_openai_root": scene_output_root / RUNS_OPENAI_DIRNAME,
        "metrics_root": scene_output_root / METRICS_DIRNAME,
    }


def build_active_scene_paths() -> Dict[str, Dict[str, Path]]:
    """
    Build canonical paths for all active scenes.
    """
    return {scene_id: build_scene_paths(scene_id) for scene_id in get_active_scene_ids()}


def resolve_judge_output_scene_id(
    configured_scene_id: Optional[str] = None,
    selection_mode: Optional[str] = None,
    selected_single: Optional[str] = None,
    selected_list: Optional[Iterable[str]] = None,
) -> str:
    """
    Resolve the effective scene used for judge output roots.

    Priority:
    1) explicit configured scene override;
    2) selected single scene when mode is "single";
    3) first active scene from list/all selection.
    """
    explicit_scene = (
        configured_scene_id
        if configured_scene_id is not None
        else JUDGE_OUTPUT_SCENE_ID
    )
    explicit_scene_text = str(explicit_scene).strip() if explicit_scene is not None else ""
    if explicit_scene_text:
        if not is_valid_scene_id(explicit_scene_text):
            raise ValueError(
                f"Unsupported JUDGE_OUTPUT_SCENE_ID '{explicit_scene_text}'. "
                "Expected format similar to 'render_01'."
            )
        return explicit_scene_text

    resolved_selection_mode = selection_mode if selection_mode is not None else SCENE_SELECTION_MODE
    if resolved_selection_mode == "single":
        scene_single = selected_single if selected_single is not None else SELECTED_SCENE_SINGLE
        if not is_valid_scene_id(str(scene_single)):
            raise ValueError(
                f"Unsupported SELECTED_SCENE_SINGLE '{scene_single}'. "
                "Expected format similar to 'render_01'."
            )
        return str(scene_single)

    active_scenes = get_active_scene_ids(
        selection_mode=resolved_selection_mode,
        selected_single=selected_single,
        selected_list=selected_list,
    )
    if active_scenes:
        return str(active_scenes[0])

    # Defensive fallback for inconsistent configuration states.
    if is_valid_scene_id(SELECTED_SCENE_SINGLE):
        return SELECTED_SCENE_SINGLE
    raise ValueError("Unable to resolve judge output scene from current configuration.")


def resolve_judge_roots(scene_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Resolve judge output roots for one effective scene.
    """
    effective_scene_id = scene_id or resolve_judge_output_scene_id()
    scene_paths = build_scene_paths(effective_scene_id)
    judge_results_root = scene_paths["scene_output_root"] / "judge_results"
    return {
        "judge_output_scene_id": effective_scene_id,
        "scene_output_root": scene_paths["scene_output_root"],
        "judge_results_root": judge_results_root,
        "judge_manifest_root": judge_results_root / "manifests",
        "judge_runs_root": judge_results_root / "runs",
        "judge_aggregations_root": judge_results_root / "aggregations",
        "judge_visualizations_root": judge_results_root / "reports",
    }


_RESOLVED_JUDGE_ROOTS = resolve_judge_roots()
JUDGE_OUTPUT_SCENE_ID_EFFECTIVE: str = str(_RESOLVED_JUDGE_ROOTS["judge_output_scene_id"])
JUDGE_RESULTS_ROOT = Path(_RESOLVED_JUDGE_ROOTS["judge_results_root"])
JUDGE_MANIFEST_ROOT = Path(_RESOLVED_JUDGE_ROOTS["judge_manifest_root"])
JUDGE_RUNS_ROOT = Path(_RESOLVED_JUDGE_ROOTS["judge_runs_root"])
JUDGE_AGGREGATIONS_ROOT = Path(_RESOLVED_JUDGE_ROOTS["judge_aggregations_root"])
JUDGE_VISUALIZATIONS_ROOT = Path(_RESOLVED_JUDGE_ROOTS["judge_visualizations_root"])


# -----------------------------------------------------------------------------
# 5) CONTRATTO DEL DATASET CANONICO (dataset_v1)
# -----------------------------------------------------------------------------

# Required sample files expected in each canonical dataset sample directory.
CANONICAL_SAMPLE_REQUIRED_FILES: Mapping[str, str] = {
    "rgb": "rgb.png",
    "mask_edit": "mask_edit.png",
    "mask_protect": "mask_protect.png",
    "mask_border": "mask_border.png",
    "sample_json": "sample.json",
}


# -----------------------------------------------------------------------------
# 6) TIPOLOGIE DI SORGENTI OUTPUT PER IL JUDGE
# -----------------------------------------------------------------------------

SOURCE_TYPE_OPEN_RUN: str = "open_run"
SOURCE_TYPE_GEMINI_SINGLE_TURN: str = "gemini_single_turn"
SOURCE_TYPE_GEMINI_MULTI_TURN: str = "gemini_multi_turn"
SOURCE_TYPE_OPENAI_RUN: str = "openai_run"

JUDGE_SOURCE_TYPES: Tuple[str, ...] = (
    SOURCE_TYPE_OPEN_RUN,
    SOURCE_TYPE_GEMINI_SINGLE_TURN,
    SOURCE_TYPE_GEMINI_MULTI_TURN,
    SOURCE_TYPE_OPENAI_RUN,
)

# This map documents the canonical source root tied to each source type.
# The paths are relative to the scene output root and keep source families distinct.
JUDGE_SOURCE_ROOT_BY_TYPE: Mapping[str, str] = {
    SOURCE_TYPE_OPEN_RUN: RUNS_DIRNAME,
    SOURCE_TYPE_GEMINI_SINGLE_TURN: f"{RUNS_GEMINI_DIRNAME}/single_turn",
    SOURCE_TYPE_GEMINI_MULTI_TURN: f"{RUNS_GEMINI_DIRNAME}/multi_turn",
    SOURCE_TYPE_OPENAI_RUN: RUNS_OPENAI_DIRNAME,
}


# -----------------------------------------------------------------------------
# 7) CONFIGURAZIONE MODELLO JUDGE (Qwen3-VL)
# -----------------------------------------------------------------------------

JUDGE_MODEL_ID: str = "Qwen/Qwen3-VL-8B-Instruct"

# These parameters are centralized for future model-loading scripts.
USE_FLASH_ATTENTION_2: bool = False
TORCH_DTYPE_MODE: str = "bfloat16"
DEVICE_MAP_MODE: str = "auto"

# These generation defaults are shared across future judge runners.
# The default token budget is raised as a safety margin against structured
# output truncation in judge_output_v2 payloads.
MAX_NEW_TOKENS: int = 4096
DO_SAMPLE: bool = False
TEMPERATURE: float = 0.0
TOP_P: float = 1.0
TOP_K: Optional[int] = None
REPETITION_PENALTY: Optional[float] = None
PRESENCE_PENALTY: Optional[float] = None

# The generation profile documents the intended policy:
# - greedy_reproducible: deterministic benchmark-oriented profile.
# - sampled_qwen_recommended: stochastic profile closer to Qwen3-VL recommendations.
JUDGE_GENERATION_PROFILE: Literal[
    "greedy_reproducible",
    "sampled_qwen_recommended",
] = "sampled_qwen_recommended"

# The sampled profile defaults remain explicit and centralized.
# The values are aligned with the intended stochastic VL usage profile.
SAMPLED_PROFILE_TEMPERATURE: float = 0.7
SAMPLED_PROFILE_TOP_P: float = 0.95
SAMPLED_PROFILE_TOP_K: Optional[int] = 50
SAMPLED_PROFILE_REPETITION_PENALTY: Optional[float] = 1.05
SAMPLED_PROFILE_PRESENCE_PENALTY: Optional[float] = 1.5


# -----------------------------------------------------------------------------
# 8) VERSIONAMENTO DEL PROTOCOLLO JUDGE
# -----------------------------------------------------------------------------

JUDGE_SYSTEM_VERSION: str = "judge_system_v1"
JUDGE_PROMPT_VERSION: str = "judge_prompt_v1"
JUDGE_RUBRIC_VERSION: str = "judge_rubric_v1"
JUDGE_MANIFEST_VERSION: str = "judge_manifest_v1"
# The legacy output version value is preserved for read compatibility paths.
JUDGE_OUTPUT_VERSION: str = "judge_output_v1"

# This target output contract version drives the official item payload contract.
# The value keeps legacy read support in downstream scripts.
TARGET_JUDGE_OUTPUT_VERSION: str = "judge_output_v2"

# This toggle enables the extended descriptive fields in v2 item payloads.
ENABLE_EXECUTIVE_SUMMARY_FIELDS: bool = True

# This toggle enables semantic drift checks between direct parse and repaired payload.
ENABLE_SEMANTIC_DRIFT_CHECK: bool = True

# This threshold bounds score drift tolerated during repair for each criterion.
MAX_SCORE_DELTA_ALLOWED_DURING_REPAIR: int = 1

# This policy controls how semantic drift is handled when detected.
# - mark_only: the item is flagged but preserved as valid if schema is valid.
# - fail_on_drift: the item is treated as controlled failure.
SEMANTIC_DRIFT_POLICY: Literal["mark_only", "fail_on_drift"] = "mark_only"

# These toggles control per-item artifact persistence for auditability.
SAVE_RAW_RESPONSE: bool = True
SAVE_REPAIR_RESPONSE: bool = True
SAVE_ITEM_DIAGNOSTICS: bool = True

# This toggle enables the simplified output layout centered on run folders.
USE_SIMPLIFIED_JUDGE_LAYOUT: bool = True

# This toggle keeps compatibility readers for legacy deeply nested layouts.
KEEP_LEGACY_LAYOUT_READ_COMPATIBILITY: bool = True

# This threshold marks low-sample groups in comparative visualizations.
MIN_VALID_ITEMS_FOR_COMPARATIVE_PLOT: int = 3

# When enabled, subset runs produce additional selected-only figures
# while preserving the global figures that include all groups.
VISUALIZE_SELECTED_GROUPS_ONLY_FOR_SUBSET: bool = True

# This toggle controls optional status distribution plots produced from
# structured qualitative labels returned by the judge payload.
VISUALIZE_STRUCTURED_STATUS_DISTRIBUTIONS: bool = True


# -----------------------------------------------------------------------------
# 9) PARAMETRI COMUNI DEL PROTOCOLLO JUDGE
# -----------------------------------------------------------------------------

# The primary input pair is original image plus generated image.
JUDGE_INCLUDE_ORIGINAL_IMAGE: bool = True
JUDGE_INCLUDE_GENERATED_IMAGE: bool = True

# Quantitative metrics M1-M6 are excluded from primary qualitative evaluation.
JUDGE_INCLUDE_METRICS_M1_M6_IN_PRIMARY_EVAL: bool = False

# The qualitative method is explicitly single-output rubric-based.
JUDGE_EVALUATION_MODE: str = "single_output_rubric_based"

# The initial active criteria set is fixed to J1-J6.
JUDGE_ACTIVE_CRITERIA: Tuple[str, ...] = ("J1", "J2", "J3", "J4", "J5", "J6")

# The protocol can support optional mask input in future iterations.
JUDGE_MASK_INPUT_SUPPORTED: bool = True
JUDGE_MASK_INPUT_ENABLED_BY_DEFAULT: bool = False

# This toggle enables optional mask_edit image injection in runner prompts.
# The default remains disabled to preserve the current baseline behavior.
JUDGE_INCLUDE_MASK_EDIT_IMAGE: bool = False

# This mode controls optional mask reference usage in the judge prompt.
# - disabled: never send mask image.
# - auto: send mask image only when available and readable.
# - always: require mask image for every item and fail when missing.
JUDGE_INCLUDE_MASK_EDIT_IMAGE_MODE: Literal["disabled", "auto", "always"] = "auto"

# This warning block highlights low-discriminative subsets where many valid
# items share identical J1-J6 score vectors.
IDENTICAL_SCORE_VECTOR_WARNING_MAX_VALID_ITEMS: int = 8
IDENTICAL_SCORE_VECTOR_WARNING_RATIO_THRESHOLD: float = 0.8


# -----------------------------------------------------------------------------
# 10) SELEZIONE ITEM DEL JUDGE
# -----------------------------------------------------------------------------

# The selection mode controls which manifest items are sent to the judge runner.
# - folders/discover_all: il runner lavora su tutti i record validi del manifest.
# - items: il runner usa selezione list su path immagine espliciti.
JUDGE_ITEM_SELECTION_MODE: Literal["all", "list"] = (
    "list" if JUDGE_MANIFEST_INPUT_MODE == "items" else "all"
)

# This semantic selection mode is used in run metadata and reports.
# The value describes the intentional subset strategy and is not an error flag.
SELECTION_MODE: Literal[
    "full_manifest",
    "manual_subset",
    "filtered_subset",
    "max_items_subset",
    "debug_subset",
] = ("full_manifest" if JUDGE_MANIFEST_INPUT_MODE == "discover_all" else "manual_subset")

# This flag declares whether the run is intentionally a subset of available items.
IS_SUBSET_RUN: bool = JUDGE_MANIFEST_INPUT_MODE != "discover_all"

# This reason is reported in manifests, summaries, aggregations, and visualizations.
SUBSET_REASON: str = (
    "discovery completa su tutte le sorgenti disponibili"
    if JUDGE_MANIFEST_INPUT_MODE == "discover_all"
    else (
        "selezione manuale per cartelle per analisi qualitativa"
        if JUDGE_MANIFEST_INPUT_MODE == "folders"
        else "selezione manuale per immagini specifiche"
    )
)

# This source documents which selection mechanism generated the selected universe.
SELECTION_SOURCE: Literal[
    "config_manual_folders",
    "config_manual_list",
    "filtered_manifest",
    "max_items",
    "explicit_item_ids",
    "full_manifest",
] = (
    "full_manifest"
    if JUDGE_MANIFEST_INPUT_MODE == "discover_all"
    else ("config_manual_folders" if JUDGE_MANIFEST_INPUT_MODE == "folders" else "config_manual_list")
)

# This optional hint is used as fallback when total_available_manifest_items
# cannot be reconstructed from run summary counters and global manifest rows.
# The hint never overrides real counts when available.
AVAILABLE_ITEMS_COUNT_HINT: Optional[int] = None

# This list enables explicit selection by manifest relative_generated_path.
# In modalita folders/discover_all resta vuota e il runner processa tutti i
# record validi del manifest.
JUDGE_SELECTED_RELATIVE_GENERATED_PATHS: Tuple[str, ...] = tuple(
    _normalize_rel_path(path)
    for path in JUDGE_MANIFEST_INPUT_ITEMS
)


# This optional list enables explicit selection by stable synthetic item key.
# The key format is generated by build_manifest_item_selector_key(...).
JUDGE_SELECTED_ITEM_KEYS: Tuple[str, ...] = ()

# This default limit is applied by the runner when CLI --max-items is not used.
# None means no default limit is applied.
JUDGE_MAX_ITEMS_DEFAULT: Optional[int] = None


def resolve_manifest_folder_entries(scene_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Risolve il pannello cartelle in entry normalizzate e path assoluti.

    Le cartelle relative vengono risolte sotto output/<scene>_out.
    Le cartelle assolute o già project-relative da root "output/..." restano supportate.
    """
    effective_scene = str(scene_id or JUDGE_PANEL_SCENE_ID).strip()
    scene_output_root = build_scene_paths(effective_scene)["scene_output_root"]

    resolved: List[Dict[str, Any]] = []
    for raw_entry in JUDGE_MANIFEST_INPUT_FOLDERS:
        folder_rel_raw = normalize_non_empty_text(raw_entry.get("folder_rel"))
        if not folder_rel_raw:
            continue
        folder_rel_norm = _normalize_rel_path(folder_rel_raw)
        source_type = normalize_non_empty_text(raw_entry.get("source_type"))

        folder_rel_path = Path(folder_rel_norm)
        if folder_rel_path.is_absolute():
            folder_abs = folder_rel_path
        elif folder_rel_norm.lower().startswith("output/"):
            folder_abs = PROJECT_ROOT / folder_rel_path
        else:
            folder_abs = scene_output_root / folder_rel_path

        resolved.append(
            {
                "scene_id": effective_scene,
                "source_type": source_type,
                "folder_rel": folder_rel_norm,
                "folder_abs": folder_abs,
            }
        )
    return resolved


def build_manifest_item_selector_key(record: Mapping[str, Any]) -> str:
    """
    Build a stable synthetic selector key for one manifest record.

    The helper keeps key generation centralized so list-based selection can use
    both relative path and key-based selectors without duplicated logic.
    """
    scene_id = str(record.get("scene_id") or "na")
    sample_id = str(record.get("sample_id") or "na")
    source_type = str(record.get("source_type") or "na")
    run_family = str(record.get("run_family") or "na")
    run_id = str(record.get("run_id") or "na")
    relative_generated_path = str(
        record.get("relative_generated_path")
        or record.get("generated_image_path")
        or "na"
    )
    return "|".join(
        [
            scene_id,
            sample_id,
            source_type,
            run_family,
            run_id,
            relative_generated_path,
        ]
    )


# -----------------------------------------------------------------------------
# 11) MODALITA DI DEBUG
# -----------------------------------------------------------------------------

DEBUG_MODE: bool = False
DEBUG_MAX_SCENES: int = 1
DEBUG_MAX_ITEMS_PER_SOURCE: int = 10
DEBUG_MAX_TOTAL_ITEMS: int = 50


# -----------------------------------------------------------------------------
# 12) UTILITY LEGGERE
# -----------------------------------------------------------------------------

def resolve_active_project_root(
    runtime_mode: str = RUNTIME_MODE,
    use_google_drive: bool = USE_GOOGLE_DRIVE,
) -> Path:
    """
    Resolve the active project root from the configured runtime context.

    The function keeps runtime resolution centralized so future scripts can
    import one shared behavior.
    """
    if runtime_mode == "colab":
        if use_google_drive:
            return GOOGLE_DRIVE_PROJECT_ROOT
        return Path("/content") / "constraint-driven-generative-rendering"

    if runtime_mode == "local":
        return LOCAL_PROJECT_ROOT

    raise ValueError(
        f"Unsupported RUNTIME_MODE '{runtime_mode}'. Expected 'local' or 'colab'."
    )


def resolve_hf_cache_root(runtime_mode: str = RUNTIME_MODE) -> Path:
    """
    Resolve the active Hugging Face cache root from the runtime mode.

    The Colab target path is fixed to /content/hf_cache by project requirement.
    The local mode prioritizes the explicit Windows cache and falls back to a
    project-local cache path if the primary path is unavailable.
    """
    if runtime_mode == "colab":
        return HF_CACHE_COLAB_ROOT
    if runtime_mode == "local":
        return _resolve_local_hf_cache_root()

    raise ValueError(
        f"Unsupported RUNTIME_MODE '{runtime_mode}'. Expected 'local' or 'colab'."
    )


def extract_scene_id_from_relative_generated_path(path_value: str) -> Optional[str]:
    """
    Extract scene ID from a generated-image relative path when present.

    Supported examples:
    - output/render_01_out/runs/...
    - render_02_out/runs/...
    """
    normalized = str(path_value).replace("\\", "/").strip().lower()
    if not normalized:
        return None

    patterns = (
        r"(?:^|/)output/(?P<scene>render_[a-z0-9]+(?:_[a-z0-9]+)*)_out(?:/|$)",
        r"(?:^|/)(?P<scene>render_[a-z0-9]+(?:_[a-z0-9]+)*)_out(?:/|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if not match:
            continue
        scene_id = str(match.group("scene"))
        if is_valid_scene_id(scene_id):
            return scene_id
    return None


def build_manual_selector_scene_diagnostics(
    selected_relative_paths: Sequence[str],
    active_scene_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build diagnostics about coherence between active scene and manual selectors.
    """
    effective_scene = active_scene_id or JUDGE_OUTPUT_SCENE_ID_EFFECTIVE
    cleaned_paths = [str(path_value).strip() for path_value in selected_relative_paths if str(path_value).strip()]

    mismatched_paths: List[str] = []
    unresolved_scene_paths: List[str] = []
    parsed_scene_ids: List[str] = []
    for path_value in cleaned_paths:
        inferred_scene = extract_scene_id_from_relative_generated_path(path_value)
        if inferred_scene is None:
            unresolved_scene_paths.append(path_value)
            continue
        parsed_scene_ids.append(inferred_scene)
        if inferred_scene != effective_scene:
            mismatched_paths.append(path_value)

    parsed_scene_ids_unique = sorted(set(parsed_scene_ids))
    return {
        "active_scene_id": effective_scene,
        "selectors_count": len(cleaned_paths),
        "parsed_scene_ids": parsed_scene_ids_unique,
        "mismatch_count": len(mismatched_paths),
        "unresolved_scene_count": len(unresolved_scene_paths),
        "has_scene_mismatch": bool(mismatched_paths),
        "mismatched_selectors": mismatched_paths,
        "unresolved_selectors": unresolved_scene_paths,
    }


def build_judge_runtime_diagnostics() -> Dict[str, Any]:
    """
    Build lightweight diagnostics about scene selection and judge roots.
    """
    active_scenes = get_active_scene_ids()
    panel_scene = JUDGE_PANEL_SCENE_ID
    panel_folder_entries = resolve_manifest_folder_entries(scene_id=panel_scene)
    selector_diag = build_manual_selector_scene_diagnostics(
        selected_relative_paths=JUDGE_SELECTED_RELATIVE_GENERATED_PATHS,
        active_scene_id=JUDGE_OUTPUT_SCENE_ID_EFFECTIVE,
    )
    return {
        "scene_selection_mode": SCENE_SELECTION_MODE,
        "active_scene_ids": list(active_scenes),
        "active_scene_count": len(active_scenes),
        "selected_scene_single": SELECTED_SCENE_SINGLE,
        "judge_output_scene_id_configured": JUDGE_OUTPUT_SCENE_ID,
        "judge_output_scene_id_effective": JUDGE_OUTPUT_SCENE_ID_EFFECTIVE,
        "judge_results_root": str(JUDGE_RESULTS_ROOT),
        "judge_panel_scene_id": panel_scene,
        "judge_manifest_input_mode": JUDGE_MANIFEST_INPUT_MODE,
        "judge_manifest_input_folders_count": len(panel_folder_entries),
        "judge_manifest_input_folders": [
            {
                "scene_id": entry.get("scene_id"),
                "source_type": entry.get("source_type"),
                "folder_rel": entry.get("folder_rel"),
                "folder_abs": str(entry.get("folder_abs")),
            }
            for entry in panel_folder_entries
        ],
        "judge_manifest_input_items_count": len(JUDGE_MANIFEST_INPUT_ITEMS),
        "judge_manifest_input_items": list(JUDGE_MANIFEST_INPUT_ITEMS),
        "judge_manual_selector_scene_diagnostics": selector_diag,
    }


def resolve_judge_generation_parameters() -> Dict[str, Any]:
    """
    Resolve generation parameters from the centralized judge profile.

    The function keeps one explicit decision point for:
    - reproducible greedy profile used in benchmark-style runs;
    - sampled profile aligned with Qwen3-VL-oriented recommendations.
    """
    if JUDGE_GENERATION_PROFILE == "greedy_reproducible":
        return {
            "profile": JUDGE_GENERATION_PROFILE,
            "max_new_tokens": int(MAX_NEW_TOKENS),
            "do_sample": False,
            "temperature": float(TEMPERATURE),
            "top_p": float(TOP_P),
            "top_k": TOP_K,
            "repetition_penalty": REPETITION_PENALTY,
            "presence_penalty": PRESENCE_PENALTY,
            "profile_note": (
                "Profilo greedy deterministico usato come deviazione intenzionale "
                "dal profilo sampled ufficiale per favorire riproducibilita."
            ),
        }

    if JUDGE_GENERATION_PROFILE == "sampled_qwen_recommended":
        return {
            "profile": JUDGE_GENERATION_PROFILE,
            "max_new_tokens": int(MAX_NEW_TOKENS),
            "do_sample": True,
            "temperature": float(SAMPLED_PROFILE_TEMPERATURE),
            "top_p": float(SAMPLED_PROFILE_TOP_P),
            "top_k": SAMPLED_PROFILE_TOP_K,
            "repetition_penalty": SAMPLED_PROFILE_REPETITION_PENALTY,
            "presence_penalty": SAMPLED_PROFILE_PRESENCE_PENALTY,
            "profile_note": (
                "Profilo sampled orientato a raccomandazioni Qwen3-VL. "
                "Il comportamento resta non deterministico."
            ),
        }

    raise ValueError(
        "Unsupported JUDGE_GENERATION_PROFILE. "
        "Expected 'greedy_reproducible' or 'sampled_qwen_recommended'."
    )


def to_project_relative(path_value: Path, project_root: Path = PROJECT_ROOT) -> Path:
    """
    Convert an absolute path to project-relative form when possible.

    The helper supports future manifest generation where relative paths are
    preferred for portability across local and Colab runtimes.
    """
    try:
        return path_value.resolve().relative_to(project_root.resolve())
    except Exception:
        return path_value


def ensure_judge_output_dirs() -> Dict[str, Path]:
    """
    Ensure that the judge output directories exist.

    The helper is intentionally limited to directory creation and path return.
    """
    roots = {
        "judge_results_root": JUDGE_RESULTS_ROOT,
        "judge_manifest_root": JUDGE_MANIFEST_ROOT,
        "judge_runs_root": JUDGE_RUNS_ROOT,
        "judge_aggregations_root": JUDGE_AGGREGATIONS_ROOT,
        "judge_visualizations_root": JUDGE_VISUALIZATIONS_ROOT,
    }

    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)

    return roots


def get_judge_aggregations_current_root() -> Path:
    """
    Return the standard "current" aggregation root for simplified layout.
    """
    return JUDGE_AGGREGATIONS_ROOT / "current"


def get_judge_reports_current_root() -> Path:
    """
    Return the standard "current" reports root for simplified layout.
    """
    return JUDGE_VISUALIZATIONS_ROOT / "current"


def get_judge_aggregations_release_root(release_tag: str) -> Path:
    """
    Build a release aggregation root path under the simplified layout.
    """
    return JUDGE_AGGREGATIONS_ROOT / "releases" / release_tag


def get_judge_reports_release_root(release_tag: str) -> Path:
    """
    Build a release reports root path under the simplified layout.
    """
    return JUDGE_VISUALIZATIONS_ROOT / "releases" / release_tag


def config_to_dict() -> Dict[str, Any]:
    """
    Serialize core configuration values into a plain dictionary.

    The helper is designed for lightweight logging and reproducibility metadata.
    """
    active_scenes = get_active_scene_ids()
    discovered_scene_registry = discover_scene_registry(include_declared=True)
    resolved_generation = resolve_judge_generation_parameters()
    runtime_diagnostics = build_judge_runtime_diagnostics()
    active_scene_paths = {
        scene_id: {
            key: str(value) if isinstance(value, Path) else str(value)
            for key, value in build_scene_paths(scene_id).items()
        }
        for scene_id in active_scenes
    }

    return {
        "runtime": {
            "runtime_mode": RUNTIME_MODE,
            "use_google_drive": USE_GOOGLE_DRIVE,
            "google_drive_project_root": str(GOOGLE_DRIVE_PROJECT_ROOT),
            "local_project_root": str(LOCAL_PROJECT_ROOT),
            "project_root": str(PROJECT_ROOT),
            "input_root": str(INPUT_ROOT),
            "output_root": str(OUTPUT_ROOT),
            "src_root": str(SRC_ROOT),
            "hf_cache_root": str(HF_CACHE_ROOT),
        },
        "judge_roots": {
            "judge_output_scene_id_configured": JUDGE_OUTPUT_SCENE_ID,
            "judge_output_scene_id_effective": JUDGE_OUTPUT_SCENE_ID_EFFECTIVE,
            "judge_results_root": str(JUDGE_RESULTS_ROOT),
            "judge_manifest_root": str(JUDGE_MANIFEST_ROOT),
            "judge_runs_root": str(JUDGE_RUNS_ROOT),
            "judge_aggregations_root": str(JUDGE_AGGREGATIONS_ROOT),
            "judge_visualizations_root": str(JUDGE_VISUALIZATIONS_ROOT),
            "judge_aggregations_current_root": str(get_judge_aggregations_current_root()),
            "judge_reports_current_root": str(get_judge_reports_current_root()),
            "manifest_path_mode": MANIFEST_PATH_MODE,
            "judge_run_id_time_format": JUDGE_RUN_ID_TIME_FORMAT,
            "judge_run_id_collision_width": JUDGE_RUN_ID_COLLISION_WIDTH,
            "judge_item_dir_prefix": JUDGE_ITEM_DIR_PREFIX,
            "judge_item_dir_slug_max_len": JUDGE_ITEM_DIR_SLUG_MAX_LEN,
            "judge_item_dir_max_path_safe_len": JUDGE_ITEM_DIR_MAX_PATH_SAFE_LEN,
        },
        "scene_selection": {
            "supported_scenes": list(sorted(discovered_scene_registry.keys())),
            "supported_scenes_declared": list(SUPPORTED_SCENES),
            "supported_scenes_discovered": list(sorted(discovered_scene_registry.keys())),
            "scene_selection_mode": SCENE_SELECTION_MODE,
            "selected_scene_single": SELECTED_SCENE_SINGLE,
            "selected_scenes_list": list(SELECTED_SCENES_LIST),
            "active_scenes": active_scenes,
            "active_scene_count": len(active_scenes),
            "active_scene_paths": active_scene_paths,
        },
        "dataset_contract": {
            "required_files": dict(CANONICAL_SAMPLE_REQUIRED_FILES),
        },
        "judge_sources": {
            "source_types": list(JUDGE_SOURCE_TYPES),
            "source_root_by_type": dict(JUDGE_SOURCE_ROOT_BY_TYPE),
        },
        "judge_model": {
            "judge_model_id": JUDGE_MODEL_ID,
            "use_flash_attention_2": USE_FLASH_ATTENTION_2,
            "torch_dtype_mode": TORCH_DTYPE_MODE,
            "device_map_mode": DEVICE_MAP_MODE,
            "generation_profile": JUDGE_GENERATION_PROFILE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": DO_SAMPLE,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "top_k": TOP_K,
            "repetition_penalty": REPETITION_PENALTY,
            "presence_penalty": PRESENCE_PENALTY,
            "resolved_generation": resolved_generation,
        },
        "judge_versions": {
            "judge_system_version": JUDGE_SYSTEM_VERSION,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "judge_rubric_version": JUDGE_RUBRIC_VERSION,
            "judge_manifest_version": JUDGE_MANIFEST_VERSION,
            "judge_output_version": JUDGE_OUTPUT_VERSION,
            "target_judge_output_version": TARGET_JUDGE_OUTPUT_VERSION,
        },
        "judge_protocol": {
            "judge_include_original_image": JUDGE_INCLUDE_ORIGINAL_IMAGE,
            "judge_include_generated_image": JUDGE_INCLUDE_GENERATED_IMAGE,
            "judge_include_metrics_m1_m6_in_primary_eval": JUDGE_INCLUDE_METRICS_M1_M6_IN_PRIMARY_EVAL,
            "judge_evaluation_mode": JUDGE_EVALUATION_MODE,
            "judge_active_criteria": list(JUDGE_ACTIVE_CRITERIA),
            "judge_mask_input_supported": JUDGE_MASK_INPUT_SUPPORTED,
            "judge_mask_input_enabled_by_default": JUDGE_MASK_INPUT_ENABLED_BY_DEFAULT,
            "judge_include_mask_edit_image": JUDGE_INCLUDE_MASK_EDIT_IMAGE,
            "judge_include_mask_edit_image_mode": JUDGE_INCLUDE_MASK_EDIT_IMAGE_MODE,
            "enable_executive_summary_fields": ENABLE_EXECUTIVE_SUMMARY_FIELDS,
            "enable_semantic_drift_check": ENABLE_SEMANTIC_DRIFT_CHECK,
            "max_score_delta_allowed_during_repair": MAX_SCORE_DELTA_ALLOWED_DURING_REPAIR,
            "semantic_drift_policy": SEMANTIC_DRIFT_POLICY,
            "identical_score_vector_warning_max_valid_items": IDENTICAL_SCORE_VECTOR_WARNING_MAX_VALID_ITEMS,
            "identical_score_vector_warning_ratio_threshold": IDENTICAL_SCORE_VECTOR_WARNING_RATIO_THRESHOLD,
            "save_raw_response": SAVE_RAW_RESPONSE,
            "save_repair_response": SAVE_REPAIR_RESPONSE,
            "save_item_diagnostics": SAVE_ITEM_DIAGNOSTICS,
            "use_simplified_judge_layout": USE_SIMPLIFIED_JUDGE_LAYOUT,
            "keep_legacy_layout_read_compatibility": KEEP_LEGACY_LAYOUT_READ_COMPATIBILITY,
            "min_valid_items_for_comparative_plot": MIN_VALID_ITEMS_FOR_COMPARATIVE_PLOT,
            "visualize_selected_groups_only_for_subset": VISUALIZE_SELECTED_GROUPS_ONLY_FOR_SUBSET,
            "visualize_structured_status_distributions": VISUALIZE_STRUCTURED_STATUS_DISTRIBUTIONS,
        },
        "debug": {
            "debug_mode": DEBUG_MODE,
            "debug_max_scenes": DEBUG_MAX_SCENES,
            "debug_max_items_per_source": DEBUG_MAX_ITEMS_PER_SOURCE,
            "debug_max_total_items": DEBUG_MAX_TOTAL_ITEMS,
        },
        "judge_item_selection": {
            "judge_panel_scene_id": JUDGE_PANEL_SCENE_ID,
            "judge_manifest_input_mode": JUDGE_MANIFEST_INPUT_MODE,
            "judge_manifest_input_folders": [
                {
                    "scene_id": entry.get("scene_id"),
                    "source_type": entry.get("source_type"),
                    "folder_rel": entry.get("folder_rel"),
                    "folder_abs": str(entry.get("folder_abs")),
                }
                for entry in resolve_manifest_folder_entries(scene_id=JUDGE_PANEL_SCENE_ID)
            ],
            "judge_manifest_input_items": list(JUDGE_MANIFEST_INPUT_ITEMS),
            "judge_item_selection_mode": JUDGE_ITEM_SELECTION_MODE,
            "list_mode_safety_note": (
                "Quando judge_item_selection_mode='list' e i selettori non sono vuoti, "
                "la copertura e intenzionalmente parziale e deve essere trattata come subset."
            ),
            "selection_mode": SELECTION_MODE,
            "selection_source": SELECTION_SOURCE,
            "is_subset_run": IS_SUBSET_RUN,
            "subset_reason": SUBSET_REASON,
            "available_items_count_hint": AVAILABLE_ITEMS_COUNT_HINT,
            "judge_selected_relative_generated_paths": list(
                JUDGE_SELECTED_RELATIVE_GENERATED_PATHS
            ),
            "judge_selected_item_keys": list(JUDGE_SELECTED_ITEM_KEYS),
            "judge_max_items_default": JUDGE_MAX_ITEMS_DEFAULT,
            "manual_selector_scene_diagnostics": runtime_diagnostics.get(
                "judge_manual_selector_scene_diagnostics"
            ),
        },
        "judge_runtime_diagnostics": runtime_diagnostics,
    }
