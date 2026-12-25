# Milestone 2.8 — Dashboard Localization (Brazilian Portuguese) Plan

## Goal

Localize the entire optional Visual Training interface and Episode Replay into Brazilian Portuguese (`pt-BR`) without changing training, behavior collection, persistence, replay semantics, comparison calculations, CLI flags, schemas, or internal identifiers.

## Architecture

- `src/ai/visualizer/translations/__init__.py` provides `DEFAULT_LOCALE = "pt_BR"`, locale normalization, and `get_translations(locale)` catalog loading. Adding another language means adding a sibling catalog module and registering the locale; rendering code continues to request catalog sections/keys.
- `src/ai/visualizer/translations/pt_br.py` centralizes UI strings in grouped dictionaries: common messages/states, navigation/footer hints, view labels, axis labels, direction labels, statuses, overview/fitness/species/diversity/experiments cards, movement/jumps/obstacles/enemies/behavior/comparison labels, comparison fields/warnings, replay controls/labels, event descriptions, and pattern descriptions/explanations.
- `TrainingViewer` accepts `locale` (default `pt_BR`), stores the selected catalog, and resolves all user-facing text through `_tr` / dictionary access plus localized helper functions. Internal view identifiers (`overview`, `movement`, etc.), pattern IDs (`IDLE`, `REPETITIVE_JUMPING`, ...), event kinds, metadata schema keys, behavior metric keys, experiment IDs, paths, and fingerprints remain unchanged.
- Pattern explanations stored in Phase 1 artifacts stay untouched; the presentation layer formats Portuguese explanations from the existing pattern identifier, persisted metrics, and recorded behavior sample count. Stagnation and comparison warnings are localized from the existing structured indicators/warning strings without changing analytics or comparison results.

## Scope

**Localized:** all 11 dashboard views (Overview, Fitness, Species, Diversity, Experiments, Movement, Jumps, Obstacles, Enemies, Behavior, Comparison), Episode Replay, pause overlay, current-view badge, navigation footers, chart titles/axes/legends, empty/unavailable placeholders, statuses, experiment display statuses, event descriptions, compatibility warnings, behavioral pattern explanations, and technical-value display labels (for example `SIM`/`NÃO`, `INDISPONÍVEL`).

**Intentionally English:** source identifiers; CLI arguments/output unchanged; experiment IDs/names/paths/fingerprints; internal pattern IDs; artifact/event metadata keys and raw enum values; persistence schemas; developer-facing exceptions/logs; README and documentation. Unavailable values remain `-` (and `INDISPONÍVEL` where the UI previously showed `UNAVAILABLE`).

## Pixel font support

Added 5×7 glyphs for both uppercase and lowercase forms: `Á á Â â Ã ã À à É é Ê ê Í í Ó ó Ô ô Õ õ Ú ú Ç ç`, plus `;`, `{`, `}` used by translated text. Existing glyphs, keyboard symbols, and fallback behavior are preserved. Tests verify every catalog character has a glyph, all glyphs are 7 rows × 5 columns, accented glyphs differ from `?`, and strings render non-empty surfaces at the existing pixel scale.

## Layout and readability

- Kept the 960×540 game viewport, 640-pixel dashboard panel, pixel-art palette, and centralized `DashboardTypography` scales (title 3; headings/labels/values/annotations/legends/footer 2).
- Adapted long Portuguese labels using: full-width rows in Movement/Obstacles/Enemies/Jumps metric cards; side-by-side Movement position/velocity charts; wrapped card/chart titles and axis hints; width-aware fitting for values and comparison cells; dedicated compatibility-warning and stagnation cards.
- Overview card widths were tuned so longer Portuguese player-state and generation-statistics lines fit without clipping.
- All text rectangles are verified inside the panel with no overlapping text rectangles at default `1600×540` and larger `1920×720` windows.
- Comparison keeps the existing structure: metric table (English internal data keys mapped to Portuguese display labels), availability placeholders, compatibility warnings card, up to two episode columns with a localized `EXIBINDO 2 DE N` note.
- Replay keeps SPACE play/pause, LEFT/RIGHT stepping, UP/DOWN/TAB event navigation, HOME restart, +/- speed, R return, ESC/window-close interruption, and explicit position-unavailable behavior.

## Tests and validation

- Added `tests/test_dashboard_translations.py` covering catalog completeness/locale handling, all 11 view labels/navigation, plan-to-render key coverage via AST, internal identifier preservation, glyph coverage/rendering, localized pattern explanations/stagnation warnings/replay events/statuses/comparison warnings, and unavailable values.
- Updated existing dashboard assertions to Portuguese while retaining the same behavior checks; updated typography tests for Portuguese labels and whitespace-normalized wrapped chart titles.
- Preserved all headless, training, persistence, behavior reader/replay/comparison, and CLI tests unchanged.
- Full suite command: `.venv/bin/python -m pytest -q --disable-warnings`.

## Screenshots

- Updated `tools/capture_dashboard_screenshots.py` to emit:
  - `docs/screenshots/visual_training_pt_br.png`
  - `docs/screenshots/behavior_overview_pt_br.png`
  - `docs/screenshots/behavior_dashboard_pt_br.png`
  - `docs/screenshots/behavior_replay_pt_br.png`
- Existing English screenshots are preserved. Generated screenshots were visually inspected for accents, readable cards, graph labels, replay metadata, and panel bounds.

## Known limitations

- Only `pt_BR` is supplied; undefined locales raise a clear `ValueError`.
- Internal pattern identifiers, event kinds, artifact metadata field names, experiment IDs/paths/fingerprints, CLI output, code/log errors, and documentation intentionally remain English.
- Replay continues to be an event-driven recorded-trajectory schematic, not a full world reconstruction.
- Comparison still displays two episode columns at once (`EXIBINDO 2 DE N`) while the comparison data/API retains all entries.
- Truly long arbitrary user values (for example very long experiment paths) wrap or use pixel-fit truncation; source data is never changed.
