# Paper 1 SpreadsheetBench Full Protocol

This self-contained protocol package includes the clean VAL16 S0-S3 implementation
under `val16_protocol/` and its accepted freeze artifacts under
`qualification/VAL16/`. The formal TEST280 S1 only imports and hash-freezes
existing seed-42 artifacts; it never runs evolution or changes a skill.

```bash
PKG=SpreadsheetBench.paper1_final.paper1_spreadsheet_final
ROOT=outputs/paper1_final/spreadsheetbench/qwen35_9b_seed42_eval42_repeat3

uv run --no-sync python -m "$PKG" S0 freeze --root "$ROOT"
uv run --no-sync python -m "$PKG" S1 import --root "$ROOT"
uv run --no-sync python -m "$PKG" S4 --root "$ROOT" --arm skillopt --repeat 1 \
  --base-url http://127.0.0.1:18042/v1 --workers 24
```

Run each of four arms and repeats 1–3 separately. H0–H3 are primary; H4 is diagnostic. Every task uses the same frozen package, with no retrieval or routing. The base URL must be a seed-42 proxy over the endpoints assigned to that arm/repeat.

## VAL16 S0-S3

The qualification implementation is available from the final package itself:

```bash
uv run --no-sync python -m \
  SpreadsheetBench.paper1_final.paper1_spreadsheet_final.val16_protocol --help
```

The checked-in `qualification/VAL16/` artifacts are the accepted gate for the
full protocol. Do not rerun S1 evolution for TEST280. Full S1 is an import-only
artifact freeze (`evolution_calls: 0`).

## S9 Budget Sensitivity

S9 is a separate H2-only diagnostic. Qualify all 12 VAL16 cells before any TEST280 S9 run:

```bash
uv run --no-sync python -m "$PKG" S9 run --root "$ROOT" --split val16 \
  --budget Low --arm no_skill --base-url http://127.0.0.1:18042/v1 --workers 16

uv run --no-sync python -m "$PKG" S9 freeze --root "$ROOT"
```

Repeat the first command for Low, Medium, and High crossed with all four arms. S9 changes only the common token, turn, and timeout budget. It is diagnostic and is never merged into primary S4.
