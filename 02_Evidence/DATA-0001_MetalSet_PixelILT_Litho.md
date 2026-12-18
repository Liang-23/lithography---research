---
schema_version: "1.0"
id: DATA-0001
type: data-record
title: "MetalSet matched pixelILT/litho/resist/printed quadruples (external candidate)"
data_type: image-quadruple
lifecycle_status: draft
authority_class: working
authority_scope: data-provenance-only
created_by: ai
content_origin: mixed
created_at: 2026-09-21
updated_at: 2026-12-18
owner: project-lead
review_status: unreviewed
reviewed_by:
approved_by:
approval_ref:
core_alignment: pass
data_state: registered
split_state: exp0004-manifests-frozen
source_ids: []
parent_data_ids: []
hypothesis_ids: []
method_ids: [METHOD-0001, METHOD-0002, METHOD-0003]
experiment_ids: [EXP-0002, EXP-0004, EXP-0005]
decision_ids: []
supersedes:
superseded_by:
exclude_from_synthesis: false
---

# DATA-0001: MetalSet External Candidate Dataset

## 1. Provenance and location

The project lead explicitly authorized read-only inspection of the external repository `D:\project\lithobench-main` (initial audit `2026-09-21`; fresh manifest-freeze audit authorized on `2026-12-15` for `EXP-0004`). The external candidate dataset resides at:

`D:\project\lithobench-main\work\lithodata.tar\lithodata\MetalSet`

This directory is an extracted folder named `lithodata.tar`, not a compressed archive file. The project does not copy these external bytes into `raw/`, and no file inside `D:\project\lithobench-main` is modified. Because distribution rights and original generation provenance remain unverified, the external directory stays a read-only local dependency and only portable relative-path manifests and textual audit metadata are stored in this repository.

Reference inspection records (`EV-0007`, citing external repository `SRC-0014` and paper `SRC-0015`) document the official LithoBench simulator equations and loader structure, but do **not** verify that these local PNG bytes were produced by that exact simulator, revision, or parameter set. Accordingly, this record remains `data_state: registered` and `review_status: unreviewed`.

## 2. Observed inventory (2026-12-15 read-only audit)

A fresh read-only audit was executed via `scripts/audit_metalset.py` (full report recorded in `06_Experiments/EXP-0004/manifests/manifest_audit.json`). Exact full-directory PNG counts and intersection results are:

| Category directory | Total entries | PNG count | Non-PNG count | Inclusion role |
|---|---:|---:|---:|---|
| `pixelILT` | $16{,}472$ | $16{,}472$ | $0$ | Mask input (`mask_relpath`) |
| `litho` | $16{,}423$ | $16{,}423$ | $0$ | Primary continuous target proxy (`litho_relpath`) |
| `resist` | $16{,}422$ | $16{,}422$ | $0$ | Secondary continuous nonlinearity probe target (`resist_relpath`) |
| `printed` | $16{,}422$ | $16{,}422$ | $0$ | Binary reference target (`printed_relpath`) |
| `glp` | $16{,}472$ | — | $16{,}472$ (`.glp`) | Auxiliary layout geometry used for leakage-free family grouping |

- **Exact 4-way matched intersection (`pixelILT`, `litho`, `resist`, `printed`)**: $16{,}422$ quadruples ($16{,}472$ in 4-way union).
- **Excluded unmatched stems ($50$ total)**:
  - $49$ `pixelILT`-only stems lacking `litho`, `resist`, and `printed`: `cell1044`–`cell1048` ($5$ stems) and `cell10449`–`cell10492` ($44$ stems).
  - $1$ `pixelILT` + `litho` stem lacking `resist` and `printed`: `cell10448`.
- **Inclusion policy for `EXP-0004`**: Only the $16{,}422$ complete 4-way matched stems are eligible for frozen manifests; all $50$ unmatched stems are deterministically excluded and itemized in `manifest_audit.json`.

### Sampled image and pixel statistics ($100$ deterministic matched quadruples)

A deterministic sample of $100$ matched quadruples (sampling seed $52$, $400$ PNGs decoded) passed integrity loading with $0$ corrupt files. Every sampled image is $2048 \times 2048$, single-channel PIL mode `L`, dtype `uint8`.

| Channel | Sampled | Corrupt | Shape | `uint8` range | Norm. $[0, 1]$ range | `uint8` mean $\pm$ std | Norm. mean $\pm$ std | Global unique values | Per-image unique min / mean / max | Intermediate $(1\text{–}254)$ pixel fraction |
|---|---:|---:|---|---|---|---|---|---:|---|---:|
| `pixelILT` | $100$ | $0$ | $2048 \times 2048$ | $[0, 255]$ | $[0.0, 1.0]$ | $23.1251 \pm 73.2266$ | $0.0907 \pm 0.2872$ | $2$ ($\{0, 255\}$) | $2$ / $2.00$ / $2$ | $0.00\%$ |
| `litho` | $100$ | $0$ | $2048 \times 2048$ | $[0, 130]$ | $[0.0, 0.5098]$ | $8.3065 \pm 15.1926$ | $0.0326 \pm 0.0596$ | $131$ | $82$ / $96.58$ / $131$ | $45.69\%$ |
| `resist` | $100$ | $0$ | $2048 \times 2048$ | $[0, 255]$ | $[0.0, 1.0]$ | $6.1561 \pm 34.4944$ | $0.0241 \pm 0.1353$ | $256$ | $254$ / $255.77$ / $256$ | $12.61\%$ |
| `printed` | $100$ | $0$ | $2048 \times 2048$ | $[0, 255]$ | $[0.0, 1.0]$ | $5.9361 \pm 38.4509$ | $0.0233 \pm 0.1508$ | $2$ ($\{0, 255\}$) | $2$ / $2.00$ / $2$ | $0.00\%$ |

Additional observations from the $100$-quadruple sample and prior audit:

- The prior full-directory audit on all $16{,}423$ `litho` files observed global `uint8` range $[0, 149]$ ($150$ distinct values); the $100$-sample subset spans $[0, 130]$ ($131$ distinct values), consistent with continuous grayscale encoding.
- `resist` and `printed` are empirically distinct on $100 / 100$ sampled quadruples (`resist_vs_printed_exact_equal_count` $= 0$, mean absolute difference $1.7848$ `uint8` levels): `resist` spans all $256$ levels with $12.61\%$ intermediate pixels, whereas `printed` is strictly binary $\{0, 255\}$.
- `litho` and `resist` differ by a mean absolute difference of $9.5395$ `uint8` levels on the $100$-quadruple sample.

## 3. Layout-family analysis and frozen `EXP-0004` split policy

### Why filename parsing alone is insufficient

Stem inspection across all $16{,}422$ matched quadruples confirmed that $100\%$ of filenames match the flat opaque sequential pattern `cell<integer>` (`cell0` through `cell16753`, with $332$ missing integer indices in that span and $0$ underscore/hyphen family delimiters). Every `.glp` header likewise uses placeholder metadata (`CNAME Temp_Top`, `LEVEL M1`).

Direct geometry inspection of all $16{,}422$ `glp/<stem>.glp` files ($0$ unrecognized directives) revealed substantial cross-index layout duplication that would leak across splits under naive random sample-level splitting:

- **Exact `.glp` duplicates**: Only $14{,}293$ unique exact `.glp` files exist among the $16{,}422$ matched samples; $1{,}185$ multi-member duplicate groups cover $3{,}314$ samples ($20.18\%$ of the dataset), with byte-identical PNGs across all channels in spot-checked groups.
- **2D translation and $D_4$ dihedral copies**: Canonicalizing all `RECT` and `PGON` primitives under the $8$-element dihedral symmetry group $D_4$ (rotations and mirror reflections) plus 2D bounding-box origin translation collapses $222$ additional groups ($1{,}015$ samples) into **$13{,}983$ unique canonical layout families** ($1{,}232$ multi-member families covering $3{,}671$ samples, or $22.35\%$ of the dataset; maximum family size $63$). For example, `cell46` and `cell51` are exact 2D translates separated by $\Delta x = -100$ and merge into the $34$-member family `glp_d4t_84422f919f93e798`.

### Family-grouped split and pilot-subset contract

- **Family key (`family_id`)**: `glp_d4t_<first_16_hex_of_canonical_sha256>` computed from the canonical $D_4$ + 2D-translation-normalized `.glp` polygon signature (`rule_name`: `glp_d4_translation_canonical_sha256`).
- **Full split policy**: Sort all $13{,}983$ unique families deterministically, shuffle with seed $42$, and assign indivisible family units to `full_train.csv` ($80\%$), `full_val.csv` ($10\%$), and `full_test.csv` ($10\%$).
- **Pilot subset policy**: Draw $1{,}000$ rows from `full_train.csv` (seed $43$), $200$ rows from `full_val.csv` (seed $44$), and $200$ rows from `full_test.csv` (seed $45$), taking at most one deterministic representative stem per unique `family_id` inside each split. This preserves strict subset containment, enforces zero cross-split family leakage, and eliminates intra-pilot duplicate waste.
- **Leakage assertions (verified in `manifest_audit.json`)**: `cross_split_family_overlap` $= 0$ across all pairs of `full` and `pilot` splits (`train_vs_val` $= 0$, `train_vs_test` $= 0$, `val_vs_test` $= 0$), `cross_split_stem_overlap` $= 0$, and `pilot_subset_of_full_verified` is `true`.

### Frozen portable CSV manifests (`06_Experiments/EXP-0004/manifests/`)

All six manifests use LF line endings and strictly portable forward-slash relative paths (zero drive letters, zero backslashes) with header:

`stem,mask_relpath,litho_relpath,resist_relpath,printed_relpath,family_id`

| Manifest relative path | Rows | Fraction of $16{,}422$ | Unique families | Size (bytes) | SHA-256 |
|---|---:|---:|---:|---:|---|
| `06_Experiments/EXP-0004/manifests/full_train.csv` | $13{,}138$ | $80.0024\%$ | $11{,}234$ | $1{,}545{,}751$ | `7ac462eadfde5c08c66e6238d11dab36a426230efff9a8e43485131df887c127` |
| `06_Experiments/EXP-0004/manifests/full_val.csv` | $1{,}642$ | $9.9988\%$ | $1{,}417$ | $193{,}120$ | `c6a936c635e718bf5ea8d985539b6f507f43a3b1d9827cec0b2a000fc6fa4717` |
| `06_Experiments/EXP-0004/manifests/full_test.csv` | $1{,}642$ | $9.9988\%$ | $1{,}332$ | $193{,}125$ | `d20175d2116bfdfe541845b5ded8196b5fa7009d5005121119e7ddf5aa94cb9e` |
| `06_Experiments/EXP-0004/manifests/pilot_train.csv` | $1{,}000$ | $6.0894\%$ | $1{,}000$ | $117{,}423$ | `bcb60efc17f38ebcbe7660d4b4281415387f62cdbdc4cec925de0cfdead04b76` |
| `06_Experiments/EXP-0004/manifests/pilot_val.csv` | $200$ | $1.2179\%$ | $200$ | $23{,}493$ | `217944800f7313f53c0e2ca9ac196919242cc134cac0d5f1f5ab44db0d1b66cc` |
| `06_Experiments/EXP-0004/manifests/pilot_test.csv` | $200$ | $1.2179\%$ | $200$ | $23{,}598$ | `c848820d585f5d08cede485945180e82dc0a2d696f1df4c087ebaaf92ba8fc02` |

Audit metadata record: `06_Experiments/EXP-0004/manifests/manifest_audit.json` (generated by `scripts/audit_metalset.py`).

### Historical pre-freeze external manifests (superseded for `EXP-0004`)

Earlier ungrouped external split manifests recorded on `2026-09-21` ($13{,}138$ / $1{,}642$ / $1{,}643$ rows across the $16{,}423$ `pixelILT`/`litho` pair set, without layout-family leakage controls or portable relative paths) are retained here only as historical provenance references and are superseded for `EXP-0004` by the six frozen manifests above:

| Historical split | Rows | External manifest SHA-256 (2026-09-21 audit) |
|---|---:|---|
| train | $13{,}138$ | `0F8C783B888DA9B345A5FDDA8FB8B3D3C0C4FB18BD84DDF0E88F1C134C` |
| val | $1{,}642$ | `4ED7267BC03E0B8DC4E99B2C758E9FB0AD245C374240570F8324E6417F1F1D0E` |
| test | $1{,}643$ | `283632EDE63C61365AE11FF9C9BB0DA9778467B73541F5866A8531CBAB5BF8B1` |

## 4. Dual-channel read contract (`METHOD-0001`, `METHOD-0002`, `METHOD-0003`)

- **Portable read contract (`EXP-0004` / `METHOD-0003` and applicable `METHOD-0002` tests)**: Loaders join a user-supplied `--data-root` with relative paths from a frozen CSV manifest, read single-channel `uint8` PNGs, convert to `float32`, divide by $255.0$ into $[0, 1]$, and deterministically resize from $2048 \times 2048$ to the configured experiment grid (e.g., $128 \times 128$ primary pilot or $256 \times 256$ scale-up).
  - **Input channel**: `mask_relpath` (`pixelILT/*.png`, binary mask input $M$).
  - **Dual supervision target contract**:
    - Primary continuous target proxy: `litho_relpath` (`litho/*.png`), used in `EXP-0004` Gate 1 as an explicitly *unverified continuous grayscale aerial-intensity proxy* (per `EV-0007`).
    - Secondary nonlinearity-probe target: `resist_relpath` (`resist/*.png`), used in `EXP-0004` Gate 2 (`W5` resist probe) as an explicitly *unverified continuous grayscale resist-stage proxy* distinct from both `litho` and binary `printed`.
    - Binary reference channel: `printed_relpath` (`printed/*.png`), retained in the manifest for diagnostic reference only.
- **Legacy `METHOD-0001` / `EXP-0002` note**: For `METHOD-0001` plumbing preparation, the single grayscale input/label pair maps `pixelILT` to $m$ and `litho` to $x_{\mathrm{ref}}$, with timestep $t$ and noisy state $x_t$ generated on the fly and optical condition $\alpha$ held at a documented constant.
- **Absent metadata**: Neither the manifests nor the local PNG directories provide optical-condition metadata $\alpha$, process-corner labels, dose/defocus parameters, or calibrated physical intensity units. All runs on `DATA-0001` operate under a single implicit fixed optical/process regime.

## 5. Permitted and prohibited claims (`EV-0007` epistemic boundaries)

- **Permitted use**: Controlled forward-surrogate feasibility, symmetry/architecture ablation, and baseline comparison experiments on the frozen $16{,}422$-quadruple family-grouped manifests (`EXP-0004` after explicit project-lead Plan approval, or `EXP-0002` after plan freeze), with targets explicitly labeled as unverified encoded grayscale proxies (`litho`, `resist`).
- **`EXP-0005` (preregistered)** — On 2026-12-18 the project lead authorized read-only reuse of the frozen `EXP-0004` pilot splits ($1{,}000/200/200$) for the seven `METHOD-0003` ablation runs in `06_Experiments/EXP-0005/Plan.md`. `EV-0007` remains `unverified`.
- **Prohibited from this record alone**:
  - Claims of calibrated optical aerial intensity, verified physical units, or known physical dose/defocus/threshold scaling of `litho`, `resist`, or `printed`.
  - Claims that the local `MetalSet` PNGs were verified to originate from the official `SRC-0014` simulator commit or any specific optical kernel set.
  - Claims of optical-condition ($\alpha$) or process-corner generalization, advanced-node ($2\text{–}3\,\mathrm{nm}$) physical validity, or validated external kernel assets.

## 6. Remaining provenance gaps

The `2026-12-15` audit resolves unmatched-stem filtering, portable relative-path manifests, and exact/$D_4$/translation layout-family leakage controls for `EXP-0004` (`split_state: exp0004-manifests-frozen`). However, the following scientific provenance gaps documented in `EV-0007` remain open and keep `data_state: registered` and `review_status: unreviewed`:

1. Official archive hash and byte-level provenance verification of the local `MetalSet` directory against an authoritative upstream release.
2. Verified simulator generation recipe, kernel files, optical parameters ($\alpha$), dose/defocus/threshold settings, and PNG quantization/scaling formula linking `litho`, `resist`, and `printed` to physical units.
3. Distribution and redistribution licensing status of the external PNG assets.
