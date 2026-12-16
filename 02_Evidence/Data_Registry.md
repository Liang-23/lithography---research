---
schema_version: "1.0"
id: DATA-REGISTRY
type: data-register
lifecycle_status: active
authority_class: derived
authority_scope: data-index-only
created_by: ai
content_origin: ai-assisted
creation_authorization: "User request on 2026-08-26"
created_at: 2026-08-26
updated_at: 2026-12-15
review_status: unreviewed
reviewed_by:
approved_by:
approval_ref:
core_alignment: pass
exclude_from_synthesis: true
---

# Data Registry

| DATA-ID | Name | Exact local path | Origin | Version | Manifest hash | Data state | Split state | Allowed experiments | Record |
|---|---|---|---|---|---|---|---|---|---|
| DATA-0001 | MetalSet matched pixelILT/litho/resist/printed quadruples (external candidate) | `D:\project\lithobench-main\work\lithodata.tar\lithodata\MetalSet` | external candidate; simulator provenance and physical units unverified (`EV-0007`) | 2026-12-15 read-only 4-way audit ($16{,}422$ matched, $13{,}983$ $D_4$+translation families) | 6 frozen portable CSV SHA-256 hashes in record and `06_Experiments/EXP-0004/manifests/manifest_audit.json` | registered (unreviewed) | `exp0004-manifests-frozen` | `EXP-0002` after plan freeze; `EXP-0004` after project-lead Plan approval | [DATA-0001 record](DATA-0001_MetalSet_PixelILT_Litho.md) |

## Rules

- Allocate from `DATA-0001`; never reuse an ID.
- Record measurement/simulator/synthetic/derived/mixed origin explicitly.
- Derived data must link to every parent `DATA-ID` and exact transformation recipe.
- Formal experiments may use only reviewed and frozen data versions.
- A changed sample set, generation recipe, split, or label contract requires a new version or `DATA-ID`.
- Use `_templates/Data_Record_Template.md` for detailed records.
