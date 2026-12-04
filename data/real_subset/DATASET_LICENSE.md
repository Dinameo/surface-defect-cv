# Dataset Source & License — KolektorSDD (Real Industrial Subset for surface-defect-cv)

## 1. Dataset Identification & Official Source

- **Dataset Name:** Kolektor Surface-Defect Dataset (`KolektorSDD` / `KSDD`)
- **Authors / Curators:** Domen Tabernik, Samo Šela, Jure Skvarč, Danijel Skočaj (Visual Cognitive Systems Laboratory — ViCoS Lab, Faculty of Computer and Information Science, University of Ljubljana, Slovenia) in collaboration with **Kolektor Group d.o.o.**
- **Official Dataset Homepage:** https://www.vicos.si/resources/kolektorsdd/
- **Official Download Endpoint (Fine Pixel Annotations):** https://go.vicos.si/kolektorsdd
- **Resolved Direct Archive URL:** https://data.vicos.si/datasets/KSDD/KolektorSDD.zip
- **Reference Publication (DOI):** `10.1007/s10845-019-01476-x` (*Journal of Intelligent Manufacturing*, 2019/2020)

---

## 2. Original Archive Integrity & Checksum

- **Archive Filename:** `KolektorSDD.zip` (cached locally under gitignored `data/raw/KolektorSDD.zip`)
- **Exact File Size:** `101,831,129` bytes (`97.11 MiB`)
- **SHA-256 Checksum:**
  ```text
  65dc621693418585de9c4467d1340ea7958a6181816f0dc2883a1e8b61f9d4dc
  ```
- **Original Full Dataset Composition:** 399 real industrial inspection images across 50 physical electrical commutators (`kos01`–`kos50`), comprising 52 images with visible surface defects (micro-cracks/fractures with fine pixel-level ground-truth masks) and 347 defect-free (`good`) surface images.

---

## 3. License Terms (`CC BY-NC-SA 4.0`)

- **License Identifier:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`)
- **Official License Text:** https://creativecommons.org/licenses/by-nc-sa/4.0/
- **Key Terms & Obligations:**
  1. **Attribution (`BY`):** Any academic report, presentation, or derivative dataset must give appropriate credit to ViCoS Lab / Kolektor Group d.o.o., link to the license, cite the `Tabernik2019JIM` paper below, and note any format/subset normalization performed.
  2. **NonCommercial (`NC`):** Permitted strictly for academic, educational, and non-commercial research purposes (such as the `surface-defect-cv` university course project). Commercial use requires separate written permission from Prof. Danijel Skočaj (ViCoS Lab).
  3. **ShareAlike (`SA`):** If remixed, transformed, or redistributed, contributions must be distributed under the same license (`CC BY-NC-SA 4.0`).

### ShareAlike (`CC BY-NC-SA 4.0`) Redistribution Notice (`data/real_subset/`)
- The normalized, byte-deduplicated 48-commutator subset committed in `data/real_subset/` (`val/`, `test/`, `manifest.json`, `DATASET_LICENSE.md`) and the real-image verification sheets in `docs/assets/` (`ksdd_test_contact_sheet.png`, `ksdd_val_contact_sheet.png`, `ksdd_illumination_stress_comparison.png`) are redistributed for **non-commercial academic/educational use** under **`CC BY-NC-SA 4.0`** with attribution to Domen Tabernik, Samo Šela, Jure Skvarč, Danijel Skočaj (ViCoS Lab, University of Ljubljana) and Kolektor Group d.o.o.
- The original upstream ZIP archive (`data/raw/KolektorSDD.zip`, 97.11 MiB / 101,831,129 bytes) and local generated evaluation artifacts (`data/real_subset/eval_outputs/`) remain excluded via `.gitignore`.

### Required Citation (BibTeX)

```bibtex
@article{Tabernik2019JIM,
  author  = {Tabernik, Domen and {\v{S}}ela, Samo and Skvar{\v{c}}, Jure and Sko{\v{c}}aj, Danijel},
  journal = {Journal of Intelligent Manufacturing},
  title   = {{Segmentation-Based Deep-Learning Approach for Surface-Defect Detection}},
  year    = {2019},
  month   = {May},
  day     = {15},
  issn    = {1572-8145},
  doi     = {10.1007/s10845-019-01476-x}
}
```

---

## 4. Normalized `surface-defect-cv` Subset Statistics (`data/real_subset`)

To prevent physical-object surface/lighting leakage and byte-level image duplication between validation tuning and final evaluation, **48 distinct, byte-unique physical commutators** (`val`: `kos01`–`kos24`; `test`: `kos25, kos27–kos33, kos35–kos50`, 1 image per item, **48/48 unique SHA-256 checksums**) were partitioned into strictly disjoint `val` and `test` splits:

| Split | Class | Directory | Count | Masks (`0`/`255`) | Commutator IDs | Width (px) | Height (px) | Defect Pixels (min–max / total) |
| :--- | :--- | :--- | ---: | ---: | :--- | :---: | :---: | :---: |
| **`val`** | `defective` | `val/defective/{images,masks}/` | 12 | 12 | `kos01`–`kos12` | 500 | 1248–1282 | 790–3,402 (total: 20,804) |
| **`val`** | `good` | `val/good/images/` | 12 | — | `kos13`–`kos24` | 500 | 1247–1282 | 0 |
| **`val` Subtotal** | **All** | `val/` | **24** | **12** | **`kos01`–`kos24`** | **500** | **1247–1282** | **790–3,402 (total: 20,804)** |
| **`test`** | `defective` | `test/defective/{images,masks}/` | 12 | 12 | `kos25, kos27–kos33, kos35–kos36, kos49–kos50` | 500 | 1240–1274 | 2,070–5,017 (total: 45,229) |
| **`test`** | `good` | `test/good/images/` | 12 | — | `kos37`–`kos48` | 500 | 1243–1275 | 0 |
| **`test` Subtotal** | **All** | `test/` | **24** | **12** | **`kos25, kos27–kos33, kos35–kos50`** | **500** | **1240–1275** | **2,070–5,017 (total: 45,229)** |
| **Total** | **All** | `data/real_subset/` | **48** | **24** | **`kos01`–`kos25, kos27–kos33, kos35–kos50`** | **500** | **1240–1282** | **790–5,017 (total: 66,033)** |

### Byte-Level Deduplication & Format Notes
- **Upstream Duplicate Remediation (`kos26`, `kos34` excluded):** Byte-level SHA-256 auditing of ViCoS's original `KolektorSDD.zip` archive confirmed that `kos26/Part5.jpg` is a 100% byte-for-byte duplicate of `kos01/Part5.jpg` (`val` ↔ `test` leakage) and `kos34/Part0.jpg` is a 100% byte-for-byte duplicate of `kos27/Part0.jpg` (internal `test` duplicate). Both `kos26_Part5` and `kos34_Part0` were removed from `test/defective/` and replaced by two independent defective commutators (`kos49/Part2.jpg` with `5,017` defect pixels and `kos50/Part4.jpg` with `4,853` defect pixels), yielding 48/48 unique SHA-256 digests across `val ∪ test`.
- **Images (`images/*.png`):** Lossless PNG (`RGB`, 8-bit per channel) converted directly from source industrial grayscale JPEGs without resizing or intensity rescaling, ensuring compatibility with both color (`BGR -> Gray`) and grayscale OpenCV/Pillow readers.
- **Ground-Truth Masks (`masks/*.png`):** Lossless single-channel 8-bit PNG (`L` mode) with strict binary values `{0, 255}` (`0` = defect-free background, `255` = surface defect foreground), matching 100% of `(H, W)` dimensions and filenames (`<kosXX>_<PartY>.png`) of the paired images in `images/`.
