<!--
Copyright (c) 2026 Navid Abdollahzadeh
SPDX-License-Identifier: MIT
This file is an addition to a derived work of OpenWeedLocator
(https://github.com/geezacoleman/OpenWeedLocator), which is
Copyright (c) 2020 Guy Coleman and licensed under the MIT License.
The original LICENSE file in this repository is unchanged.
-->

# Citations and licenses for evaluation data

This file is about **dataset and paper citation**. It does not change the
repository `LICENSE`, which remains the MIT License with
`Copyright (c) 2020 Guy Coleman`.

WeedsGalore and any other third-party dataset keep **their own** licenses.
They are not MIT-licensed and must not be committed to this repository or
described as part of the OWL software license.

## OpenWeedLocator software (cite if you use this code)

- Coleman, G., Salter, W. and Walsh, M. (2022). OpenWeedLocator (OWL): an open-source, low-cost device for fallow weed detection. *Scientific Reports*, 12(1), 170. https://doi.org/10.1038/s41598-021-03858-9
- Coleman, G.R.Y., Macintyre, A., Walsh, M.J. and Salter, W.T. (2023). Investigating image-based fallow weed detection performance on *Raphanus sativus* and *Avena sativa* at speeds up to 30 km h⁻¹. *Computers and Electronics in Agriculture*, 215, 108419. https://doi.org/10.1016/j.compag.2023.108419

The 2022 paper, over seven fallow transects in New South Wales, Australia, reported a mean precision of 78.8% and a mean recall of 52.2% for four colour algorithms, with no statistically significant difference between algorithms (P > 0.05). Those numbers are the original authors' field results. They are **not** results from this fork, and they must not be reused as if they were measured by this evaluation harness.

## WeedsGalore dataset (cite if you use the eval or the images)

- Celikkan, E., Kunzmann, T., Yeskaliyev, Y., Itzerott, S., Klein, N. and Herold, M. (2025). WeedsGalore: A Multispectral and Multitemporal UAV-Based Dataset for Crop and Weed Segmentation in Agricultural Maize Fields. In *Proceedings of the Winter Conference on Applications of Computer Vision (WACV)*, pp. 4767–4777. https://doi.org/10.1109/wacv61041.2025.00467 also https://arxiv.org/abs/2502.13103

Official pages:

- https://doidata.gfz.de/weedsgalore_e_celikkan_2024/
- https://github.com/GFZ/weedsgalore

**License: Creative Commons Attribution 4.0 (CC BY 4.0).** The official annotated package includes `LICENSE.txt`. This fork does not re-license the images. Download the annotated package only (~0.4 GB); do not vendor the 12 GB orthomosaics in git.

```bibtex
@InProceedings{Celikkan_2025_WACV,
    author    = {Celikkan, Ekin and Kunzmann, Timo and Yeskaliyev, Yertay and Itzerott, Sibylle and Klein, Nadja and Herold, Martin},
    title     = {WeedsGalore: A Multispectral and Multitemporal UAV-Based Dataset for Crop and Weed Segmentation in Agricultural Maize Fields},
    booktitle = {Proceedings of the Winter Conference on Applications of Computer Vision (WACV)},
    month     = {February},
    year      = {2025},
    pages     = {4767-4777},
    doi       = {10.1109/wacv61041.2025.00467}
}
```

## Datasets not used as the default of this slice

- **CottonWeedDet12** is CC BY-NC-4.0 and is not used here.
- **CropAndWeed** and **CWFID** have non-commercial / research-only terms and are not used here.
