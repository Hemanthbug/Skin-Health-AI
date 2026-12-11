# Team model and dataset setup

Code is public; large research artifacts are not included in Git. A clone alone
cannot run the trained classifier. Sharing status was checked on 2026-12-11.

## Run the same model

The runtime package contains only the active 19-class checkpoint, its matching
class mapping and the local knowledge spreadsheet. It excludes all patient
uploads, databases, credentials, dataset images and experimental triage weights.
The classifier's original training provenance and artifact redistribution rights
are not established. **The package is prepared locally, not published.** Obtain
the original source/license or written permission before distributing it. Private
storage does not override a dataset or model license.

After authorized access is arranged, extract the trusted runtime archive into
the repository root, retaining its directory structure. Verify against the
manifest from Git (do not replace that manifest with an untrusted copy):

```bash
python3 scripts/team_artifacts.py verify
```

Set these entries in your own root `.env`, then follow the README installation:

```dotenv
MODEL_PATH=models/candidates/head-refit/convnext_skin_best.pth
CLASS_MAPPING_PATH=models/candidates/head-refit/class_mapping.json
DISEASE_KB_PATH=data/skin_disease_features.xlsx
```

Use your own generated JWT secret and API keys. Never copy another developer's
database or `.env`. SHA-256 verifies artifact identity, not model accuracy or
safety. Only load checkpoints from a trusted source. The current model is for
research, not clinical diagnosis or prescribing.

Maintainer commands (local files only; no network transfer):

```bash
python3 scripts/team_artifacts.py verify --group all
python3 scripts/team_artifacts.py bundle
```

The archive and checksum are written under ignored `outputs/team/`. Experimental
checkpoints can be verified separately but are not installed as the active model.

## Obtain datasets from the source

Training datasets are not needed to run inference once authorized runtime files
are installed. They are needed for reproducing training and evaluation.

| Dataset | Access and expected local location |
| --- | --- |
| HAM10000 | Obtain the images and original metadata through [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T). Place images under `data/external/ham10000/images/` and tab-separated metadata at `data/external/ham10000/HAM10000_metadata.tab`. Preserve source terms and attribution. The [ISIC 2018 Task 3 distribution](https://challenge.isic-archive.com/data/) uses CC BY-NC terms; do not confuse it with other ISIC tasks or assume every mirror has the same permissions. |
| DDI | Each teammate must register individually using the [official DDI access page](https://ddi-dataset.github.io/). Its agreement prohibits redistribution and sharing download links without permission. Put individually obtained images in `data/external/ddi/images/` and metadata in `data/external/ddi/ddi_metadata.csv`. Do not include these in a team archive or GitHub release. |
| Existing DermNet-labelled data | Original acquisition terms are not recorded. Confirm the source and applicable permission before sharing `data/raw_images/` or cleaned derivatives. [DermNet's current image terms](https://dermnetnz.org/image-licence) distinguish watermarked educational images from licensed commercial images; a dataset mirror is not proof of rights. |
| Fitzpatrick17k | Only metadata is present locally; images have been requested. Do not describe this as an installed training-image dataset. Use the approved provider's access instructions when received. |

HAM10000 attribution: Tschandl P., Rosendahl C., Kittler H. *The HAM10000 dataset,
a large collection of multi-source dermatoscopic images of common pigmented skin
lesions.* Scientific Data 5, 180161 (2018), https://doi.org/10.1038/sdata.2018.161.

Reproduce cleaned datasets with the repository's cleaning scripts only after
obtaining the source data and checking its permitted uses. Keep original splits
and metadata. Dataset access does not establish permission for patient care.

Once model distribution is cleared, publish large weights through an authorized
artifact store or release and add its location here; do not commit binary weights
directly to the code repository. There is currently no hosted model download.
