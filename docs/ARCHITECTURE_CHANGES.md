# Architecture: report version vs. current version

This compares the architecture described in our Team 2 report ("Multimodal AI Skin Health Analyser", Fig. 3.4, 10 layers) with the system that is in the code today (branch `audit/model-errors`, December 2026). Full current diagrams are in [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. The short version

The report described a **planned multimodal design**: the photo plus UV, temperature, humidity and air quality, fused inside one model. When we audited the code, the deployed classifier turned out to use **only the photo**. The environment data never reached the model, and the SHAP chart was not explaining the real classifier.

So the main architectural change is **honesty and safety**. The current architecture:
- shows only what the model really does,
- adds layers that decide *when the model should not be trusted*,
- adds a disciplined, repeatable training-and-evaluation pipeline.

## 2. Layer-by-layer comparison

| Report layer (Fig. 3.4) | What the report said | What the system does now | Change |
|---|---|---|---|
| 1. User channels | Web app (Flask templates), login, upload, exposure and location input | React single-page app: login, photo **and video** upload, crop editor, result page, history, downloadable report | Rebuilt frontend; video and crop added |
| 2. Identity and security | Registration, password hashing, tokens, **roles and permissions** | bcrypt, JWT, protected routes, and **three roles (patient, clinician, admin)** checked on every request. Clinicians are approved by an admin | Built as designed |
| 3. Application services | **Flask** app, template engine, controller, dispatcher, validation gateway | **FastAPI** (async), separate routers → services → policies → ML → database | Framework changed; clear layering |
| 4. Input acquisition | Image + exposure + metadata + location + consent bundle | Image or video, optional location for weather, skin-tone selector | Simplified |
| 5. Environment intelligence | Weather/AQI API feeding the **model** | OpenWeatherMap feeds **care advice only** (e.g. "UV is high, use SPF 30+") | Environment moved out of the model |
| 6. Preprocessing | Image pipeline + environmental feature scaling; photo blur / size / skin-ratio checks | Image pipeline: pad to square, 224×224, ImageNet normalization, **identical in training and in the app**. File-type and size checks. Blur check only on video frames | Training/app mismatch fixed; photo blur/skin checks still to add |
| 7. AI inference and fusion | ConvNeXt-Tiny + environment encoder, **concatenation fusion**, 14 classes, confidence ≥ 0.60 | **Five-model ConvNeXt ensemble** (3 × Tiny, Small, Base), 19 classes, image only. Thresholds are measured, not guessed | Fusion removed; ensemble added |
| 8. Recommendation and safety | Knowledge base, environment rules, red-flag detector, referral, **LLM response** | Knowledge base, rule-based guidance, **melanoma safety rule**, **tested confidence policy**. No LLM | Two new safety policies; no LLM |
| 9. Response composition | Class, confidence, heatmap, environment summary, care guidance, warnings, referral | Same, plus **"Likely match / Not sure / Unconfirmed"**, **melanoma alert + warning-sign checklist**, medicine list hidden when an alert fires | Richer, safety-first result |
| 10. Operations and governance | Stores and non-functional goals (mostly described) | SQLite database, every result saved with a **snapshot** of exactly what the user saw. Model files versioned by hash. Weights and restricted data kept out of git | Made concrete and checkable |
| Offline training lifecycle | Clean → split → augment → train → pick best → deploy | Audit for duplicates → fixed split file with pixel hashes → benchmark → fine-tune → ensemble → calibrate confidence on validation → test once → skin-tone melanoma check (DDI) | Much stricter; repeatable scripts |

## 3. What we removed, and why

| Removed | Why |
|---|---|
| Image + environment **fusion** in the model | The deployed classifier never used environment data, and no fusion model file exists. Each training photo would need the real weather at the moment it was taken, and our dataset doesn't have that. Showing fusion would have been a false claim. |
| **Environment SHAP** chart | The earlier SHAP chart came from a separate model trained on made-up labels. It did not explain the real classifier, so it is turned off. The app now says plainly that SHAP is unavailable. |
| Fixed **"confidence < 0.60 → reject"** rule | 0.60 was a guess. It is replaced by a threshold measured on validation data (section 4). |
| **LLM response** block | Never built. Free-text generation is risky for medical advice, so guidance comes from a reviewed knowledge base. |

## 4. What we added and improved

**1. Tested confidence ("Likely match / Not sure")**
- The threshold is chosen on the validation photos, at the score where answers were right at least 90% of the time.
- It is then checked once on unseen test photos: **91.3% accurate on the 66% of Dermnet photos it answers, and 89.4% on 67% of Fitzpatrick17k photos**. The rest are shown as "Not sure".
- The threshold is tied to the exact model file by its hash. If the model changes, the app falls back to "Unconfirmed" instead of using the wrong threshold.

**2. Melanoma safety rule**
- Fires if melanoma is in the top 3 or scores ≥ 10%, **even when it is not the top answer**.
- There is always an ABCDE warning-sign checklist, including spots on nails, palms, soles and in the mouth, which matters for darker skin.
- When the alert fires, the medicine examples are hidden and the user is told to see a doctor.

**3. Stronger model**

| Model | Dermnet test | Fitzpatrick17k test (all skin types) |
|---|---|---|
| Old model | 51.2% | — |
| Five-model ConvNeXt ensemble (Dermnet only) | 74.2% | 22.3% |
| **ConvNeXt + DINOv2 ensemble, trained with Fitzpatrick17k (current)** | **73.5%** | **72.4%** |

- The ensemble averages its models' probabilities.
- Fitzpatrick17k added about 7,600 training photos across all six skin types. It was the main fix: the Dermnet-only models had learned one website's photo style.
- DINOv2-Base was chosen after a comparison of six pretrained models (see `docs/CLASSIFIER_BENCHMARK.md`).
- One setting (`MODEL_PATH`) switches between the legacy model, a single model and the ensemble, so rollback needs no code change.

**4. Evaluation discipline**
- Images duplicated across splits were found and removed using pixel hashes.
- The split is frozen in a file.
- The same preprocessing is used in training and in the app.
- Choices are made on validation only, and the test set is scored once.
- Melanoma is also checked on DDI, an external dataset that records skin tone.

**5. Clean layering:** routers → services → safety policies → ML runtime → database. The safety policies only read the model's scores, so they can be tested without the model (133 automated backend tests).

**6. Three roles from the report's stakeholder list:**
- Patient, Clinician and Admin all use one login page.
- Patients share one result at a time with an approved clinician. The clinician writes notes, and the patient can read them.
- Admins approve clinicians but can't open patients' results (see [ARCHITECTURE.md §6b](ARCHITECTURE.md#6b-roles-and-access-three-logins-one-account-system)).

**7. Reproducible history:** each analysis stores the model version and the safety and certainty results, so a past report shows what the user actually saw, even after the model changes.

## 5. Before and after (one picture)

```mermaid
flowchart LR
    subgraph Before["Report design"]
        direction TB
        a1["Photo"] --> f["Fusion model<br/>(image + UV, temp,<br/>humidity, AQI)"]
        a2["Weather API"] --> f
        f --> p1["Class + confidence<br/>(reject if < 0.60)"]
        p1 --> r1["Care advice<br/>+ SHAP + LLM text"]
    end
    subgraph After["Current system"]
        direction TB
        b1["Photo / video"] --> e["ConvNeXt + DINOv2<br/>ensemble (image only)"]
        e --> c["Confidence policy<br/>(tested threshold)"]
        e --> m["Melanoma safety rule<br/>+ checklist"]
        e --> g["Grad-CAM"]
        b2["Weather API"] --> adv["Care advice only"]
        c & m & g & adv --> r2["Result page<br/>+ saved snapshot"]
    end
```

## 6. What is still open

These are honest gaps to mention:
- **Photo quality checks** (blur, too small, not skin) from report section 4.6 are not in the current photo pipeline. Only video frames are checked for blur.
- **Fairness across skin tones:** with Fitzpatrick17k, the melanoma rule now flags 18 of 21 DDI melanomas (6 of 7 for each skin-tone group), up from 3. It also flags many harmless growths in DDI (62%), though only 4% of ordinary test photos. A test set from a new source (SCIN) and clinician review of the label mapping are still needed.
- **Production deployment:** PostgreSQL, object storage with automatic deletion, HTTPS, a separate model worker, and clinical/FDA review.
- **Environment in the model** could come back later, but only with data where each photo has a real date and place.
