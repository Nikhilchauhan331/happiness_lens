# Happiness Lens

Happiness Lens is a prototype Science-of-Happiness application combining:

- FER facial-expression recognition (optional until a trained `.h5` file is installed)
- daily activity logging
- PERMA-based daily self-report
- a common Activity model
- a common PERMA prediction model
- per-user personalization
- periodic automatic retraining
- dashboard and data-based personal insights

## 1. Dataset

Put the corrected synthetic dataset generated for this project under:

```
data/training/
```

The following files are expected:

```
perma_training.csv
activity_training.csv
```

The synthetic dataset is for initial model development only. It is not real psychological data.

## 2. Install

Create a virtual environment, activate it, then:

```bash
pip install -r requirements.txt
```

TensorFlow is optional. To enable facial emotion prediction, install it separately:

```bash
pip install "tensorflow>=2.15,<2.22"
```

The Activity/PERMA parts of the project run without TensorFlow.

## 3. Train common models

From the project root:

```bash
python setup.py
python -m activity.train_activity
python -m perma.train_perma
```

Expected model files:

```
models/common/activity_common.joblib
models/common/perma_common.joblib
```

## 4. FER model

The supplied Doggomaniacs archive documents the seven-class order and its
notebook architecture. The supplied `model.h5` is a weights-only legacy Keras
bundle, so Happiness Lens reconstructs its compatible 48x48 grayscale CNN
before loading it. It has been installed at:

```
models/common/base_emotion_model.h5
```

The model input is 48x48x1 and it outputs seven classes in this exact order:

```
angry, disgust, scared, happy, sad, surprised, neutral
```

The detector validates both input shape and output size before use. Full Keras
`.h5` models remain supported; weights-only Doggomaniacs-style and compatible
legacy CNN bundles are supported through the documented fallback.

## 5. Run the application

```bash
streamlit run app.py
```

Create a local account on the sign-in screen before recording data. Each
account has its own SQLite records and can receive its own personalized models.
The Activity Prediction page uses the selected common/personal trained model to
offer next-activity planning prompts. A prompt is never treated as a label
unless the user explicitly confirms and logs it.

During a daily check-in, the app also gives an optional small-step plan: a
morning prompt for the day ahead or a shorter evening prompt. It ranks options
from prior activities and PERMA self-reports. An optional facial-expression
signal can make the shortlist gentler, but it never diagnoses mood, depression,
or a mental-health condition.

The app separates two predictions: the **well-being plan** ranks activities
associated with better past PERMA outcomes, while **your usual next activity**
predicts routine behaviour from time and history. The well-being plan is the
primary suggestion; the routine prediction is a separate feasibility signal.

The application works even if the FER model is not installed; the facial-analysis section will show a warning and the Activity/PERMA components remain usable.

## 6. Real-time FER demo

After installing TensorFlow and adding the FER `.h5` file:

```bash
python run_realtime_emotion.py
```

Press `q` to exit.

## 7. Personalization

The application stores verified activity records and daily PERMA questionnaire responses in:

```
database/happiness.db
```

After a user has enough verified records (30 check-ins with variation for PERMA; 80 activity events with at least two classes):

```bash
python learning/auto_retrain.py
```

This trains a user-specific Activity and/or PERMA model and stores it under:

```
models/users/<USER_ID>/
```

The application prefers a personalized model when it exists, otherwise it uses the common model.

## 8. Important learning rule

The model's own predictions are NOT used as labels. User-confirmed activity and actual questionnaire responses are the ground truth.

## 9. Model evaluation

Common models are split by user, not by random row, so users in the test set are unseen during common training.

For personalization, use chronological history: earlier records for fitting and later records for held-out evaluation. Activity features are constructed only from events before the prediction time; PERMA features exclude the current questionnaire answers.


## Important model note

The Activity and PERMA models are retrainable from the included synthetic datasets. If an older `.joblib` model was created with a previous feature schema, retrain it locally with `python -m activity.train_activity` and `python -m perma.train_perma`. The FER weights are included at `models/common/base_emotion_model.h5`; facial emotion prediction also requires TensorFlow, which is an optional dependency.

## Validation

```bash
python validate_project.py
python -m pytest -q
```

Training writes selected-model metadata and held-out metrics beside each `.joblib` file. These metrics describe synthetic bootstrap data, not scientific evidence about a person.

See `data/training/DATASET_GUIDE.md` before replacing the bootstrap CSV files
with consented real-world records.
