# Training data guide

The included CSV files are synthetic bootstrap data. They are useful for
testing the application flow, but they are not evidence that an activity will
improve a person's mental health.

## Real activity diary benchmark

The public [BLS 2024 American Time Use Survey microdata](https://www.bls.gov/tus/data/datafiles-2024.htm)
provide reported activities, start times, and durations. Download the 2024
Activity and Respondent ZIP files and run these commands from the project root.

```powershell
python -m learning.import_atus --activity atusact-2024.zip --respondent atusresp-2024.zip
python -m activity.train_activity --data data/training/activity_atus_2024.csv --out models/common/activity_atus_2024.joblib
```

The importer keeps the source code, start time, duration, and provenance
alongside the model fields. It makes history features from earlier mapped
events in the same diary and handles the 4 a.m. diary boundary. The resulting
target is the next mapped diary activity and only covers events represented
by the app's categories. The [BLS code definitions](https://www.bls.gov/tus/lexicons/lexiconnoex2024.pdf)
are broader than some app labels. For example, the app's `friends` category
represents socializing and social events, `gaming` includes non-video games,
and `rest` includes sleep. Review those mappings when comparing results with
app users. ATUS provides a single diary per respondent, so this is a
within-diary benchmark. The model uses the event's hour as the prediction time.

The trainer reports held-out top-one accuracy, top-three accuracy, balanced
accuracy, and macro-F1, along with frequency baselines. A result above 60%
top-three means the observed activity was among three guesses over 60% of the
time. Use top-one accuracy for a 60% first-choice target. Review class-level
recall and macro-F1 alongside accuracy before selecting a model.

## Real well-being labels

The [ATUS Well-Being Module](https://www.bls.gov/tus/data/wbdatafiles-2021.htm)
measures how people felt during selected activities. Happiness Lens needs
the five daily PERMA self-reports and, for the separate outcome model, paired
mood ratings before and after the same activity. Keep those measurements on
their original scales and collect the app's target fields directly.

For PERMA, the trainer reports mean absolute error, R², and the percentage
of estimates within half a point for each dimension. If using 60% as a target
for PERMA, use the half-point rate per dimension and compare it with a
training-mean baseline on held-out participants.

Supply consented data with a `data_source` column so the benchmark records
where the measurements came from. Use separate output paths to compare models.

```powershell
python -m perma.train_perma --data perma_observed.csv --out models/common/perma_observed.joblib
python -m outcome.train_outcome --data activity_outcome_observed.csv --out models/common/activity_outcome_observed.joblib
```

The outcome trainer verifies that the change label equals the after rating
minus the before rating, then reports MAE, R², and the half-point rate on
held-out participants. Keep enjoyment and helpfulness as feedback fields.

For a practical, consent-based replacement dataset, collect one record per
user per day for `perma_training.csv` and one confirmed activity event for
`activity_training.csv`.

## PERMA outcome records

Keep the current columns. Record the activity minutes first, then obtain the
evening self-report targets (`p_score`, `e_score`, `r_score`, `m_score`, and
`a_score`) after the day is over. The facial-probability fields must come from
an optional check-in before the planned activity. Do not use an inferred
emotion as a target and do not label a person as depressed from a photo.

Also retain these fields in a separate, access-controlled research table:

- `checkin_phase` (`morning` or `evening`)
- `activity_completed` (0/1), `planned_minutes`, and `enjoyment_rating` (1–6)
- `sleep_quality`, `physical_energy`, and `major_life_event` (optional)
- `consent_version` and a pseudonymous `user_id`

Those fields make it possible to learn adherence and personal preferences
without pretending that a recommendation caused a result. Add a feature to the
model only after it is available at the time the suggestion is made.

## Activity-level outcome records

`activity_outcome_training.csv` is the schema for one row per completed
activity. Its key label is `mood_change = mood_after - mood_before`. Populate
it only from voluntary user feedback: activity, duration, mood before/after,
enjoyment, and helpfulness. This dataset will support a later personalized
outcome model; do not manufacture these labels from facial expression.

## Quality rules

- Use confirmed activities and actual evening self-reports as labels.
- Keep time order: train on earlier records and evaluate on later records for
  each person; hold whole users out for a common model.
- Store confidence and missing facial analysis as separate states; never turn a
  failed camera capture into a zero-emotion vector.
- Require a minimum amount of varied personal history before promoting a
  personalized model. Compare it with the current model on a held-out period.
- Show recommendations as optional, small actions. Escalate safety messaging
  only from a user's explicit self-report, never from facial expression alone.
