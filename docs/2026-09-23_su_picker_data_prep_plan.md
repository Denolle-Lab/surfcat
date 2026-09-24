# SU picker: data prep and training plan

Sep 23, 2026 · @Akash Kharita

## Summary

We propose training the su first-arrival picker from scratch with heavy augmentation, cut from 600 s clips we have already retrieved. Fine-tuning and zero-shot pretrained pickers run as controls on the same sealed split.

- **Data:** 8,262 su events and 14,631 analyst picks from 2001 onward. Waveforms are in hand for 7,465 of the 7,662 retrievable events from 2002 on (97%). The 583 events from 2001 are not fetched yet.
- **Windows:** each station-pick is stored as a 600 s clip, 180 s before the pick and 420 s after. Training crops a short window from it at a random offset every epoch.
- **Label:** one output, the first arrival at each station (P or S). This is P for 13,814 of the 13,959 station-level first arrivals.
- **Split:** by time and by volcano, assigned per event, with the test set frozen before any training.
- **Baseline:** our zero-shot tests gave about 0.5 s MAE for GPD, EQTransformer and PhaseNet. The retrained model has to beat that on held-out su picks. That is the Phase 2 test in the roadmap.

**Decisions needed from you:** training window length (30 s or 60 s), the holdout volcano and holdout years, and whether to request a fresh PNSN su export for 2024 onward.

## Source data

The only source is the PNSN su export `su_picks.txt`, restricted to 2001 onward: 8,262 events, 14,631 picks, 257 stations. It ends on 2024-01-08, so 2024–2026 are missing entirely.

| Property | Value |
| --- | --- |
| Picks per event | median 1, mean 1.8, max 45 |
| Phase labels | 95.7% P; 944 S picks in the full file |
| Station-level first arrivals | 13,959 (13,814 P, 145 S) |
| Networks | UW 9,369 picks, CC 4,559, PB 614, others < 60 |
| Channels | EH 10,770 picks, BH 3,069, HH 761 |
| Pick quality | 0.5 (6,091), 0.8 (5,090), 0.25 (1,473), 1.0 (833), other values rarer |

Events per year are very uneven. St. Helens supplies most events before 2009, 2005–2007 are nearly empty (32, 10 and 73 events), and 2023 is the largest year (856).

The single-label design follows from this. Almost every first arrival is already labelled P, so taking the earliest pick at each station is a small change to the labels.

## Waveforms already retrieved

We hold 13,021 clips (1.3 GB miniSEED, native sample rate), one per station-pick, each 600 s long: 180 s before the analyst pick and 420 s after.

**Why 600 s.** The earlier curated clips were 180 s long with the onset pinned at 70 s in every trace. A model trained on those learns where the onset sits, not what it looks like. A 600 s clip lets us:

- crop the training window anywhere around the pick, so the onset moves every epoch;
- take noise windows from the same station and day, from the 180 s before the pick;
- keep the long coda of large events, which can last minutes.

**Coverage.** Retrieval targeted every post-2002 station-pick (13,841 targets).

| Source | Station-picks returned | Events added |
| --- | --- | --- |
| PNWstore (primary) | 11,920 | 6,570 |
| IRIS fallback, for what PNWstore lacked | 1,132 | 895 |
| No data at either | 786 | — |

PNWstore misses mostly come from its 2023 volume, which is unmounted and has no index.

**Sample rates** (10,252 PNWstore clips with a recorded rate): 100 Hz 69%, 50 Hz 29%, 125 Hz 1.5%, 40 Hz 1%, 200 Hz 0.1%. Everything is resampled to 100 Hz, and the pick sample index is rescaled with it. Missing that rescale corrupted about a third of the earthquake training set earlier this month, so it gets a unit test here from day one.

**Components.** About 50% of clips are single-component (vertical) and 47% three-component. About 4% arrive in several segments because of gaps.

## Training windows and labels

We recommend training on 60 s crops at 100 Hz. Every model is evaluated the same way: sliding windows over the full 600 s clip.

| Option | For | Against |
| --- | --- | --- |
| 30 s (3,001 samples, PhaseNet default) | Same input as the pretrained controls, so the fine-tune arm is like for like | Emergent onsets can rise over several seconds and leave little pre-onset noise in view |
| 60 s (6,001 samples) | More noise before the onset and more of the event after it; PhaseNet is fully convolutional, so the change costs nothing in design | The fine-tune arm sees a length it was not trained on |

If you prefer 30 s, we run 60 s as an ablation. The data prep is the same either way.

**Label.** Two output channels: first arrival and noise. The first arrival is a Gaussian centred on the earliest analyst pick at that station. Its width is a training choice, not a data-prep one. Emergent onsets argue for something wider than the usual 0.1 s, possibly scaled by the analyst quality.

**Noise examples.** Windows with no pick are cut from the 180 s before each pick. Each is checked against the full PNSN catalog (all event types, not only su), so that no other event is inside it.

**Other events in the clip.** A second su event can land at the same station within 600 s. Its arrival would be an unlabelled onset in the window, so those clips get both picks labelled, or the second one is masked.

## Augmentations

All augmentations run on the fly during training, so the stored dataset stays one clean copy per station-pick.

| Augmentation | What it does | Why for su data |
| --- | --- | --- |
| Random shift | Crop the window at a new offset every epoch, anywhere around the pick | The lesson from the general picker: a fixed onset position is learned as a shortcut |
| Real-noise injection | Add PNSN noise from the same station at a target SNR drawn from the observed range | Multiplies windows 2–3x and teaches low-SNR onsets; can only lower SNR, so it works from clean events |
| Component dropout | Zero the horizontals on 3-component clips | Half the data and most early-era stations are vertical-only; the model must work on EHZ alone |
| Bandwidth simulation | Downsample to 50 or 40 Hz and back up | 29% of clips are 50 Hz; mimics older instruments on modern data |
| Gap simulation | Zero short segments | About 4% of clips have real gaps |
| Amplitude scaling and polarity flip | Random gain, random sign | The label carries no amplitude or polarity, so both are free |
| Event stacking | Overlay a second event later in the window | Sharpens "first" arrival; use sparingly, since it is synthetic |

One caveat. Augmentation multiplies windows, not independent onsets: the diversity is still about 8,000 events at 257 stations. New events add more than a larger multiplier.

## Splits

We propose holding out all of 2023–2024 and all of Mt Hood as the sealed test set: 1,046 events, about 13% of the total. Events are assigned whole, never split across roles.

Events by volcano and era. Volcano is the most common nearest volcano (within 50 km) over the stations that picked the event.

| Volcano | 2001–08 | 2009–16 | 2017–22 | 2023–24 | Total |
| --- | --- | --- | --- | --- | --- |
| Mt St Helens | 2,511 | 1,244 | 894 | 188 | 4,837 |
| Mt Rainier | 152 | 750 | 1,250 | 536 | 2,688 |
| Newberry | 0 | 257 | 55 | 51 | 363 |
| Mt Hood | 4 | 31 | 138 | 87 | 260 |
| Mt Baker | 6 | 2 | 9 | 5 | 22 |
| Other or unmapped | 58 | 20 | 8 | 6 | 92 |

| Role | Events | Rule |
| --- | --- | --- |
| Test, time holdout | 873 | Every event from 2023 on |
| Test, volcano holdout | 173 | Every Mt Hood event before 2023 |
| Validation | about 720 | 10% of the rest, stratified by volcano and era |
| Train | about 6,500 | Everything else, 2001–2022 |

**Why these two.** 2023 on is the newest era and comes through the EarthScope path, so it also tests the data-source switch. Mt Hood has events in every era and few enough to spare. Newberry is the alternative if you think Hood is atypical.

**Reporting inside the test set** is split by era, instrument (EH, BH, HH), and single- vs three-component. That covers the instrument-generation check without a third holdout.

**The imbalance matters.** St. Helens is 59% of all events and 92% of 2001–08. A random split would train and test mostly on one volcano in one era. This is the drift concern in the temporal-drift note from 2026-09-21.

The test set is frozen and hashed before any model is trained.

## Training plan

One main track and two controls, all on the same data, the same augmentations and the same sealed test set.

| Arm | Model | Role |
| --- | --- | --- |
| Scratch (main) | PhaseNet architecture, random init, 2 outputs | The su picker we expect to use |
| Fine-tune (control) | Best pretrained PhaseNet base, P output remapped to first arrival, low learning rate, encoder frozen at first | Checks whether pretraining helps once the recipe is controlled |
| Zero-shot (control) | GPD, EQTransformer and PhaseNet as released, first arrival = max of P and S | The roughly 0.5 s MAE baseline to beat |
| Envelope onset (reference) | Onset from a smoothed envelope, no learning | The fallback the roadmap names for Phase 2 |

We start from scratch because continuing a pretrained model means inheriting a recipe we cannot fully see. Our earthquake fine-tunes this month came out less confident than their parents (median local P probability 0.73 against 0.88), which fits that concern. With about 15,000 picks, one training run takes hours, so all arms are cheap.

**Metrics on the test set:** pick residual (MAE and the share within 0.5 s), precision, recall, and the share of usable picks. A usable pick is a detection within 0.5 s. We track it because recall alone rose once without better picks. Each metric is reported by era, volcano, instrument and component count, as roadmap Text S2 asks.

## More data and open items

The biggest gain available is a fresh su export. The current one stops on 2024-01-08, so there are no picks at all for the 2025 Rainier pilot year.

- [ ] Request a PNSN su pick export from 2024-01-08 to now, with the same columns as `su_picks.txt`.
- [ ] Fetch the 583 events from 2001 (790 picks) from PNWstore. They were skipped because retrieval started at 2002.
- [ ] Check leakage into the zero-shot controls. 4,603 of our events are also in the curated `common_dataset` set. If any pretrained weights saw those traces, the controls are not held out on them. \[verify\] which dataset from Ni et al. (2023) you mean, and which weights used it.
- [ ] Confirm what the `quality` column means (0 to 1) before it sets label width or sample weights.
- [ ] Get the full PNSN catalog, all event types, to clean the noise windows.

**Order of work once you agree.** Pick registry and split (local, no downloads), then the 2001 fetch, then the SeisBench-format dataset with `native_sr` and the first-arrival sample, then the augmentation pipeline with unit tests, then the three arms.

Code lives in the new `surfcat` repository, laid out as in `ROADMAP.md`. Stage 4 goes in `src/surfcat/pick/`.
