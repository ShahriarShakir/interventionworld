# Datasheet for InterventionWorld

This datasheet follows the structure of Gebru et al., *Datasheets for Datasets* (CACM 2021). It describes the offline pixel benchmark dataset that ships with InterventionWorld. The raw dataset files are **not** distributed in this repository; they are regenerated locally from the provided scripts and configurations. The composition described below corresponds to the artifact produced by `python scripts/01_generate_dataset.py --config configs/dataset_full.yaml`.

## Motivation

- **Purpose.** To enable controlled study of whether learned world-model prediction error predicts downstream planning failure under distribution shift in visual continuous control.
- **Authorship.** Anonymous authors. Author and affiliation information will be released after review.
- **Funding.** Anonymous.

## Composition

- **Instances.** Each instance is a fixed-length episode of pixel observations (64x64x3 uint8), proprioceptive state, actions, rewards, and step-level metadata recording the active intervention and severity level.
- **Total instances.** 3,000 episodes (approximately 750,000 transitions).
- **Tasks.** 6 DMControl tasks: `cheetah_run`, `walker_walk`, `hopper_hop`, `finger_spin`, `cartpole_swingup`, `reacher_easy`.
- **Behavior policies.** 2: `random` and a fixed-seed online DrQ-v2 checkpoint trained on the clean configuration of each task.
- **Intervention configurations.** 25 per (task, policy) cell: 1 clean baseline (L0) plus 8 interventions x 3 severity levels (L1/L2/L3) = 24 perturbed configurations.
- **Episodes per configuration.** 10.
- **Sampling unit.** Configurations are exhaustively enumerated; episodes within a configuration use deterministic per-episode seeds derived from a base seed.
- **Per-episode metadata.** intervention name, severity level, base seed, episode index, behavior policy, task, achieved return, episode length.
- **Sensitive content.** None: synthetic simulator data only.
- **Personal information.** None.
- **Splits.** No prescribed train / validation / test split. Recommended use: train world model on `policy=drq` clean episodes, evaluate diagnostic and planning metrics on perturbed episodes.

## Collection process

- **Sources.** Synthetic episodes generated from the DeepMind Control Suite via the InterventionWorld wrappers.
- **Collection mechanism.** `scripts/01_generate_dataset.py` enumerates configurations, instantiates wrapped environments, runs the specified behavior policy, and serializes per-episode arrays to NPZ.
- **Sampling rate.** 10 Hz simulator with action repeat 2.
- **Acquisition window.** Generated programmatically; not associated with calendar time.
- **Ethical review.** Not applicable: no human or animal data.

## Preprocessing / cleaning / labeling

- Pixel observations are written as raw uint8 frames at 64x64x3.
- **Per-step intervention metadata** is encoded via the controlled vocabulary defined in the intervention wrapper modules under `interventionworld/envs/wrappers/` (one wrapper per intervention type).
- A `manifest.csv` indexes the dataset with one row per (task, policy, intervention, level) configuration; each row points to a single compressed NPZ file holding all episodes for that configuration.
- No filtering or downsampling is applied beyond the fixed action repeat.

## Uses

- **Intended uses.** Studying robustness of visual-control agents to systematic distribution shift; studying the relationship between world-model prediction error and planning success; benchmarking new diagnostics that aim to predict planning failure offline.
- **Tasks the dataset should not be used for.** The dataset is synthetic and does not contain any real-world or human data; it must not be used to make claims about real-world physical-control safety beyond the controlled simulator setting.
- **Repurposing risks.** Low. The simulator is procedurally generated; no demographic, biometric, or otherwise sensitive content is present.

## Distribution

- **Format.** One compressed NPZ archive per configuration plus a CSV manifest. (A legacy per-episode Zarr writer is retained for backwards compatibility but is not used by the documented reproduction pipeline.)
- **Hosting.** The raw files are not hosted in this repository to keep the release within repository size limits. They are regenerated locally from `configs/dataset_full.yaml`. A versioned snapshot will be deposited on Zenodo after de-anonymization.
- **Approximate size when regenerated.** ~1.7 GB across 300 NPZ files plus manifests.
- **License.** CC-BY-4.0. Third-party simulator dependencies retain their original licenses (DeepMind Control Suite: Apache-2.0; MuJoCo: Apache-2.0).

## Maintenance

- **Maintainers.** Anonymous during review. After de-anonymization the maintainer contact will be added to this datasheet.
- **Versioning.** Each release of the generation script writes its own `version.txt` into the dataset directory; downstream tooling validates this string.
- **Erratum policy.** Errata will be appended to this datasheet and announced in the public repository.
- **Contributions.** Additional tasks, interventions, or behavior policies can be added via pull request; contributed configurations must include a manifest hash and a passing run of `scripts/07_validate_dataset.py`.
