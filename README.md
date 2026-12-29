# How Good Must a Detector Be? Graded Failure Detection for LLM Multi-Agent Systems

Code for the paper *How Good Must a Detector Be? Graded Failure Detection for LLM Multi-Agent Systems*
by Sami Rashid, Md Akil Raihan Iftee, AKM Mahbubur Rahman and Sajib Mistry (accepted at AAMAS 2027).

**Paper:** [arXiv:2612.42216](https://arxiv.org/abs/2612.42216) ([PDF](https://arxiv.org/pdf/2612.42216))

## What the paper asks

LLM multi-agent systems often use a detector to flag erroneous messages and then act on each flag: discard the
message, regenerate it, or revise it. Detectors are usually evaluated as classifiers. The system-level question is
whether acting on an imperfect detector's verdicts makes the team's final answer more accurate or less accurate.

We adapt unreliable failure detectors from distributed computing (Chandra and Toueg, 1996) to LLM teams:

- A detector is graded by two error rates: its miss rate on faulty messages (ε_c, completeness) and its false-alarm
  rate on correct messages (ε_a, accuracy).
- For each intervention, a necessary and sufficient help–harm condition says when acting on the detector helps.
- A model of final-answer error extends that condition to whole teams, using the detector grade, the intervention,
  the topology (chain, star, mesh) and which messages the detector checks.
- The model's predictions for the held-out experiments were hash-locked before those experiments were run.

Main findings:

- The predicted error matches the measured error on development tasks and on held-out tasks, including teams built
  on a second agent model (Granite) with its inputs re-measured.
- High completeness alone does not guarantee that monitoring helps. A false alarm on an otherwise-correct final
  answer reduces team accuracy. Discarding causes the largest loss; regeneration and revision limit the damage.
  Checking only the non-final messages reduces this harm further.
- Correlated detector–agent errors lower a detector's effective grade, creating shared blind spots.

## What this repository contains

The code that runs the experiments in the paper:

- four-agent MacNet teams (chain, mesh and star topologies) on SciBench problems, with every LLM call hooked;
- fault injection into chosen agents' messages;
- detectors in the loop: a synthetic detector at a set grade (ε_c, ε_a), and six real detectors (a Gemma-4-12B
  judge, self-consistency, and four process reward models);
- interventions on flagged messages: reject (discard), retry (regenerate) and critique-and-revise;
- the scripts that measure the model's inputs and compute the predicted error.

Run outputs, figures and analysis scripts are not included.

## Setup

```bash
conda env create -f environment.yml   # environment "mas_hal"
conda activate mas_hal
pip install -e .                      # makes `import mas_hal` work
./setup_third_party.sh                # AEGIS (MacNet graphs, fault injection) at the pinned commit
python scripts/pull_task_sources.py   # task sources into data_cache/task_sources/
```

Agent models and detector models are served locally with vLLM (`scripts/serve_vllm.py --model ...`):

- Agent models: `Qwen/Qwen3.5-9B` and Granite 4.2 8B.
- Judge: `google/gemma-4-12B-it`.
- Process reward models: `ibm-granite/granite-3.3-8b-math-prm-v2`, `Qwen/Qwen2.5-Math-PRM-7B`,
  `UW-Madison-Lee-Lab/VersaPRM` and `UW-Madison-Lee-Lab/Llama-PRM800K`.

The experiments in the paper ran on two NVIDIA L40S GPUs (48 GB each), one vLLM server per GPU. Every script's
docstring gives its exact command line. Outputs go to `results/`.

## Layout

- `mas_hal/`: the library.
  - `harness/`: hooks every LLM call of a MacNet graph.
  - `sim/claim_seed.py`: fault injection.
  - `detectors/`: the synthetic detector at a set grade, and the real detectors (judge, self-consistency, PRMs).
  - `operators/`: reject, regenerate and revise.
  - `sim/theory.py`: the model's terms.
- `scripts/`: the experiment and prediction scripts, in the order below.
- `third_party_overlay/`: the two topology configs that `setup_third_party.sh` adds to AEGIS.

## Order of the experiments

1. **Single-fault reach** (no detector): `run_reach_measurement.py`.
2. **Synthetic-detector sweep** on development tasks 0–19: `run_p3_sweep.py`, one shard per GPU; then `merge_p3_shards.py`.
3. **Inputs to the prediction model**:
   - clean runs: `run_p3r_baseline.py`;
   - operator rates: `run_p3r_operators.py`, then `analyze_p3r3.py`;
   - star vote: `run_p3r_star_vote.py`.
4. **Predicted error on held-out tasks 20–39**:
   - `p3r5a_devcheck.py` (the model) and `compute_m2_4_prereg.py`;
   - then `p3r5a_prereg.py`, which uses `p3r5a_flag_replay.py` and `p3diag_replay_reject.py`.
5. **Measured error on held-out tasks**: `run_p3r_confirm.py`.
6. **Second agent model (Granite)**:
   - steps 3 and 5 with the Granite server;
   - `run_p4r7_se.py`, then `p4r7_se_estimate.py`;
   - predictions: `p4r7_predict.py`.
7. **Real detectors, offline grade**:
   - `p4r1_message_set.py` (messages and labels);
   - `p4r2_score.py` (one detector per run);
   - PRM variants and threshold choice: `p4r2_prm_variants.py`, `p4r2_prm_select.py`;
   - blind-spot share: `p4r3_kappa.py`.
8. **Real detectors in the loop**:
   - rechecks of saved redraws: `p4r4_recheck_messages.py`, then `p4r2_score.py` on that file, then `p4r4_recheck_judge_merge.py`;
   - predictions: `p4r4_predict.py`;
   - measured error: `run_p4r5_live.py`.

## Citation

```bibtex
@article{rashid2026detector,
  title         = {How Good Must a Detector Be? Graded Failure Detection for LLM Multi-Agent Systems},
  author        = {Rashid, Sami and Iftee, Md Akil Raihan and Rahman, AKM Mahbubur and Mistry, Sajib},
  journal       = {arXiv preprint arXiv:2612.42216},
  year          = {2026},
  eprint        = {2612.42216},
  archivePrefix = {arXiv},
  primaryClass  = {cs.MA},
  note          = {Accepted at AAMAS 2027}
}
```

## License

MIT (see `LICENSE`). AEGIS, cloned by `setup_third_party.sh`, is also MIT.
