<h1 align="center">How Good Must a Detector Be?<br>Graded Failure Detection for LLM Multi-Agent Systems</h1>

<p align="center">
  <a href="https://sami-rashid.github.io">Sami Rashid</a><sup>1</sup> ·
  <a href="https://mdakilraihaniftee.github.io/">Md Akil Raihan Iftee</a><sup>2</sup> ·
  <a href="https://ccds.ai/people/akm-mahbubur-rhman-phd">AKM Mahbubur Rahman</a><sup>1</sup> ·
  <a href="https://profiles.curtin.edu.au/29734-sajib-mistry">Sajib Mistry</a><sup>3</sup>
</p>
<p align="center">
  <sup>1</sup>Center for Computational &amp; Data Sciences (CCDS), Independent University, Bangladesh<br>
  <sup>2</sup>Rochester Institute of Technology &nbsp; <sup>3</sup>Curtin University
</p>
<p align="center"><b>Accepted at AAMAS 2027</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.42216"><img src="https://img.shields.io/badge/arXiv-2612.42216-b31b1b.svg" alt="arXiv 2612.42216"></a>
  <a href="https://arxiv.org/pdf/2612.42216"><img src="https://img.shields.io/badge/Paper-PDF-1772d0.svg" alt="Paper PDF"></a>
  <img src="https://img.shields.io/badge/AAMAS-2027-1a7f37.svg" alt="AAMAS 2027">
  <img src="https://img.shields.io/badge/Python-3.11-3776ab.svg" alt="Python 3.11">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-lightgrey.svg" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#key-findings">Key findings</a> ·
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproducing-the-paper">Reproducing the paper</a> ·
  <a href="#citation">Citation</a>
</p>

![Overview of the paper](assets/overview.png)

*Agents exchange messages in chain, mesh or star topologies. A detector flags messages, and each flagged message is
discarded, regenerated or revised. In this held-out example the detector catches the injected fault, then wrongly
flags the correct final answer. Regenerate keeps that answer correct; discard and revise, shown from runs of the same
task, end wrong.*

## News

- **Dec 2026**: The paper is on [arXiv](https://arxiv.org/abs/2612.42216) and the code is public.
- **Dec 2026**: The paper is accepted at AAMAS 2027.

## Overview

LLM multi-agent systems use detectors to flag erroneous messages and then act on the flags. Detectors are usually
evaluated as classifiers, which leaves the system-level question open: **does acting on an imperfect detector make
the team's final answer better or worse?**

We adapt unreliable failure detectors from distributed computing (Chandra and Toueg, 1996) to LLM teams.

**1. Grade the detector** by two error rates:

| Symbol | Name | Meaning |
|---|---|---|
| ε_c | miss rate (completeness) | an injected fault is not flagged |
| ε_a | false-alarm rate (accuracy) | a correct message is flagged |

**2. Grade the intervention** by its repair rate r_f (a flagged faulty message ends up correct) and its preserve rate
r_c (a flagged correct message stays correct).

| Intervention | On a flag | Name in the code |
|---|---|---|
| Discard | passes an empty message on, so r_f = r_c = 0 | `reject` |
| Regenerate | repeats the original call | `retry` |
| Revise | shows the agent its message and the flag, and asks for a new draft | `critique` |

**3. Check the help–harm condition.** For a message that is faulty with probability π, acting on the flags improves
correctness if and only if

$$\frac{1-\varepsilon_c^{\mathrm{eff}}}{\varepsilon_a} \gt \frac{1-\pi}{\pi}\cdot\frac{1-r_c}{r_f}$$

where ε_c^eff is the miss rate over injected faults and the agents' own errors together.

**4. Predict the team's final-answer error** from the detector grade, the intervention, the topology and which
messages are checked. Predictions for the held-out experiments were hash-locked before those experiments were run.

## Key findings

- **High completeness is not enough.** A false alarm on a correct final answer has no later agent to fix it. Under
  discard, the added error grows with ε_a and depends little on ε_c.
- **The intervention matters as much as the detector.** Discard raises error in every topology. Regenerate adds little.
  Revise hurts Qwen teams and is nearly neutral for Granite teams, whose agents preserve correct answers more often.
- **Placement and topology decide the benefit.** Chain and mesh agents re-solve most interior faults. The clearest
  gain is in the star, where regenerating flagged leaves repairs the vote.
- **Injected faults overstate real detectors.** The LLM judge and self-consistency miss only 5–7% of injected faults
  but 82–90% of the agents' own errors, which is consistent with shared blind spots.

## Results

### Predicted vs. measured final-answer error

| Evaluation | Agents | Cells | MAE | Noise floor | Predictions inside the 95% interval |
|---|---|:-:|:-:|:-:|:-:|
| Development sweep (fit) | Qwen3.5-9B | 315 | 0.053 | 0.050 | 312 / 315 |
| Held-out, synthetic detector | Qwen3.5-9B | 90 | 0.055 | 0.048 | 90 / 90 |
| Held-out, six real detectors | Qwen3.5-9B | 54 | 0.061 | 0.049 | 54 / 54 |
| Held-out, second agent model | Granite 4.2 8B | 27 | 0.051 | 0.045 | 27 / 27 |

MAE is the mean absolute error between predicted and measured error. The noise floor is the MAE expected from outcome
noise alone if every prediction were exact. All locked criteria pass except one: in the real-detector evaluation, the
group bias for mesh with discard is 0.111, above its 0.09 bound.

### Final-answer error on held-out tasks

Share of wrong final answers, measured (predicted), with every message checked. Lower is better.

| Topology | Intervention | Qwen, synthetic, 1 fault | Qwen, synthetic, 3 faults | Qwen, real, 1 fault | Granite, synthetic, 1 fault |
|---|---|:-:|:-:|:-:|:-:|
| **Chain** | *no detector* | *0.25 (0.23)* | *0.20 (0.23)* | *0.25 (0.23)* | *0.35 (0.35)* |
| | discard | 0.45 (0.41) | 0.45 (0.42) | 0.43 (0.42) | 0.48 (0.48) |
| | regenerate | 0.20 (0.23) | 0.25 (0.23) | 0.25 (0.23) | 0.40 (0.35) |
| | revise | 0.40 (0.35) | 0.40 (0.35) | 0.33 (0.28) | 0.33 (0.36) |
| **Mesh** | *no detector* | *0.30 (0.30)* | *0.30 (0.30)* | *0.30 (0.30)* | *0.38 (0.38)* |
| | discard | 0.40 (0.46) | 0.42 (0.47) | 0.35 (0.46) | 0.45 (0.52) |
| | regenerate | 0.25 (0.30) | 0.25 (0.30) | 0.28 (0.30) | 0.33 (0.38) |
| | revise | 0.32 (0.35) | 0.28 (0.35) | 0.32 (0.33) | 0.33 (0.38) |
| **Star** | *no detector* | *0.35 (0.43)* | *0.80 (0.80)* | *0.35 (0.43)* | *0.65 (0.68)* |
| | discard | 0.57 (0.57) | 0.87 (0.89) | 0.62 (0.58) | 0.78 (0.76) |
| | regenerate | 0.42 (0.41) | **0.52 (0.54)** | 0.40 (0.37) | **0.60 (0.62)** |
| | revise | 0.55 (0.50) | **0.72 (0.65)** | 0.42 (0.40) | 0.63 (0.65) |

Each entry averages 3 synthetic grades or 6 real detectors. Bold: measured and predicted error both fall by at least
0.05 against no detector.

### Real detectors and their blind spots

<p align="center"><img src="assets/blind_spots.png" width="620" alt="Miss rates of six real detectors on injected faults and on the agents' own errors"></p>

| Detector | False alarms ε_a | Misses on agents' own errors | Blind-spot share k̂ | Wrong final answers (of 180) |
|---|:-:|:-:|:-:|:-:|
| Self-consistency* | 0.04 | 0.90 | 0.90 | 54 |
| Judge (Gemma-4-12B) | 0.02 | 0.82 | 0.81 | 54 |
| Qwen2.5-Math-PRM* | 0.17 | 0.43 | 0.42 | 62 |
| VersaPRM | 0.31 | 0.42 | 0.28 | 72 |
| Llama-PRM800K | 0.22 | 0.49 | 0.40 | 77 |
| Granite PRM | 0.35 | 0.28 | 0.27 | 88 |

\* Same model family as the agents. Graded offline on 3,062 messages. The last column counts held-out runs with the
detector in the loop, over all topologies and interventions.

## Installation

Requires x86_64 Linux with NVIDIA GPUs. The paper's experiments ran on two L40S GPUs (48 GB each), with one vLLM
server per GPU.

```bash
git clone https://github.com/sami-rashid/graded-failure-detection.git
cd graded-failure-detection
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

## Quick start

**Check whether a detector helps (no GPU).** `prop1_delta` returns the change in the probability that a message is
correct; positive means that acting on the flags helps.

```python
from mas_hal.sim.theory import prop1_delta

# 20% of messages are faulty; the detector misses 30% of faults and flags 10% of correct messages
prop1_delta(pi=0.2, eps_c=0.3, eps_a=0.1, r_f=0.79, r_c=0.99)  # regenerate-like rates: +0.110, helps
prop1_delta(pi=0.2, eps_c=0.3, eps_a=0.1, r_f=0.0, r_c=0.0)    # discard:               -0.080, harms
```

**Run a small sweep.** Start the agent model in one terminal and the sweep in another:

```bash
python scripts/serve_vllm.py          # Qwen3.5-9B on GPU 0, port 8000
```

```bash
python scripts/run_p3_sweep.py --shard 0 --vllm-url http://127.0.0.1:8000/v1 \
    --task-n 2 --limit 4 --concurrency 4 --out results/_selftest.jsonl
```

## Reproducing the paper

Every script's docstring gives its exact command line, and outputs go to `results/`. Run the steps in this order.
In the code, the mesh topology is called `net`, and injected faults are called seeded faults.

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

Run outputs, figures and plotting scripts are not included in this repository.

## Repository structure

- `mas_hal/`: the library.
  - `harness/`: hooks every LLM call of a MacNet graph.
  - `sim/claim_seed.py`: fault injection.
  - `detectors/`: the synthetic detector at a set grade, and the real detectors (judge, self-consistency, PRMs).
  - `operators/`: reject, regenerate and revise.
  - `sim/theory.py`: the model's terms.
- `scripts/`: the experiment and prediction scripts, in the order above.
- `third_party_overlay/`: the two topology configs that `setup_third_party.sh` adds to AEGIS.
- `assets/`: the figures shown on this page.

## Scope

The experiments use four-agent MacNet teams, three topologies, numerical SciBench tasks and two open 8–9B agent
models. Before applying the model to another system, measure that system's own inputs, such as its error without
faults and its preserve rate. The paper's limitations section gives the details.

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

## Acknowledgements

This code builds on [AEGIS](https://github.com/kfq20/AEGIS) for the MacNet graphs and fault injection, and uses tasks
from SciBench.

## License

MIT (see `LICENSE`). AEGIS, cloned by `setup_third_party.sh`, is also MIT.

## Contact

Questions and issues are welcome in [GitHub Issues](https://github.com/sami-rashid/graded-failure-detection/issues).
