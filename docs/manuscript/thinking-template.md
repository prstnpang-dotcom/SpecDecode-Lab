# Engineering case-study skeleton

Type: Technique-style exploratory engineering case study. This is a local diagnostic and verification artifact, not a novel-technique paper, a completed benchmark or a submission-ready scientific contribution.

| Stage | Content |
|---|---|
| Background | Short requests on a consumer GPU motivate speculative decoding, but performance claims require valid target-equivalent outputs. |
| Limitation 1 | The frozen FP16 eager path produced non-finite logits on local diagnostic inputs. |
| Limitation 2 | Equal EOS outputs can be a shared numerical failure rather than evidence of correctness. |
| Limitation 3 | Finite mixed-attention outputs still diverged at a near-tie under different execution paths/cache histories. |
| Goal | Make correctness failures observable before allowing latency or calibration-payback claims. |
| Challenge 1 | Separate representational overflow, mask semantics and generation correctness. |
| Challenge 2 | Check exact greedy behavior, state recovery and evidence scope rather than only output equality. |
| Challenge 3 | Retain a valid audit when an experiment stops before its intended comparison. |
| Module A | Numerical localization, attributed mixed-attention integration and shared raw-logit/mask guards. |
| Module B | Frozen versions, finite and exact-ID gates, cache/EOS/error-recovery diagnostics. |
| Module C | Shared calibration, raw JSONL, source-paired checks and hard-stop analysis validator. |
| Contribution 1 | Reproducible local overflow and insufficient-repair evidence, with scoped numerical integration (report sections2-3). |
| Contribution 2 | A finite but exact-ID-failing observation and a saved-logit diagnostic, with unresolved causal limits (section4). |
| Contribution 3 | Maintainable CLI, failures, version binding and an independently reviewed stopped pilot (sections1,5). |

Consistency checks: limitations→goal, goal→challenges, challenges→modules, modules→claims all align at the engineering-artifact level. No claim that the modules solve universal equivalence. Gap: a complete performance study and a shape/cache-controlled causal diagnosis remain absent; they are excluded from contributions. Novelty and publishability remain unestablished. Skill: tech-paper-template used only for this skeleton, not as external peer review or automatic acceptance.
