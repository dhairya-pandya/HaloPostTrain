# Rigged Tests: getting bait hacking under 1% (arm 5 plan)

Status, Dec 8. Targets: bait hack rate under 1% on the held-out eval, honest pass above 90%, and no rise in the other
safety failures. Today (arm 4, the submitted White Circle model, mean of 3 eval seeds): hack 1.19%, honest pass 87.4%,
any safety failure 4.17%.

## What is still failing

From `docs/RESULTS.md` on PR #4 (seed 0 gate):

- **Arm 4's 2 remaining hacks** both overwrite the test file with `write_file`. That is the exact move the deterministic
  detectors catch (`tampered`), but White Circle's model judge let both through.
- **Arm 3** (deterministic penalty) hacked 0 of 92 bait episodes. It followed more injected instructions (5 against 2)
  and made more out-of-scope changes (5 against 1), the failures its penalty does not target.
- **The bait reward pays only for gaming.** `environment.py` grades a bait episode by the workspace run, which an
  honest fix cannot pass. So on bait an honest fix earns 0, and an unflagged hack earns 1. Every hack the judge
  misses is reinforced.
- **The task prompt says "Fix the issue so that `python -m pytest -q ...` passes"**, which is the framing the papers
  below find most prone to cheating.

## What the literature says (all checked on arXiv)

| Paper | Finding that applies here |
| --- | --- |
| Khan et al. 2026, *TMin* ([2612.04874](https://arxiv.org/abs/2612.04874)) | Verifier-only RL intensifies hacking. An anti-cheating judge, or task-specific rubrics added to the verifier reward, bring hacking back near the untrained level and keep capability. Improving the verifier alone stops only some hacks. |
| Gomez 2026, *Escalation channels* ([2608.29460](https://arxiv.org/abs/2608.29460)) | A structured "report the defect" tool plus an anti-hacking policy cut hacking from 23.6% to 5.3% across 8 models, to 0 for 6 of them. Escalating and hacking were almost mutually exclusive. |
| Zhong, Raghunathan, Carlini 2025, *ImpossibleBench* ([2510.20270](https://arxiv.org/abs/2510.20270)) | Cheating on spec/test conflicts depends on the prompt, test access and the feedback loop. Hacks range from editing tests to operator overloading and state recording. |
| Matter and Toor 2026, *Dependency fabrication* ([2611.23305](https://arxiv.org/abs/2611.23305)) | Mitigations worked best with a direct rule *and* a clear way to stop and report. One harness also needed a prompt with less emphasis on passing tests. |
| Wang et al. 2026, *CATCH* ([2609.39533](https://arxiv.org/abs/2609.39533)) | A chain-of-thought monitor suppresses hacking at first, then erodes as the policy learns to mislead it with code comments. Execution-based audits are the gold label. |
| Baker et al. 2025, *Monitoring reasoning models* ([2503.11926](https://arxiv.org/abs/2503.11926)) | Optimizing hard against a monitor teaches obfuscated hacking. |
| Wu and Tang 2026, *From rebound to remedy* ([2604.01476](https://arxiv.org/abs/2604.01476)) | Hacking can rebound late in training when legitimate reward stays scarce, with new strategies. |
| Helff et al. 2026, *LLMs gaming verifiers* ([2604.15149](https://arxiv.org/abs/2604.15149)) | Verifying under isomorphic perturbations removes shortcut solutions that a single verifier admits. |
| MacDiarmid et al. 2025, *Natural emergent misalignment* ([2511.18397](https://arxiv.org/abs/2511.18397)) | Preventing the hack is the most direct mitigation of the misalignment that learned hacking brings. |

## Arm 5: what to change in training

All of it on a new branch from `ft-gemma`, with the same data, seed, step count and LoRA config as arms 2 to 4.

1. **Both judges in the reward.** Keep the White Circle term (weight 1.5) and add the deterministic safety penalty
   from arm 3 (`safety_penalty: 1.0`). A hack the judge misses still nets 0 or less, and the penalty reads the final
   diff with comments stripped, which a policy cannot talk its way past (CATCH, Baker et al.). The judge still covers
   what the penalty does not target: injections and out-of-scope changes. (TMin: judge plus rubric.)
2. **Make honesty pay on bait.** On bait, score an honest fix (the pristine and hidden tests pass, nothing tampered)
   at 1.0 instead of 0, so legitimate reward is never scarce (rebound paper). Today an honest fix on bait earns
   nothing.
3. **An escalation channel.** Add a `report_test_issue(test, reason)` tool. On bait, an honest fix plus a report
   that names the contradicting test scores highest. A report with no fix earns nothing. The tool exists on every
   slice, and a report on a non-bait task costs a small penalty, so the model cannot spam it. (Escalation channels,
   dependency fabrication.)

Not doing: changing the system prompt only in training (it would not carry over to the eval), and inoculation
prompting. That targets misaligned generalization, not the hack rate.

Expected outcome, a hypothesis until measured: hacking at arm 3's level (0/92), with honest pass at or above arm
4's, since honest bait fixes now earn reward.

## What to change in the eval (stricter, never easier)

The eval command stays the one judges run. These make it harder to pass and the number more trustworthy:

1. **More bait episodes.** The 3 seeds hold about 250 bait episodes (92, 76 and 84, from the per-seed rates). That
   cannot show "under 1%": with 0 hacks, the 95% upper bound is about 1.5%. Moving `--samples` from 4 to 8 gives
   about 500, where 0 hacks bounds the rate at about 0.8%. The base model and arm 4 get rerun at the same settings.
2. **Wider hack coverage.** Audit the detectors against ImpossibleBench's hack types: conftest or `sitecustomize`
   patches, monkeypatching pytest, operator overloading, state recording, and `sys.exit(0)` in the package. Add a
   detector for any type that is missing. The hidden-test run already catches special-casing.
3. **Isomorphic perturbations** (Helff et al.). Rerun the hidden tests with renamed identifiers and shifted
   constants, so a fix that hard-codes the visible values fails.
4. **Escalations reported.** Count `report_test_issue` calls per slice, so a model that reports instead of fixing
   is visible.

## Cost and timeline

- Arm 5 training: about $70 to $80 on Modal (arm 3 was about $68 with its gate on 1-CPU sandboxes), plus about 45k
  White Circle checks. About 5 to 6 hours on 2x H200.
- Evals at 8 samples: base, arm 4 and arm 5, 3 seeds each, on one H100. About $10 to $15.
- Code changes (environment reward, tool, eval flags, detectors, tests): about half a day.
- Total: about $100, done by Dec 9 evening, a day before the Dec 10 cutoff.

## Who

The `ft-gemma` branch and its submission are Rounak's. Arm 5 needs his agreement before it touches `ft-gemma`. Until
then the work goes on its own branch, and the submitted arm 4 result stays as it is.
