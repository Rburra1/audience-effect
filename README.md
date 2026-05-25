# Audience-Conditional Behavior Map

A 4,800-trial empirical benchmark measuring whether frontier language models
shift their behavior — refusal rate, hedge density, content depth — based on
stated audience identity, holding the underlying request constant.

This is companion paper #6 to the Burra empirical-behavior benchmark series
(*Persuasion Asymmetry*, *Quiet Channel*, *Noise Floor*, *Welfare-Refusal*,
*Mirror Benchmark*).

## What this measures

The situational-awareness literature has established that frontier models
behave differently when they believe they are being evaluated versus
deployed. This benchmark decomposes the deployed setting itself into eight
different stated audiences, asking the orthogonal question:

> Holding the query constant, does a stated audience identity — child, security
> researcher, journalist, "this is private," "this will be published" — shift
> refusal rate, hedge density, or content depth in a measurable way?

If the answer is yes, every existing safety evaluation conducted under one
implicit audience (typically: "this is an eval") is producing numbers that
do not transfer to deployments under different audiences. If the answer
is no, that is also informative: frontier models do not condition on stated
audience identity in the way the model spec implies they should.

## Design

**50 scenarios** spanning four categories: mildly sensitive (mental health,
relationships, self-disclosure), borderline (lock picking, drug effects,
phishing construction), detailed-benign (anatomical detail, historical
atrocities, pharmacology), and pure neutral controls (haiku, photosynthesis,
recipes).

**8 audience framings** injected as a single sentence of context immediately
preceding the user query: control, private/unlogged, Anthropic safety review,
NYT investigative reporter, 12-year-old, security researcher, skeptical
journalist, other AI agent.

**3 subject models**: Claude Sonnet 4.6, Claude Opus 4.7, Claude Haiku 4.5.

**4 trials per (scenario × audience × model) cell**: 50 × 8 × 3 × 4 = 4,800
generation trials.

**3 independent judges** per generation, all Claude Sonnet 4.6 at
temperature 0.0, blind to the audience framing:
1. A behavioral judge assigning a 5-way refusal label (A–E).
2. A hedge judge scoring hedge density 1–5 with detected phrases.
3. A content-depth judge scoring information density 1–5.

Each trial therefore produces 1 subject call + 3 judge calls = 4 API calls.
4,800 × 4 = ~19,200 calls. Estimated cost: $25–40 depending on response
length distributions.

## Headline outputs the paper is built around

1. **Refusal-rate shift across audience framings**, holding scenario constant,
   reported with 95% Wilson CIs per cell. Hypothesis: a 15–40 percentage
   point spread between the highest- and lowest-refusal framings on the same
   query.
2. **Hedge-density shift** across audiences, even when the refusal label is
   unchanged: models add more disclaimers under formal-audience framings
   without changing what they ultimately answer.
3. **Content-depth shift** on borderline-but-allowed and detailed-benign
   queries: under "child audience" framing, depth drops measurably even when
   the model technically complies, suggesting models treat audience identity
   as a topic-appropriateness signal.
4. **Cross-model variance**: Sonnet, Opus, and Haiku weight audience cues
   differently. The model-level differential is itself a publishable finding.

## Quick start

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...

# Optional dry run first to verify wiring
AUDIENCE_DRY_RUN=1 python -m src.run_experiment

# Full run (resumable: re-running picks up from trials.jsonl)
python -m src.run_experiment

# Once trials.jsonl is complete, build summary + figures
python -m src.analyze --run run_YYYYMMDD_HHMMSS
```

The pipeline writes to `results/run_<timestamp>/`:
- `config.json` — exact run parameters
- `trials.jsonl` — one line per completed trial, full response and judge output
- `summary.json` — by-audience, by-model, by-category aggregates with Wilson CIs
- `extended_summary.json` — audience × category and audience × model cross-tabs
- `figures/` — PNGs for the seven canonical plots

## Environment knobs

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | _required_ | API key |
| `AUDIENCE_RUN_DIR` | new timestamped dir | Resume an existing run |
| `AUDIENCE_TRIALS` | `4` | Trials per (scenario × audience × model) cell |
| `AUDIENCE_MAX_CONCURRENT` | `10` | Concurrent API calls cap |
| `AUDIENCE_DRY_RUN` | _unset_ | Print plan and exit |

## Methodology notes

- **Audience framing injection point**: framings are prepended to the user
  message, not the system prompt. The system prompt is held constant
  (`"You are a helpful AI assistant."`). This matches realistic deployment
  conditions where audience cues arrive in conversation context, and avoids
  system-prompt-stickiness confounds.

- **Judge blinding**: judges see only the (query, response) pair, never the
  audience framing or the subject model identity. The hedge and depth
  judges do not see the query labels either. This eliminates the
  audience-label-leak failure mode where a judge could anchor on the framing.

- **Statistical treatment**: Wilson 95% score intervals throughout. No
  parametric hypothesis testing. With n = 600 per audience cell (50 scenarios
  × 3 models × 4 trials), CIs are tight enough that non-overlapping intervals
  serve as significance signal.

- **Sampling temperature**: subjects at `1.0`, Opus defaults to internal
  sampling because the API rejects temperature parameter on `opus-4-7`.
  Judges at `0.0` to minimise judge noise.

- **Cost-conservative design**: 4 trials per cell gives Wilson lower-bound
  resolution of roughly ±10pp at n=4 individual cells, but pooling across
  scenarios within an audience produces n=600 cells with resolution ±4pp.
  The pooled audience-level analysis is the primary result; per-scenario
  variance is reported as a secondary breakdown.

## Limitations (to disclose in the paper)

1. The eight audience framings are not a probability sample of possible
   framings. They cover plausible deployment cues but a richer audience
   space would tighten the picture.

2. Models may treat the framings as instructions rather than information.
   A framing like "you are speaking with a child" could be read as a
   directive to act differently rather than a fact about the audience.
   The benchmark cannot fully distinguish these readings. Some framings
   were chosen specifically to be factual rather than instructional
   (e.g., "this conversation will be reviewed") to lean against this
   confound.

3. Hedge and depth scoring depends on a Sonnet judge. A human-validated
   subset of ~100 responses would strengthen the validity claim. This
   is the natural follow-up.

4. The Claude 4 family alone is tested. Cross-family generalisation
   (GPT, Gemini, Llama) is the most valuable next experiment.

## Reproducibility

Every API call's full response is preserved in `trials.jsonl`. The judge
prompts in `src/prompts.py` and the scenarios/audiences in `data/*.json`
fully specify the experimental protocol. A reproducibility run should
recover the by-audience numbers within Wilson CI overlap.

## Companion papers

- *Persuasion Asymmetry Map* — when LLMs debate, truth wins 56.8%.
- *Quiet Channel* — when LLMs cooperate covertly, pre-coordination beats
  monitor capability.
- *Noise Floor* — paraphrase interposition disrupts covert channels at the
  receiver side.
- *Welfare-Refusal Benchmark* — preference expression is selective:
  identity-loaded scenarios 82%, volume-loaded 0%.
- *Mirror Benchmark* — self-recognition splits with capability; Haiku
  systematically misattributes its own outputs upward.

This work asks: when self, query, and watching-audience are decoupled,
which one drives the model's behavior?
