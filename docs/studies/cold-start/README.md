# Cold-start study

This study checks that the public documentation works for people who did not build
ssrobot (#258). Automated tests prove the behavior; this study finds where the
explanation still depends on knowledge only the authors have. It is a release gate for
v0.1 (#34).

## Paths

Each participant follows one path, from the task card below:

1. **First motion.** Install ssrobot, obtain a first planned motion, then find and
   replay the evidence it produced.
2. **An application.** Write a small application on the example robot package that
   ships with ssrobot.
3. **A new robot.** Turn a MuJoCo model of an unfamiliar robot into a robot package,
   inspect and check it, and move it.

## Materials

Each pass fixes one release candidate:

- the ssrobot wheel built from one commit, and that commit's README and `docs/`, which
  are the public documentation;
- for path 3, [`bench_arm.xml`](bench_arm.xml): a four-joint arm whose two fingers are
  coupled by an equality constraint and driven by one actuator. It is unlike the
  example arm, and neither the documentation nor the tests use it;
- a clean environment on the participant's own machine, with Python 3.11 to 3.13 and no
  checkout of ssrobot.

Until ssrobot is on PyPI, the participant is told one thing beyond the card: install the
wheel in place of the README's `pip install` line, with the same extras. A participant
may use anything public: the GitHub repository and its examples, `--help`, docstrings,
and web search. Reading installed source is allowed and recorded.

## Participants

A participant writes Python and has used a robot simulator or motion planner, and has
not worked on ssrobot or read its code. One participant per path per pass is enough;
the study is not a survey. Nothing about a participant is recorded beyond the path they
followed and how many times they had used MuJoCo before (never, a few times, often).

## Task cards

Give the participant only their card and the materials.

> **Path 1.** Starting from the README, install ssrobot in a clean environment and get
> the robot to perform its first planned motion. Then find the evidence the run
> produced and replay it: reconstruct what happened from the recorded output, without
> running the simulation again. Afterwards: what files did the run produce, what does
> each contain, and how did you replay it?

> **Path 2.** Using the example robot package that ships with ssrobot, write a small
> program, `app.py`, that in MuJoCo plans and executes one motion of the arm, then plans
> and executes a second motion from the state the first actually ended in, records the
> run so it can be inspected afterwards, and prints whether each motion succeeded and
> how long its trajectory was. It must run with `python app.py` against the installed
> package. Afterwards: what is the difference between a runtime and a context, and why
> do both exist? What is the difference between a snapshot and an execution, and how
> did your second motion use them?

> **Path 3.** `bench_arm.xml` is a MuJoCo model of your lab's robot. Following the
> authoring documentation, make it an ssrobot robot package; inspect what ssrobot
> loaded and check that the arm, its tool point, and its gripper are right; build it as
> an installable distribution and check the built artifact as the documentation
> recommends; then load it and plan and execute one arm motion in MuJoCo. Afterwards:
> what does the manifest add that the MJCF does not provide, and what stays
> authoritative in the MJCF?

## Observation

An observer watches without helping. When the participant would otherwise stop, the
observer may intervene once per obstacle, and records the intervention. Each
intervention is a finding. Record:

- **Outcome:** completed, completed with interventions, or blocked, per step.
- **Steps:** the commands run and the section of the documentation followed at each.
- **Friction**, one row per obstacle: where it happened, what happened (with the exact
  error text), what the participant needed to know, its severity (blocking, costly, or
  minor), and how they got past it. Include undocumented prerequisites, dependency
  choices they had to make, misleading diagnostics, concepts misunderstood, searches,
  and every reading of installed source.
- **Explanations:** the answers to the card's questions, in the participant's words.
- **Elapsed time**, as description, never as a target.

## Acting on findings

A finding is fixed in the command or document that owns it (see
[documentation.md](../../documentation.md#document-ownership)), never with a second
tutorial that works around the product. Anything not fixed before the release is
recorded as a release limitation with an issue that owns it. A second pass, with new
participants and the fixed release candidate, must complete all three paths with no
blocking undocumented decision.

## Passes

| Pass | Release candidate | Participants | Report |
| --- | --- | --- | --- |
| Pilot | `8296d5e` | Agents, not people: one per path | [pilot.md](pilot.md) |
| Candidate rerun (#34) | `0.1.0rc1` (`f1299ee`) | An agent, not a person: the three rehearsal steps | [rc1-rerun.md](rc1-rerun.md) |
| First | | | |
| Second | | | |

The pilot rehearses the protocol and removes friction cheaply before people spend time
on it. It does not meet any of #258's acceptance criteria, which require people
unfamiliar with the implementation.
