# SG5 advisory audit — 22 November 2026

Authority: the supplied **Post-Midterm Advisory Subgroup Submission
Requirements.pdf**, CS-477 SEECS CV Face-Off 2026, deadline 17 November 2026.
This follow-up is dated after the deadline and does not establish timely email
submission or retroactively replace evaluation evidence.

## Baseline and preservation

Fetched `itx-hdr/G1-A1-Automatic-attendance-sys` through the local repository's
origin. Reviewed all eight fetched branch heads and their file inventories,
SG5 blob differences after normalizing the older `modules/` layout, relevant
commit history, root documentation, SG5 engine/protocol/CLI/tests, and the
submitted snapshot. [Branch inventory](evidence/2026-11-22/branch-audit.json).

| Remote branch | Head | SG5 relevance |
|---|---|---|
| main | 774709c | Latest integrated baseline, including Bahram's submission |
| sg1-midterm | f188cd5 | Same live SG5 sources; SG1 submission branch |
| sg1-week5 | 15b3a16 | Older layout/import/test differences, same SG5 engine |
| sg1-face-detection | d77ded4 | Module-only; no SG5 implementation |
| sg2-face-quality | b81691f | Module-only; no SG5 implementation |
| sg3-face-recognition | 620b82a | Module-only; no SG5 implementation |
| sg4-tracking | 991e693 | Re-entry experiments; same SG5 engine, older wrappers/tests |
| sg5-attendance | f91ae48 | Module-only older layout; same decision/persistence core |

The original checkout's `main` and `sg5-midterm-integration` were at `a2c04b6`.
Its working tree contains uncommitted app, SG4 build-script and SG5 changes,
including alternative decision code, tests, an audit, handoff documentation,
experiments and a demo runner. These were not reset, staged, copied into this
branch, or treated as reviewed deliverables. A separate worktree was created
on `sg5/advisory-completion-2026-11-22` at fetched `origin/main` (`774709c`).

Bahram (`bahr4mm`) committed the midterm files in `e535bca`, the snapshot in
`3ef6a1a`, and selection/disclosure updates in `f99baf4`. All existing midterm
files, including metadata files and other subgroups nested in the snapshot,
are preserved byte-for-byte. Existing snapshot SG5 Python/JSON/TOML sources
match the current live SG5 sources. No production algorithm rewrite is needed.

## Requirement coverage

| Advisory requirement | Already completed | Follow-up / remaining evidence |
|---|---|---|
| SG5 executable code | Live CPU engine and full submitted code snapshot | Added isolated dependency pins and runnable reproduction guide; original code unchanged |
| Primary and backup, rationale | Consecutive rule; relaxed configuration backup in evaluation README | Explicit primary/backup JSON and seven executable policy controls; backup remains uncalibrated |
| `midterm/README_mid_evaluation.md` | Present, authored/submitted by Bahram | Preserved; cannot independently verify what was presented in the room |
| Run commands and required packages | Existing README commands and full-pipeline requirements | Added SG5-only setup avoiding unrelated model dependencies |
| Latency/FPS and sharing | Mac mock runtime 0.57 s total / 0.28 s user CPU | Preserved as historical claim; added scoped Windows CPU per-call measurements, raw evidence and PR for team access |
| Demo video | Drive link in `demo_link.md` | Link retained; owner must confirm access and that it is the evaluation recording |
| AI/open-source disclosure | Claude disclosure and dependency note | Codex additions and open-source dependency links disclosed separately |
| Board owners/status/blockers | SG5 issues #10, #33, #34, #35 accessible | Issue updates possible; Project V2 listing/fields blocked by missing `read:project` scope |
| Subgroup email | No independently verified submission receipt | Do not send without user approval; see manual checklist below |

## Task ownership and blockers

Bahram's GitHub identity `bahr4mm` is supported by the submission commits and
the repository's assignable-user list. Existing local handoff documentation names
Muhammad Sanan and Bahram; it does not establish Sanan's assignable GitHub login.
Do not substitute the CLI account `Aliabbasqumbary` as a subgroup member.

| Task | Status for this audit | Blocker |
|---|---|---|
| #10 historical SG5 milestones | Closed historical record; retain | New synthetic results do not re-validate all old hardware/real-model claims |
| #33 classroom policy tuning | Open; synthetic candidate ready for review | Labeled development and held-out classroom streams; recognition quality |
| #34 manual-list comparison | Open / blocked | Consented pilot recording paired with an independently recorded attendance list |
| #35 teacher review workflow | Open / pending | Teacher-approved review rules and implementation; interrupted-session absence semantics still need review |
| #48 advisory follow-up | Code/docs verified; PR review pending | Demo access/content, historical evaluation evidence, board permissions, approved email |

Issue updates were applied successfully: [#33](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/issues/33#issuecomment-7080609435),
[#34](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/issues/34#issuecomment-7080611066),
[#35](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/issues/35#issuecomment-7080612584)
are assigned to `bahr4mm` and remain open. The new
[#48 advisory task](https://github.com/itx-hdr/G1-A1-Automatic-attendance-sys/issues/48)
has the same owner and separates verified code from pending manual submission.

Both `gh project list` and a repository `projectsV2` GraphQL query returned
`INSUFFICIENT_SCOPES` / missing `read:project`. No board status, owner field or
blocker field is claimed updated. A maintainer must reconcile the issue updates
to the board, or grant appropriate project read/write access. Issue assignment
does not prove the Project V2 owner field matches.

## Manual submission checklist

- Confirm full names of every SG5 member (the local handoff names Muhammad
  Sanan and Bahram; full names still require confirmation), Group 1, SG-5.
- Open the preserved demo link as the evaluator and confirm viewing/downloading
  access and that the video is the demo shown at evaluation. Retain/download the
  actual recording for the email attachment; do not substitute a synthetic replay.
- Confirm the preserved README is the version presented at evaluation.
- Share the new measurement report with SG1–SG6 through the review PR; confirm
  acknowledgement separately if the course requires it.
- Reconcile Project Board owners, statuses and blockers using authorized access.
- If email was already sent, retain its receipt. Otherwise obtain user approval
  before sending one subgroup email to `unawaz.msee25seecs@seecs.edu.pk`, with
  all members' names, group/subgroup numbers, the actual demo video attached,
  subject `CS-477 Midterm Demo – Group 1 – SG-5`.

No email has been sent by this follow-up.
