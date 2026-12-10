# REVIEW.md

How changes to this repo are reviewed. Three reviewers read this file:
Claude Code's `/code-review`, the Code Review service on GitHub pull
requests, and the `code-reviewer` agent of the flows (at each step, and
branch-wide in `dev-tools:code-review`). The first two read the merged copy
on the default branch; the agent reads the copy in the checkout it reviews.
Where this file speaks, it wins over the coding standards and the review
checklist.

A `REVIEW.md` in a folder adds rules for changes under that folder, on top
of this one. A folder named for tests, fixtures, examples, generated or
vendored code (`tests`, `examples`, `generated`, `vendor` and the like) is
skipped: put its rules here.

Keep this file to rules that change what a review reports; project context
belongs in `CLAUDE.md`. Edit any section by hand. Keep all `REVIEW.md` files
under 150,000 bytes together, and under 64 links to repo files.

## What to check

- **What a caller sees.** A changed signature, flag, file path, config key
  or output format, and every caller that still uses the old one.
- **What the change was asked to do.** The plan step, issue or pull request
  description: a missing part, or a part nobody asked for.
- **Errors and edge cases.** An empty input, a missing file, a failed
  command, a second run over the same state.
- **A missing test**, only at a public seam, for a named failure or for a
  fixed bug. Never ask for more tests than that.
- **Data and state that outlive the run.** A migration, a written file, a
  deleted path, a pushed commit: anything a rerun cannot undo.
- **Secrets.** A credential, token or personal detail in code, a log line or
  a committed file.

## What to ignore

- Anything the formatter, linter or type checker enforces.
- Style the repo's own standards endorse.
- A wording preference in prose or a comment that keeps the meaning.
- A speculative risk with no input that triggers it.

## Severity

Weigh what a wrong version costs, not how large the hunk is.

- **High** (Important): users, data or other people's work suffer, and
  nothing downstream catches it before they do.
- **Medium** (Important): a caller or the user notices wrong behaviour, but
  it is recoverable or a later check would catch it.
- **Low** (Nit): everything else. Report at most five per review.

## How to test

The commands a reviewer may run to confirm a finding, from the repo root,
one per line. The `code-reviewer` agent also runs `~/.claude/scripts/check.sh`,
which finds the formatter, linter, type checker and tests; list here what
it cannot find.

## Learned rules

Rules learned from the user's replies at a review stop, newest last. An
`ignore:` rule drops a finding like "What to ignore"; a `check:` rule is
checked like "What to check". A `check:` rule about one folder may go in
the nearest `REVIEW.md` above it. An `ignore:` rule stays in the root file:
Claude Code lets a folder file add checks, never drop them.
