# GitHub Public README and Ignore Rules Design

## Goal

Upgrade the repository landing page for a public GitHub audience and tighten ignore rules so experiment artifacts, caches, and local secrets do not leak into the public repository.

## Scope

This design covers:

- a formal bilingual root `README.md`
- anchor-based GitHub navigation buttons
- clearer entry points to experiments and paper assets
- stronger `.gitignore` coverage for public-repo safety

This design does not cover:

- paper content changes
- experiment result changes
- training code changes

## Audience

The public repository should work for three reader groups:

- course instructors who need a clear project overview
- collaborators who need reproducible entry points
- external GitHub visitors who need a concise English summary

## README Structure

The root `README.md` should become a GitHub landing page with Chinese first and English second.

### Top Section

The top area should include:

- project title
- one-line subtitle describing SmolVLM + DocVQA reproduction and QLoRA fine-tuning
- badge-style anchor links for:
  - Chinese section
  - English section
  - Quick Start
  - Experiments
  - Paper

### Chinese Section

The Chinese section should be the primary presentation layer and include:

1. project overview
2. research and coursework goals
3. current progress and verified status
4. quick start commands
5. repository structure
6. experiment and paper entry points
7. course context / acknowledgements

The Chinese section should read like a formal academic project page, but it must still preserve direct reproducibility cues.

### English Section

The English section should mirror the Chinese structure at a smaller scale:

- short project summary
- environment summary
- quick reproduction path
- key links to experiments and paper assets

The English section is for GitHub presentation, not for full duplicate documentation.

## Tone and Presentation

The README should use a mixed style:

- academic framing first
- operational reproducibility second

It should feel like a serious coursework research repository rather than a generic template or a plain command dump.

## Navigation Rules

The README should rely on GitHub-native Markdown rendering only:

- use standard Markdown headings
- use anchor links and badge images for navigation
- avoid fragile custom HTML layouts

## Content Boundaries

The README should keep only stable summary information:

- verified baseline status
- verified short-run training status
- where to find experiment details

Detailed logs, step-by-step experiment notes, and future task tracking should stay in `experiments/` or `docs/`.

## Ignore Rules Design

The repository already ignores common Python, LaTeX, and output directories. The public-repo update should strengthen `.gitignore` in these areas:

- Hugging Face and model cache directories
- local environment secret files such as `.env`
- downloaded weights, archives, and temporary binaries
- notebook export clutter
- Windows and WSL mixed-environment caches

The ignore rules must not hide tracked configuration, documentation, or source code files.

## Success Criteria

This work is successful when:

- the root README reads cleanly on GitHub as a bilingual landing page
- the main buttons jump to useful sections or repository resources
- experiment and paper links are immediately visible
- `.gitignore` blocks common public-repo leakage paths
- no experiment outputs are added to git during the change
