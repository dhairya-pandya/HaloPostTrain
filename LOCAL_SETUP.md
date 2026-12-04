# Local setup (dev laptop)

This laptop is for editing, planning and launching jobs. **It cannot run Halo training.**
`whitehalo doctor` fails on three checks:
- no NVIDIA Container Toolkit
- the Halo image needs about 45 GB of disk, and only about 18 GB is free
- the GPU is an RTX 4050 with 6 GB of VRAM

All GPU work runs on Modal, Brev or HF Jobs.

## What is installed
- `vendor/halo/`: shallow clone of `whitecircle/halo@competition`, for reading only. It is git-ignored. The work itself goes in the private repo that `setup.sh` creates.
  - If your clone tracks `main`, get the competition branch with:
    ```bash
    git -C vendor/halo fetch --depth 50 origin competition:refs/remotes/origin/competition
    ```
    Then read from `origin/competition`.
- `.venv/`: Python 3.12 with:
  - `whitehalo==1.3.0`, the launcher. It pins image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, vLLM 0.32.0 and SGLang 0.5.22.
  - the `modal` CLI
  - `huggingface_hub`

## Remaining one-time steps (each person)
1. `source .venv/bin/activate`
2. `modal token new`, then join the team's single Modal workspace.
3. `hf auth login`
4. **Team lead only:**
   ```bash
   bash vendor/halo/competition/setup.sh --name halo-private
   ```
   This creates a private repo and a public fork, and installs the competition app on both. Then add the teammates as collaborators.
5. Claim the remaining credits: Nebius, Baseten, OpenAI, Mistral, Brev, OpenRouter and Lovable.

## Useful
- `whitehalo version`: the pinned image catalog
- `whitehalo doctor`: run this on a GPU box before launching
- Submission templates: `vendor/halo/competition/{submission.yaml,SUBMISSION.md}`
