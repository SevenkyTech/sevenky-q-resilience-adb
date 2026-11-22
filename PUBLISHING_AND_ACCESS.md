# Publishing / evaluator access checklist

**Why private by default:** The ADB challenge participation rules require participants to avoid public disclosure of submission information before announcement of the selected solution. The submission form nevertheless requires a GitHub URL. Use a private repository with reviewer access or confirm the suitable access mechanism with ADB. Do not assume a bare private-repo URL is viewable to reviewers.

1. Create a GitHub repository (recommended name: `sevenky-q-resilience-adb`), initially private.
2. Upload **the contents of this directory**, preserving paths and filenames. Do not upload an extra enclosing folder, so `README.md` appears at the repository root.
3. Ensure GitHub repository contents match the submitted ZIP package. The ZIP should contain this repository root folder.
4. Arrange read access for the jury/evaluators (e.g., invitation to the accounts identified by the organizer), or obtain written clarification about whether the repository should instead be public.
5. Test the GitHub URL in a separate authorized session. Paste the actual existing URL into the ADB form; do not submit a guessed URL.
6. The `docs` directory includes a technical note; the submission-form Technical Proposal is supplied separately as a PDF. Reconcile any updates before uploading.

Commands from repository root:

```bash
python -m pip install -r requirements.txt
python tests/test_model.py
python tests/test_matched.py
python src/adb_joint_loss.py --samples 16384 --replicates 32 --seed 20261121 --output results
```

For Phase 1, no cloud account, simulator API token, QPU access, GPU, or live connection is required.
