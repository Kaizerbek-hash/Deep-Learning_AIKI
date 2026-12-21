# Assignment 1 · Leakage-free flow classification

Алдияр (Varymas) and Қайсарбек (Kaizerbek-hash) · AIKI · CS-2428

[Team repository and commit history](https://github.com/Kaizerbek-hash/Deep-Learning_AIKI/commits/main/) · [Executed notebook](DLC_A1.ipynb)

## Reproduce

Use 64-bit CPython 3.12 on Windows. Open a PowerShell terminal in the directory containing this README. Download **MachineLearningCSV.zip** from [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html). Keep the eight CSVs inside the ZIP. By default it is read from your Downloads directory. Set CIC_ZIP only if it lives elsewhere.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
$env:CIC_ZIP = "$HOME\Downloads\MachineLearningCSV.zip"
Get-FileHash -Algorithm MD5 $env:CIC_ZIP
.\.venv\Scripts\python reproduce.py
.\.venv\Scripts\python verify.py
```

The notebook rejects a different archive. Expected MD5 is `4f83860afbf29cac8163854095bf6cf7`, also reported by [Meira, ch. 5](https://fenix.tecnico.ulisboa.pt/downloadFile/1689244997263067/82014-joao-meira_dissertacao.pdf#page=59). Compare against the supplier's sidecar when available. The raw data stays outside Git and Moodle.

The runner rebuilds the notebook from task1 through task6 and executes all cells in one kernel. The scripts share state and are not standalone commands. Alternatively, open the notebook in VS Code with Jupyter, select this virtual environment and use Restart & Run All. Either workflow replaces generated outputs. Use verify.py alone to check the included artifacts without retraining. It checks source equivalence, outputs, partition indices, confusion counts, family totals and leakage deltas.

## Run details

- Windows, Intel Core 5 210H, 16 GB RAM, CPU PyTorch, four compute threads. The reference run took 457 seconds. Allow about 7–12 minutes after package installation. Memory usage and times vary with other applications.
- NumPy, Python and scikit-learn use 42. PyTorch uses 42, 73 and 101 on the same partition. The primary MLP uses 42. All reported PR areas use average precision.
- The LR search uses C, supported by the pinned version of scikit-learn. The deprecation warning describes a future migration to alpha = 1/C.
- Row positions in task2/manifest.npz are zero-based, in lexicographically sorted ZIP-member order, preserving within-file order. Arrays are train, validation and test. The archive contains no flows.
- Timings use wall time. Full fits exclude the tuning grid. MLP times include validation and checkpoint saving. Inference uses one full test batch per fit, normalised to 10,000 flows, excluding preprocessing.
- Every MLP checkpoint is a CPU state dictionary. Task 4 defines Detector and the exact input order follows Task 2. No pretrained weights were imported.

## Output map

| Directory | Evidence |
| --- | --- |
| task1 | Day and label cross-tabulation, issue counts, audit and per-session breakdown |
| task2 | Split manifest, class sizes and hash checks in cells 8 and 10 |
| task3 | Four validation trials and full-data refits |
| task4 | Curves, peak epochs, best weights for three seeds |
| task5 | Frozen thresholds, test metrics, matrix, recall and error medians |
| task6 | Deliberately leaky control, never a deployment estimate |

The team reports joint work. Codex assisted with implementation, execution, verification and writing. The submitted findings depend on the actual local run. No assertion of independent manual verification is made.

