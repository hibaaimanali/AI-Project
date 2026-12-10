"""Build a short, offline Kaggle walkthrough with two MassBank reference spectra."""

import argparse

from .build_kaggle_release import RELEASE, code, markdown, runtime_cells, write_kernel_metadata, write_notebook


INTRO = """# From an MS/MS spectrum to candidate structures

Follow two measured reference spectra through BUDDY v2.1.0, distilled MIST `reduce_25`, and distilled MS-GPT `reduce_33`. The walkthrough shows what each model hands to the next and reveals the reference structures after generation.

| Model | Input and output | Size |
| --- | --- | --- |
| BUDDY | Precursor, adduct, and fragment peaks → ranked molecular formulas | ~5.45M neural parameters + 1,200 LightGBM trees |
| MIST `reduce_25` | Spectrum and one hypothesized formula → 4,096-bit Morgan fingerprint | 54,201,252 parameters |
| MS-GPT `reduce_33` | Formula and fingerprint → candidate structures | 100,560,384 parameters |

Both spectra are embedded below. The notebook mounts the model files and offline dependencies and can run on Kaggle's CPU runtime.
"""

SPECTRA = """os.environ.update({name: environment[name] for name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TOKENIZERS_PARALLELISM",
    "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
)})
sys.path.insert(0, str(source))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from rdkit import Chem, rdBase
from rdkit.Chem import Draw

from SMILES_decoder_module.generate import MSGPTDecoder
from spectrum_encoder_module.buddy_formula import annotate
from spectrum_encoder_module.casmi_scoring import connectivity_key
from spectrum_encoder_module.casmi_submission import _candidate_attributes, _similarities
from spectrum_encoder_module.data import FORMULA_COLUMN
from spectrum_encoder_module.mist_encoder import MistEncoder

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)
print(f"Inference device: {device.upper()}")

# The first precursor m/z is taken from the precursor peak in the MassBank spectrum.
samples = {
    "A": (152.0708, "Orbitrap", None, [
        (58.06543, 17), (59.07315, 21), (65.03873, 61), (82.06526, 25), (92.04984, 65),
        (93.03372, 112), (109.05246, 6), (110.06029, 939), (111.04431, 47), (121.04024, 5),
        (134.05983, 17), (152.04639, 28), (152.04865, 34), (152.07080, 999),
    ]),
    "B": (195.0877, "QTOF", 20, [
        (109.0403, 39), (109.0641, 5), (110.0712, 260), (110.1050, 5), (110.1684, 5),
        (111.0550, 23), (123.0427, 28), (138.0657, 999), (138.0978, 18), (138.1043, 11),
        (138.1218, 16), (138.1466, 7), (138.1747, 19), (195.0867, 255),
    ]),
}
spectra = {}
fig, axes = plt.subplots(1, len(samples), figsize=(11, 3), sharey=True, layout="constrained")
for ax, (label, (precursor, instrument, energy, peaks)) in zip(axes, samples.items(), strict=True):
    mz, intensity = np.asarray(peaks).T
    intensity = intensity / intensity.max()
    spectra[label] = {
        "precursor_mz": precursor, "adduct": "[M+H]+", "instrument_type": instrument,
        "collision_energy_ev": energy, "ms2_mzs": mz, "ms2_normalized_intensities": intensity,
    }
    ax.vlines(mz, 0, intensity * 100, color="#176b87", linewidth=1.8)
    ax.axvline(precursor, ls="--", color="#ce6b36", alpha=0.8, label="Precursor")
    ax.set(title=f"Spectrum {label} · {precursor:.4f} [M+H]+", xlabel="Fragment m/z", ylim=(0, 107))
    ax.legend(loc="upper left")
axes[0].set_ylabel("Relative intensity (%)")
plt.show()
"""

BUDDY = """FORMULAS_PER_SPECTRUM = 3

evidence = annotate(list(spectra.values()), assets)
formula_rows = [
    {"Spectrum": label, "BUDDY rank": rank, "Formula": formula,
     "Neutral mass (Da)": round(item["neutral_mass"], 5)}
    for label, item in zip(spectra, evidence, strict=True)
    for formula, rank in item["formulas"][:FORMULAS_PER_SPECTRUM]
]
if {row["Spectrum"] for row in formula_rows} != spectra.keys():
    raise RuntimeError("BUDDY did not return a formula for both example spectra.")
display(pd.DataFrame(formula_rows))
"""

MIST = """checkpoint = assets / "mist_reduce_25.ckpt"
payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
threshold = payload["selection"]["validation"]["threshold"]
mist = MistEncoder(checkpoint, device, payload=payload)
del payload
assert mist.parameter_count == 54_201_252

features, prompts = [], []
for row in formula_rows:
    spectrum = spectra[row["Spectrum"]]
    feature, reason = mist.featurize({**spectrum, FORMULA_COLUMN: row["Formula"]})
    if feature is None:
        row["MIST input"] = reason.replace("_", " ")
        continue
    row["MIST input"] = f"{int(feature['num_peaks']) - 1} assigned peaks"
    features.append(feature)
    prompts.append(row)

probabilities = mist.predict(features)
fingerprints = probabilities >= threshold
for row, bits in zip(prompts, fingerprints, strict=True):
    row["Active bits"] = int(bits.sum())

display(pd.DataFrame(formula_rows).drop(columns=["Neutral mass (Da)"]).fillna("—"))
print(f"Checkpoint threshold: {threshold:g}. Each fingerprint contains 4,096 bits.")
fig, ax = plt.subplots(figsize=(10, 2.8), layout="constrained")
for i, (row, bits) in enumerate(zip(prompts, fingerprints, strict=True)):
    ax.vlines(np.flatnonzero(bits), i - 0.27, i + 0.27, color="#176b87")
ax.set(yticks=range(len(prompts)), yticklabels=[f"{r['Spectrum']} · {r['Formula']}" for r in prompts],
       xlim=(0, 4095), xlabel="Morgan fingerprint bit index")
ax.invert_yaxis()
plt.show()
del mist
if device == "cuda":
    torch.cuda.empty_cache()
"""

MSGPT = """DRAWS_PER_PROMPT = 32
torch.manual_seed(42)
decoder = MSGPTDecoder(device, assets / "msgpt_reduce_33.pt")
assert sum(parameter.numel() for parameter in decoder.model.parameters()) == 100_560_384
decoder.enable_cached_generation("eager", cuda_graph=device == "cuda",
                                 graph_batch_size=len(prompts), prefix_attention=True)
with rdBase.BlockLogs():
    generated = decoder.generate_batch(fingerprints, [r["Formula"] for r in prompts], DRAWS_PER_PROMPT)

ranked = {label: {} for label in spectra}
generation_rows = []
for prompt, bits, pool in zip(prompts, fingerprints, generated, strict=True):
    label, formula = prompt["Spectrum"], prompt["Formula"]
    generation_rows.append({
        "Spectrum": label, "Prompt formula": formula, "Draws": DRAWS_PER_PROMPT,
        "Distinct valid structures": len(pool),
        "Formula-matching structures": sum(candidate["formula"] == formula for candidate in pool),
    })
    for candidate in pool:
        attributes = _candidate_attributes(candidate["smiles"])
        if attributes is None:
            continue
        key, _, candidate_bits = attributes
        similarity = float(_similarities(candidate_bits, bits[None, :])[0])
        formula_match = candidate["formula"] == formula
        score = (formula_match, 0.85 * similarity + 0.15 / prompt["BUDDY rank"], candidate["count"])
        existing = ranked[label].get(key)
        if existing is None or score > existing["score"]:
            ranked[label][key] = {**candidate, "key": key, "prompt": formula,
                                  "similarity": similarity, "score": score}

for label, candidates in ranked.items():
    ranked[label] = sorted(candidates.values(), key=lambda row: row["score"], reverse=True)
display(pd.DataFrame(generation_rows))
"""

REVEAL = """references = {
    "A": ("Acetaminophen", "CC(=O)Nc1ccc(O)cc1", "C8H9NO2"),
    "B": ("Caffeine", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", "C8H10N4O2"),
}
result = []
for label, (name, smiles, formula) in references.items():
    candidates = ranked[label]
    key = connectivity_key(smiles)
    hit_rank = next((i for i, row in enumerate(candidates, 1) if row["key"] == key), None)
    result.append({
        "Spectrum": label, "Reference": name, "Reference formula": formula,
        "Reference formula rank": next((row["BUDDY rank"] for row in formula_rows
                                        if row["Spectrum"] == label and row["Formula"] == formula), "Outside shown formulas"),
        "Ranked candidates": len(candidates),
        "Reference structure rank": hit_rank if hit_rank is not None else "Absent",
    })
display(pd.DataFrame(result))

for label, (name, smiles, _) in references.items():
    top = ranked[label][:3]
    display(Draw.MolsToGridImage(
        [Chem.MolFromSmiles(smiles), *[Chem.MolFromSmiles(row["smiles"]) for row in top]],
        molsPerRow=4, subImgSize=(205, 155),
        legends=[f"{label} reference: {name}", *[f"Candidate {i} · {row['formula']}"
                                                 for i, row in enumerate(top, 1)]],
    ))
    if top:
        display(pd.DataFrame([{"Rank": i, "SMILES": row["smiles"], "Formula": row["formula"],
                               "Fingerprint overlap": round(row["similarity"], 3)}
                              for i, row in enumerate(top, 1)]))

pd.DataFrame(result).to_csv(working / "walkthrough_results.csv", index=False)
print("WALKTHROUGH_COMPLETE", json.dumps(result), flush=True)
"""

SOURCES = """## Spectrum sources

- Spectrum A uses the CC BY record from ACESx and the Jonathan W. Martin Group, Stockholm University. The record lacks a precursor m/z field, so the walkthrough uses the observed precursor peak at 152.0708. [MassBank AS000197](https://raw.githubusercontent.com/MassBank/MassBank-data/main/ACES_SU/MSBNK-ACES_SU-AS000197.txt)
- Spectrum B uses the CC BY-SA record from D. J. Cuthbertson, S. R. Johnson, and B. M. Lange, Washington State University. [MassBank BML00705](https://raw.githubusercontent.com/MassBank/MassBank-data/main/Washington_State_Univ/MSBNK-Washington_State_Univ-BML00705.txt)

The walkthrough scales the recorded relative intensities to a peak maximum of 100%. The reference identities are used only for the final comparison.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    args = parser.parse_args()
    folder = RELEASE / "walkthrough"
    filename = "Distilled_MS_MS_Walkthrough.ipynb"
    write_notebook(folder, filename, [
        markdown(INTRO), markdown("## Set up the offline runtime"), *runtime_cells(),
        markdown("## 1. Inspect the input spectra\n\nThe input is a set of fragment peaks, a precursor m/z, and an adduct."),
        code(SPECTRA),
        markdown("## 2. BUDDY ranks molecular formulas\n\nA formula gives the elemental composition. Several structures can share the same formula."),
        code(BUDDY),
        markdown("## 3. MIST predicts one fingerprint per formula\n\nMIST assigns peaks under each formula hypothesis. The fingerprint shows which substructure bits exceed the checkpoint threshold."),
        code(MIST),
        markdown("## 4. MS-GPT generates candidate structures\n\nThe decoder draws candidate molecules for each formula and fingerprint pair. This demo ranks distinct structures by formula agreement, fingerprint overlap, BUDDY rank, and generation count."),
        code(MSGPT),
        markdown("## 5. Reveal the reference structures\n\nCompare the generated structures with the known references and check their ranks."),
        code(REVEAL), markdown(SOURCES),
    ])
    write_kernel_metadata(folder, args.owner, "distilled-msms-walkthrough",
                          "Distilled MSMS Walkthrough", filename, gpu=False)


if __name__ == "__main__":
    main()
