# Milestone 3: extraction and agent results

**Setup:** 30 drugs, 150 single-ingredient labels, 1,842 section-aware chunks, `llama3.2:3b` with an 8,192-token context, `nomic-embed-text` embeddings, prompt v4.

Combination medicines were removed before this milestone, so the numbers can't be compared directly with Milestone 2 (1,874 chunks).

## Summary

| Request | Result | Time |
|---|---|---|
| Extract warfarin | Valid JSON, facts come from the label, two contraindications incomplete | 30.9 s |
| Extract metformin | Valid JSON, facts correct, no other drug mixed in | 15.5 s |
| Extract "unicornium" | 404 `label_not_found`, as intended | - |
| Agent: compare warfarin and apixaban | Good plan, but the answer has mistakes | 125.8 s |
| Agent: "Tell me a joke" | Refused and asked for a medicine, as intended | 1.3 s |

## Extraction: checked against the labels

**Warfarin**

- Missing: "Active ulceration or overt bleeding of the gastrointestinal, genitourinary, or respiratory tract".
- Pregnancy is listed without the label's exception for women with mechanical heart valves.
- `boxed_warning` holds only the title, "WARNING: BLEEDING RISK", and not the warning itself.
- The prompt asks for at most 5 items in each list. The model returned 10 contraindications and 13 adverse reactions.
- `adult_dosage` is null, which fits: the label says to individualize the dose.

**Metformin**

- `adult_dosage` gives the starting dose but not the maximum (2,550 mg per day).
- The use leaves out "as an adjunct to diet and exercise".

```json
{
  "warfarin": {
    "set_id": "21255cd5-3c2e-4574-9620-9347d14256b3",
    "summary": {
      "drug": "warfarin",
      "indications": [
        "Prophylaxis and treatment of venous thrombosis and its extension, pulmonary embolism (PE)",
        "Prophylaxis and treatment of thromboembolic complications associated with atrial fibrillation (AF) and/or cardiac valve replacement",
        "Reduction in the risk of death, recurrent myocardial infarction (MI), and thromboembolic events such as stroke or systemic embolization after myocardial infarction"
      ],
      "adult_dosage": null,
      "contraindications": [
        "Pregnancy",
        "Hemorrhagic tendencies or blood dyscrasias",
        "Recent or contemplated surgery of the central nervous system or eye, or traumatic surgery resulting in large open surfaces",
        "Bleeding tendencies associated with: central nervous system hemorrhage, cerebral aneurysms, dissecting aorta, pericarditis and pericardial effusions, bacterial endocarditis",
        "Threatened abortion, eclampsia, and preeclampsia",
        "Unsupervised patients with conditions associated with potential high level of non-compliance",
        "Spinal puncture and other diagnostic or therapeutic procedures with potential for uncontrollable bleeding",
        "Hypersensitivity to warfarin or to any other components of this product (e.g., anaphylaxis)",
        "Major regional or lumbar block anesthesia",
        "Malignant hypertension"
      ],
      "boxed_warning": "WARNING: BLEEDING RISK",
      "major_interactions": [
        "Drugs that increase bleeding risk",
        "Antibiotics",
        "Antifungals",
        "Botanical (herbal) products",
        "Inhibitors and inducers of CYP2C9, 1A2, or 3A4"
      ],
      "common_adverse_reactions": [
        "Hemorrhage",
        "Tissue Necrosis",
        "Calciphylaxis",
        "Acute Kidney Injury",
        "Systemic Atheroemboli and Cholesterol Microemboli",
        "Limb Ischemia, Necrosis, and Gangrene in Patients with HIT and HITTS",
        "Immune system disorders: hypersensitivity/allergic reactions",
        "Vascular disorders: vasculitis",
        "Hepatobiliary disorders: hepatitis, elevated liver enzymes",
        "Gastrointestinal disorders: nausea, vomiting, diarrhea, taste perversion, abdominal pain, flatulence, bloating",
        "Skin disorders: rash, dermatitis (including bullous eruptions), pruritus, alopecia",
        "Respiratory disorders: tracheal or tracheobronchial calcification",
        "General disorders: chills"
      ]
    },
    "latency_ms": 30865
  },
  "metformin": {
    "set_id": "0230a3c3-34cf-478b-88c3-4d96e5300018",
    "summary": {
      "drug": "metformin",
      "indications": [
        "improve glycemic control in adults and pediatric patients 10 years of age and older with type 2 diabetes mellitus"
      ],
      "adult_dosage": "500 mg orally twice a day or 850 mg once a day, with meals",
      "contraindications": [
        "severe renal impairment (eGFR below 30 mL/min/1.73 m^2)",
        "hypersensitivity to metformin",
        "acute or chronic metabolic acidosis, including diabetic ketoacidosis, with or without coma"
      ],
      "boxed_warning": "WARNING: LACTIC ACIDOSIS",
      "major_interactions": [
        "carbonic anhydrase inhibitors",
        "drugs that reduce metformin clearance",
        "alcohol",
        "insulin secretagogues or insulin"
      ],
      "common_adverse_reactions": [
        "diarrhea",
        "nausea/vomiting",
        "flatulence",
        "asthenia",
        "indigestion",
        "abdominal discomfort",
        "headache"
      ]
    },
    "latency_ms": 15469
  }
}
```

## Agent: "Compare the bleeding risks of warfarin and apixaban"

Two runs gave the same plan and the same answer.

**Plan:** good. It used both tools for both drugs. The fifth call was nearly a repeat.

**Answer:** reads well, but contains mistakes:

- **The diabetes figures are reversed.** The label says: "Subjects treated with ELIQUIS with diabetes bled more (3% per year) than did subjects without diabetes (1.9% per year)."
- "5.1 Hemorrhage" and "6.1 Clinical Trials Experience" are section titles, not statistics.
- Atrial fibrillation and mechanical heart valves are listed as bleeding risks, but the label gives atrial fibrillation and valve replacement as uses of warfarin.
- The boxed warnings aren't mentioned.

```text
plan: 5 tool calls
extract_label(warfarin)
extract_label(apixaban)
search_labels(warfarin, 'bleeding risk')
search_labels(apixaban, 'bleeding risk')
search_labels(warfarin, 'bleeding risk comparison')
write answer

**Bleeding Risks Comparison: Warfarin and Apixaban**

**Similarities:**

* Both warfarin and apixaban carry a bleeding risk, with warfarin having a more extensive list of contraindications and warnings related to bleeding.
* Both medications are associated with an increased risk of major bleeding, with warfarin having a higher risk of bleeding in the first month of treatment.

**Differences:**

* **Mechanism of Action:** Warfarin is an anticoagulant that works by inhibiting vitamin K-dependent clotting factors, while apixaban is a direct oral anticoagulant (DOAC) that directly inhibits Factor Xa.
* **Bleeding Risk Profile:** Warfarin has a more complex bleeding risk profile, with a higher risk of bleeding in patients with certain medical conditions, such as atrial fibrillation, mechanical heart valves, and recent surgery. Apixaban, on the other hand, has a more consistent bleeding risk profile, with a lower risk of bleeding in patients with diabetes.
* **Monitoring Requirements:** Warfarin requires regular monitoring of International Normalized Ratio (INR) levels, while apixaban does not require routine monitoring of INR levels.
* **Interactions:** Warfarin has a broader range of interactions with other medications, including antibiotics, antifungals, and botanicals, which can affect INR levels. Apixaban has fewer interactions with other medications, but can increase the risk of thrombotic events when discontinued prematurely.

**Key Bleeding Risk Statistics:**

* Warfarin: 5.1 Hemorrhage (major or fatal bleeding), with a higher risk of bleeding in the first month of treatment.
* Apixaban: 6.1 Clinical Trials Experience, with a lower risk of bleeding in patients with diabetes (1.9% per year vs. 3% per year in patients without diabetes).

**Conclusion:**

While both warfarin and apixaban carry a bleeding risk, the bleeding risk profile and monitoring requirements differ between the two medications. Warfarin requires more complex monitoring and has a broader range of interactions with other medications, while apixaban has a more consistent bleeding risk profile and fewer interactions with other medications.
```
