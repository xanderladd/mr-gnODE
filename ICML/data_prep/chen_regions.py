"""Coarse region map for Chen 2024 CCF anno_name labels (from the DANDI survey)."""
KEYS = {
    "ALM": ["Secondary motor area"],
    "Thalamus": ["thalam", "Paracentral nucleus", "Central lateral nucleus", "Central medial nucleus", "Submedial nucleus",
                 "Parafascicular", "Anteroventral nucleus", "Anterodorsal nucleus", "Anteromedial nucleus", "Lateral dorsal nucleus",
                 "Lateral posterior nucleus", "Posterior complex", "Posterior limiting", "Ventral medial nucleus", "Ventral anterior-lateral",
                 "Ventral posterolateral", "Ventral posteromedial", "Reticular nucleus of the thalamus", "Rhomboid", "Medial geniculate",
                 "lateral geniculate", "Suprageniculate", "Mediodorsal", "Thalamus", "Intermediodorsal", "Paraventricular nucleus of the thalamus",
                 "Perireunensis", "Subparafascicular"],
    "Striatum": ["Caudoputamen", "Striatum", "Nucleus accumbens", "Fundus of striatum"],
    "Midbrain": ["Midbrain", "Superior colliculus", "Red nucleus", "Substantia nigra", "pretectal", "Pedunculopontine",
                 "Ventral tegmental", "Periaqueductal", "Inferior colliculus", "Nucleus of the optic tract"],
    "Medulla": ["Medulla", "Gigantocellular", "Intermediate reticular", "Magnocellular reticular", "Parvicellular reticular",
                "vestibular", "Spinal nucleus of the trigeminal", "Medullary reticular", "Facial motor", "Inferior olivary",
                "Paragigantocellular", "Hypoglossal", "solitary tract", "Dorsal motor nucleus of the vagus", "cuneate", "raphe"],
}

def coarse(name):
    if name.startswith("Reticular nucleus of the thalamus"):
        return "Thalamus"
    for k, kws in KEYS.items():
        if any(kw.lower() in name.lower() for kw in kws):
            return k
    return None
