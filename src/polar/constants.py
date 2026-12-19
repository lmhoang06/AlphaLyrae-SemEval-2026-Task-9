"""Official CSV label order; never infer this order from a dataframe."""

SUBTASK1_COLUMNS = ("polarization",)
SUBTASK2_COLUMNS = ("political", "racial/ethnic", "religious", "gender/sexual", "other")
SUBTASK3_COLUMNS = (
    "stereotype", "vilification", "dehumanization", "extreme_language",
    "lack_of_empathy", "invalidation",
)
LABELS = {1: SUBTASK1_COLUMNS, 2: SUBTASK2_COLUMNS, 3: SUBTASK3_COLUMNS}
BACKBONE = "nghuyong/ernie-3.0-xbase-zh"
BACKBONE_REVISION = "c7cad4daffccbe26199a14b97d99530ce0e82de3"
ASL_GAMMA_NEG = {2: (4.0, 3.0, 3.0, 4.0, 2.0), 3: (4.0, 4.0, 3.5, 3.5, 2.0, 2.0)}
