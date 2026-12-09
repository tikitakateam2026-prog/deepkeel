"""The one file most projects write: read the folder the data source prepared, return dict samples.

Expected layout (for example, the contents of a Comet artifact):
    images/<file>.png
    train.csv, val.csv, test.csv   with columns: image, label
"""

from pathlib import Path

import pandas as pd

from deepkeel import DATASETS, Augmentation, BaseDataset, Preprocessor


@DATASETS.register("defects")
class DefectDataset(BaseDataset):
    classes = ["ok", "scratch", "dent", "crack", "stain"]

    def __init__(self, root: Path, split: str, preprocessor: Preprocessor, augment: Augmentation | None = None,
                 min_width: int = 0):
        super().__init__(root, split, preprocessor, augment)
        table = pd.read_csv(Path(root) / f"{split}.csv")
        if min_width and "width" in table:
            table = table[table["width"] >= min_width]
        self.items = list(zip(table["image"], table["label"], strict=True))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        path, label = self.items[i]
        sample = self.make_sample(self.root / "images" / path, self.classes.index(label))  # preprocess + augment
        sample["path"] = path  # extra keys are allowed; useful in error analysis
        return sample
