import pytest
import torch

from deepkeel.data import DataContractError, DataModule, validate_dataset
from deepkeel.data.datasets import CSVTable, SyntheticClassification
from deepkeel.data.preprocessing import IdentityPreprocessor, StandardizePreprocessor
from deepkeel.storage.uri import parse_comet_uri


def test_synthetic_dataset_follows_contract():
    ds = SyntheticClassification(num_samples=32, in_features=4, num_classes=3)
    validate_dataset(ds, num_classes=3)
    data = DataModule(ds, ds, batch_size=8, eval_batch_size=5, num_workers=0, collate_fn=IdentityPreprocessor().collate)
    batch = next(iter(data.train_dataloader()))
    assert batch["inputs"].shape == (8, 4)
    assert batch["labels"].shape == (8,)
    # Training shuffles (the same way for a given seed and epoch) and drops the incomplete batch.
    first = [b["labels"].tolist() for b in data.train_dataloader()]
    assert first == [b["labels"].tolist() for b in data.train_dataloader()] and len(first) == 4
    assert [len(b["labels"]) for b in data.val_dataloader()] == [5, 5, 5, 5, 5, 5, 2]
    assert torch.cat([b["inputs"] for b in data.val_dataloader()]).equal(ds.x)


def test_contract_errors_are_clear():
    class Bad(torch.utils.data.Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, i):
            return {"inputs": torch.zeros(2), "label": 0}

    with pytest.raises(DataContractError, match="no key 'labels'"):
        validate_dataset(Bad())


def test_label_range_is_checked():
    ds = SyntheticClassification(num_samples=16, in_features=4, num_classes=5)
    with pytest.raises(DataContractError, match="outside"):
        validate_dataset(ds, num_samples=16, num_classes=1)


def test_csv_table(tmp_path):
    (tmp_path / "train.csv").write_text("a,b,label\n1,2,0\n3,4,1\n")
    ds = CSVTable(tmp_path, "train", StandardizePreprocessor(mean=[2, 3], std=[1, 1]))
    assert torch.allclose(ds[0]["inputs"], torch.tensor([-1.0, -1.0]))
    assert ds[1]["labels"] == 1


def test_parse_comet_uri():
    ref = parse_comet_uri("comet://registry/my-team/defect-detector:1.3.0")
    assert (ref.kind, ref.workspace, ref.name, ref.version) == ("registry", "my-team", "defect-detector", "1.3.0")
    assert parse_comet_uri("comet://my-team/defects").version is None


def test_build_datasets_checks_argument_types(tmp_path):
    from pydantic import ValidationError

    from deepkeel.config.schema import DataConfig
    from deepkeel.data.builder import build_datasets
    from deepkeel.data.sources import LocalSourceInfo

    cfg = DataConfig(source={"type": "local", "path": str(tmp_path)},
                     dataset={"name": "synthetic_classification", "num_samples": 8})
    datasets, info = build_datasets(cfg, IdentityPreprocessor())
    assert len(datasets["train"]) == 8
    assert info == LocalSourceInfo(path=str(tmp_path))

    with pytest.raises(ValidationError, match="DataSource"):
        build_datasets(cfg, IdentityPreprocessor(), source="local")


def test_build_source_keeps_a_name_argument(tmp_path):
    from deepkeel.data.sources import CometSourceInfo, LocalSource, build_source

    source = build_source({"type": "comet_artifact", "workspace": "team", "name": "defects", "version": "3"})
    assert source.describe() == CometSourceInfo(workspace="team", name="defects", version="3")
    assert isinstance(build_source({"name": "local", "path": str(tmp_path)}), LocalSource)
