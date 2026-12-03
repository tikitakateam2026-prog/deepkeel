# Example project: defect classification

A project that installs deepkeel and writes only its own parts:

| File | Written by the project |
|---|---|
| `my_project/data.py` | the dataset class (required) |
| `my_project/models.py` | a custom head and a custom network (optional) |
| `configs/*.yaml` | experiments: one per training mode |
| `configs/launch/*.yaml` | hardware descriptions |

```bash
pip install -e .
export COMET_API_KEY=...                                    # never in a config file

deepkeel describe-model configs/finetune.yaml               # module names for freezing
deepkeel train configs/finetune.yaml trainer.fast_dev_run=true
deepkeel train configs/finetune.yaml trainer.overfit_batches=1
deepkeel train configs/finetune.yaml

deepkeel train configs/linear-probe.yaml                    # frozen backbone
deepkeel train configs/progressive.yaml                     # progressive unfreezing
deepkeel train configs/partial-freeze.yaml
deepkeel train configs/lora.yaml                            # needs deepkeel[peft]
deepkeel train configs/scratch.yaml                         # custom network from scratch
deepkeel train configs/v2-more-classes.yaml                 # start from your own model

deepkeel train configs/finetune.yaml --launch configs/launch/two-servers.yaml
deepkeel eval configs/finetune.yaml --pipeline runs/convnext-finetune/pipeline --split test --output reports/
```
