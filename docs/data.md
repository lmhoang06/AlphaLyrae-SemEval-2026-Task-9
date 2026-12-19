# Data provenance

The local public-data checkout was inspected on **2026-12-06**. Source: [Polar-SemEval/data-public](https://github.com/Polar-SemEval/data-public), revision **`43789fdb3464199e7480752f2ce521c697ce722f`**. Its working tree was clean. Dataset license: **CC BY 4.0**, as stated in the source README/LICENSE.

| Chinese split | Rows | Polarized rows | SHA-256 of source CSV |
| --- | ---: | ---: | --- |
| `train/zho.csv` | 4,280 | 2,121 | `2a1cfd780327a7efa403f9ef9c6f10956222509e6f49693389b93e89f1604862` |
| `dev/zho.csv` | 214 | 109 | `644d0ccfc736b4333c2f77a5766685d3f21043a35a240f1aca6062c96ae17a04` |
| `test/zho.csv` | 1,927 | 978 | `0ae6e114fb10cfadd428f71e54be3233b5bb94315806c2b8a9a35b91b5760542` |

Files contain `id`, `text`, the binary `polarization` label, five topic columns, and six manifestation columns. Test also contains a canary column; only `text` is tokenized. IDs are read as strings to preserve spelling and leading zeros. Label arrays follow `polar.constants.LABELS` exactly.

Training validates required columns, unique/nonempty IDs, and nonmissing binary labels. S1 needs binary and topic labels to construct its proxy targets. S2/S3 train on rows with at least one positive label for their task, matching the source filter. Gold-positive filtering is also used for dev oracle ablations. Official end-to-end evaluation keeps every row.

The source notebooks used separate task directories and private-test paths. Their old CSVs, trained checkpoints, and ID artifacts were unavailable for comparison. Matching the public counts does not prove identity with the original competition files. Before claiming historical score reproduction, compare the old and current IDs, text, labels, training membership, and model artifacts.

Each new training run stores its actual input checksum and fold membership by ID. A changed file or membership is rejected when incompatible recorded artifacts are present. Separate legacy CSVs can be joined with `polar.data.merge_labels`; it requires exactly matching ID sets and aligns labels by ID rather than row position.
