# Claimify Selection Benchmark Summary

Dataset/source: https://huggingface.co/datasets/microsoft/claimify-dataset/resolve/main/data.csv
Rows: 6490

| extractor | accuracy | precision | recall | f1 | pred+ | gold+ | tp | fp | fn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| regex | 0.668 | 0.645 | 0.975 | 0.776 | 5799 | 3833 | 3738 | 2061 | 95 |
| nltk | 0.668 | 0.645 | 0.976 | 0.776 | 5801 | 3833 | 3740 | 2061 | 93 |
| claimify | 0.679 | 0.650 | 0.989 | 0.785 | 5831 | 3833 | 3791 | 2040 | 42 |

This benchmark measures Selection-stage factual-claim detection only. It does not measure full Claimify reproduction, element-level coverage, citation faithfulness, or answer correctness.
