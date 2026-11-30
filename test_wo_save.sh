#!/bin/bash

set -o pipefail
export TF_CPP_MIN_LOG_LEVEL=3 # no warning printed

echo "========================================"
echo "       Starting Displacement Test       "
echo "========================================"

### airplane
python -u run_wo_save.py --mode=test  --log="test_disp.txt"  --train_hdf5='data_hdf5/airplane_train.hdf5'   --test_hdf5='data_hdf5/airplane_test.hdf5' --domain_A=skeleton --domain_B=surface  --gpu=0 --checkpoint='pretrained/airplane_skeleton-surface/trained_models/epoch_200.ckpt'

python -u run_wo_save.py --mode=test  --log="test_disp.txt"  --train_hdf5='data_hdf5/airplane_train.hdf5'   --test_hdf5='data_hdf5/airplane_test.hdf5' --domain_A=skeleton --domain_B=scan  --gpu=0 --checkpoint='pretrained/airplane_skeleton-scan/trained_models/epoch_200.ckpt'

python -u run_wo_save.py --mode=test  --log="test_disp.txt"  --train_hdf5='data_hdf5/airplane_train.hdf5'   --test_hdf5='data_hdf5/airplane_test.hdf5' --domain_A=scan --domain_B=surface  --gpu=0 --checkpoint='pretrained/airplane_scan-surface/trained_models/epoch_200.ckpt'


### chair
python -u run_wo_save.py --mode=test  --log="test_disp.txt"  --train_hdf5='data_hdf5/chair_train.hdf5'   --test_hdf5='data_hdf5/chair_test.hdf5' --domain_A=skeleton --domain_B=surface  --gpu=0 --checkpoint='pretrained/chair_skeleton-surface/trained_models/epoch_200.ckpt'

python -u run_wo_save.py --mode=test  --log="test_disp.txt"  --train_hdf5='data_hdf5/chair_train.hdf5'   --test_hdf5='data_hdf5/chair_test.hdf5' --domain_A=skeleton --domain_B=scan  --gpu=0 --checkpoint='pretrained/chair_skeleton-scan/trained_models/epoch_200.ckpt'

python -u run_wo_save.py --mode=test  --log="test_disp.txt"  --train_hdf5='data_hdf5/chair_train.hdf5'   --test_hdf5='data_hdf5/chair_test.hdf5' --domain_A=scan --domain_B=surface  --gpu=0 --checkpoint='pretrained/chair_scan-surface/trained_models/epoch_200.ckpt'


### bed
python -u run_wo_save.py --mode=test  --log="test_disp.txt"  --train_hdf5='data_hdf5/bed_train.hdf5'   --test_hdf5='data_hdf5/bed_test.hdf5' --domain_A=cross --domain_B=surface  --gpu=0 --checkpoint='pretrained/bed_cross-surface/trained_models/epoch_200.ckpt'


### sofa
python -u run_wo_save.py --mode=test  --log="test_disp.txt"  --train_hdf5='data_hdf5/sofa_train.hdf5'   --test_hdf5='data_hdf5/sofa_test.hdf5' --domain_A=cross --domain_B=surface  --gpu=0 --checkpoint='pretrained/sofa_cross-surface/trained_models/epoch_200.ckpt'


### Computing Weighted Average from the Log
python - <<'PY'
import re

with open("logs/test_disp.txt", "r") as f:
    content = f.read()

pattern = re.compile(
    r"<< Class\s*(\w+)\s+with domain:\s*(\w+)\s+and\s+(\w+)\s*>>\s*"
    r"Mean_normal_difference:\s*([\d.]+)\s*%\s*"
    r"Mean_curvature_difference:\s*([\d.]+)\s*%",
    re.I
)

results = pattern.findall(content)

normal_sum = 0.0
curvature_sum = 0.0
total_weight = 0

for category, domain_a, domain_b, normal, curvature in results:
    weight = 2 if {domain_a.lower(), domain_b.lower()} == {"scan", "surface"} else 1

    normal_sum += float(normal) * weight
    curvature_sum += float(curvature) * weight
    total_weight += weight

    print(
        "{:<12} {}-{:<18} "
        "Normal: {:.3f}% "
        "Curvature: {:.3f}% "
        "Weight: {}".format(category,domain_a,domain_b,
            float(normal),
            float(curvature),
            weight
        )
    )

if len(results) == 8 and total_weight == 10:
    avg_normal = normal_sum / total_weight
    avg_curvature = curvature_sum / total_weight

    normal_pass = avg_normal < 4.0
    curvature_pass = avg_curvature < 6.0
    overall_pass = normal_pass and curvature_pass

    summary = (
        "\n========== WEIGHTED AVERAGE ==========\n"
        "Mean_normal_difference: {:.3f}% ({})\n"
        "Mean_curvature_difference: {:.3f}% ({})\n"
        "Overall: {}\n"
    ).format(
        avg_normal,
        "PASS" if normal_pass else "FAIL",
        avg_curvature,
        "PASS" if curvature_pass else "FAIL",
        "PASS" if overall_pass else "FAIL"
    )

    print(summary)

    with open("test_disp.txt", "a") as f:
        f.write(summary)
else:
    print(
        "Expected 8 configurations (total weight 10), "
        "but found {} configurations "
        "(total weight {}).".format(
            len(results), total_weight
        )
    )
PY


echo "========================================"
echo "        Finish Displacement Test        "
echo "========================================"