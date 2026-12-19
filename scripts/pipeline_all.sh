#!/bin/sh
# resumable chain: sweep -> Model 1 notebook -> comparison notebook
cd "$(dirname "$0")/.."
python3 -u -m scripts.hparam_sweep >> results/log_hparam.txt 2>&1
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_model1_scratch_transformer.ipynb > /tmp/nb02.log 2>&1
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 05_comparison_error_analysis.ipynb > /tmp/nb05.log 2>&1
echo DONE > /tmp/pipeline_done
