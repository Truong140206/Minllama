#!/usr/bin/env bash
# Commands for the advanced part (see the report). The required part is run with
# run_llama.py exactly as in README.md.

# GPU memory: the continued pretraining step needs about 9 GB with the batch size 32 that
# was used for the submitted results. On a GPU with less memory (e.g. 8 GB) run
#     LM_BATCH_SIZE=16 bash run_advanced.sh
# The results are then a little different, see the last section of the report.
LM_BATCH_SIZE=${LM_BATCH_SIZE:-32}

# SST: continued pretraining (language modeling loss) on the training text of both
# tasks, then finetuning with the causal + padding mask, last real token, dropout +
# R-Drop. The probabilities of 5 seeds are averaged.
python run_advanced.py --train data/sst-train.txt --dev data/sst-dev.txt --test data/sst-test.txt \
    --attention causal --pooling last --lr 5e-5 --head_lr 1e-3 --batch_size 32 --epochs 5 \
    --llama_dropout 0.1 --rdrop_alpha 1.0 \
    --lm_epochs 3 --lm_files data/sst-train.txt data/cfimdb-train.txt --lm_batch_size $LM_BATCH_SIZE --num_seeds 5 \
    --dev_out sst-dev-advanced-output.txt --test_out sst-test-advanced-output.txt --use_gpu

# CFIMDB: the same steps without dropout and R-Drop, smaller batch because the reviews
# are long.
python run_advanced.py --train data/cfimdb-train.txt --dev data/cfimdb-dev.txt --test data/cfimdb-test.txt \
    --attention causal --pooling last --lr 2e-5 --head_lr 1e-3 --batch_size 8 --eval_batch_size 16 --epochs 5 \
    --lm_epochs 3 --lm_files data/sst-train.txt data/cfimdb-train.txt --lm_batch_size $LM_BATCH_SIZE --num_seeds 5 \
    --dev_out cfimdb-dev-advanced-output.txt --test_out cfimdb-test-advanced-output.txt --use_gpu

# Zero-shot with the causal mask and a shorter prompt (no training). The predictions go
# to the logs folder.
mkdir -p logs
python run_advanced.py --mode zeroshot --train data/sst-train.txt --dev data/sst-dev.txt --test data/sst-test.txt \
    --label-names data/sst-label-mapping.json --prompt_suffix "This movie is" --calibration none \
    --dev_out logs/sst-dev-zeroshot-output.txt --test_out logs/sst-test-zeroshot-output.txt --use_gpu
python run_advanced.py --mode zeroshot --train data/cfimdb-train.txt --dev data/cfimdb-dev.txt --test data/cfimdb-test.txt \
    --label-names data/cfimdb-label-mapping.json --prompt_suffix "This movie is" --calibration none \
    --dev_out logs/cfimdb-dev-zeroshot-output.txt --test_out logs/cfimdb-test-zeroshot-output.txt --use_gpu
