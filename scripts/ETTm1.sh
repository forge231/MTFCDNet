#!/bin/bash
if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi
model_name=MTFCDNet

root_path=./Datasets
seq_len=336
individual_factor=3
for pred_len in 96 192 336 720
do
	python -u run.py \
	--is_training 1 \
	--data_path ETTm1.csv \
	--model_id ETTm1_$seq_len'_'$pre_len \
	--model $model_name \
	--data ETTm1 \
	--root_path $root_path \
	--seq_len $seq_len \
	--pred_len $pred_len \
	--individual_factor $individual_factor \
	--des 'Exp' \
	--enc_in 7 \
	--batch_size 128 \
	--d_model 128\
	--train_epochs 50 \
	--patience 10 \
	--learning_rate 0.0001 \
	--itr 1 >logs/LongForecasting/MTFCDNet'_'ETTm1'_'$seq_len'_'$pred_len.log
done


