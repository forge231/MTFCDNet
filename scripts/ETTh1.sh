#!/bin/bash
if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi

root_path=./Datasets
model_name=MTFCDNet
seq_len=512
for pred_len in 96 192 336 720
do
	python -u run.py \
	--is_training 1 \
	--data_path ETTh1.csv \
	--model_id ETTh1_$seq_len'_'$pred_len \
	--model $model_name \
	--data ETTh1 \
	--root_path $root_path \
	--seq_len $seq_len \
	--pred_len $pred_len \
	--des 'Exp' \
	--enc_in 7 \
	--individual_factor 7 \
	--d_model 128 \
	--batch_size 128 \
	--train_epochs 50 \
	--dropout 0.05 \
	--patience 10 \
	--learning_rate 0.0001 \
	--itr 1 >logs/LongForecasting/MTFCDNet'_'ETTh1'_'$seq_len'_'$pred_len.log
done
