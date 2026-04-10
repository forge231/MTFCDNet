#!/bin/bash
if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi
root_path=./Datasets
model_name=MTFCDNet
seq_len=104
for pred_len in 24 36 48 60
do
	python -u run.py \
	--is_training 1 \
	--data_path national_illness.csv \
	--model_id ILI_$seq_len'_'$pred_len \
	--model $model_name \
	--data custom \
	--root_path $root_path \
	--seq_len $seq_len \
	--pred_len $pred_len \
	--des 'Exp' \
	--enc_in 7 \
	--batch_size 32 \
	--lradj constant \
	--individual_factor  7 \
	--train_epochs 50 \
	--dropout 0.05 \
	--patience 10 \
	--learning_rate 0.001 \
	--itr 3 >logs/LongForecasting/MTFCDNet'_'ILI'_'$seq_len'_'$pred_len.log
done

