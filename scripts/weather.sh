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
pred_len=96
for pred_len in 96 192 336 720
do
	python -u run.py \
	--is_training 1 \
	--data_path weather.csv \
	--model_id weather_$seq_len'_'$pred_len \
	--model $model_name \
	--data custom \
	--root_path $root_path \
	--seq_len $seq_len \
	--pred_len $pred_len \
	--features M \
	--des 'Exp' \
	--enc_in 21 \
	--individual_factor 21 \
	--d_model 128 \
	--dropout 0.05 \
	--batch_size 128 \
	--train_epochs 100 \
	--patience 10 \
	--learning_rate 0.001 \
	--itr 1 >logs/LongForecasting/MTFCDNet'_'weather'_'$seq_len'_'$pred_len.log
done 


