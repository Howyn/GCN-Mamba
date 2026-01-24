#!/bin/bash

# Define output file
OUTPUT_FILE_CS="output_cs.txt"
OUTPUT_FILE_CV_bs32="output_cv_bs32.txt"
OUTPUT_FILE_CV_bs64="output_cv_bs64.txt"
OUTPUT_FILE_CSub="output_Csub.txt"
OUTPUT_FILE_CSet="output_Cset.txt"

# Run the Python script and save output
echo "Training started at $(date)" > $OUTPUT_FILE_CV_bs32
python main_Mamba.py --case 1 --b 32 | tee -a $OUTPUT_FILE_CV_bs32
echo "Training finished at $(date)" >> $OUTPUT_FILE_CV_bs32


# Run the Python script and save output
echo "Training started at $(date)" > $OUTPUT_FILE_CS
python main_Mamba.py --case 0 | tee -a $OUTPUT_FILE_CS
echo "Training finished at $(date)" >> $OUTPUT_FILE_CS


# Run the Python script and save output
echo "Training started at $(date)" > $OUTPUT_FILE_CV_bs64
python main_Mamba.py --case 1 --b 64 | tee -a $OUTPUT_FILE_CV_bs64
echo "Training finished at $(date)" >> $OUTPUT_FILE_CV_bs64



# Run the Python script and save output
echo "Training started at $(date)" > $OUTPUT_FILE_CSub
python main_Mamba_NTU120.py --case 0 | tee -a $OUTPUT_FILE_CSub
echo "Training finished at $(date)" >> $OUTPUT_FILE_CSub

# Run the Python script and save output
echo "Training started at $(date)" > $OUTPUT_FILE_CSet
python main_Mamba_NTU120.py --case 1 | tee -a $OUTPUT_FILE_CSet
echo "Training finished at $(date)" >> $OUTPUT_FILE_CSet
