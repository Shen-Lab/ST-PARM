#!/bin/bash

# Define the base path to make the script easier to read and modify
#BASE_PATH="code/ckpts/alpaca7b_4r1_4r2_ep2_bs32_bf16/eval"

#BASE_PATH="code/ckpts/stparm_a7b_r4_r2_4_alpha8_ep2_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_MODEper_sample_ALPHA_MODEshared_pref_sample_p0.5/eval"

BASE_PATH="code/ckpts/stparm_a7b_NONE_r4_r2_4_alpha8_ep6_bs32_pdbs2_tau0.5_pw0.0_sw1.0_ST_per_sample_ALPHA_shared_p0.5_ema0.8_reg/eval"
# Loop through all files matching the pattern.
# The double quotes around the file path handle any potential spaces or special characters.
for file in "$BASE_PATH"/*/results/*/generation.json; do
    # Check if a file was actually found by the glob pattern to avoid errors
    if [ -f "$file" ]; then
        # Construct the new filename by removing '.json' and appending '_150.json'
        new_name="${file%.json}_150.json"
        
        # Uncomment the line below for a "dry run" to see what will be renamed
        # echo "Would rename '$file' to '$new_name'"
        
        # Perform the actual rename operation
        mv "$file" "$new_name"
        
        echo "Renamed '$file' to '$new_name'"
    else
        echo "Warning: No matching files found."
    fi
done

for file in "$BASE_PATH"/*/results/*/mean_result.json; do
    # Check if a file was actually found by the glob pattern to avoid errors
    if [ -f "$file" ]; then
        # Construct the new filename by removing '.json' and appending '_150.json'
        new_name="${file%.json}_150.json"
        
        # Uncomment the line below for a "dry run" to see what will be renamed
        # echo "Would rename '$file' to '$new_name'"
        
        # Perform the actual rename operation
        mv "$file" "$new_name"
        
        echo "Renamed '$file' to '$new_name'"
    else
        echo "Warning: No matching files found."
    fi
done


for file in "$BASE_PATH"/*/results/*/reward_result.json; do
    # Check if a file was actually found by the glob pattern to avoid errors
    if [ -f "$file" ]; then
        # Construct the new filename by removing '.json' and appending '_150.json'
        new_name="${file%.json}_150.json"
        
        # Uncomment the line below for a "dry run" to see what will be renamed
        # echo "Would rename '$file' to '$new_name'"
        
        # Perform the actual rename operation
        mv "$file" "$new_name"
        
        echo "Renamed '$file' to '$new_name'"
    else
        echo "Warning: No matching files found."
    fi
done

echo "Script finished."
