#!/bin/bash

# Output file
output="prompts/all_data_raw.csv"

# Remove output file if it exists
rm -f "$output"

# Find all CSV files and loop through them
first=1
find results/ -type f -name "*.csv" | sort | while read file; do
    if [ $first -eq 1 ]; then
        # Keep header for the first file
        cat "$file" >> "$output"
        first=0
    else
        # Skip header for other files
        tail -n +2 "$file" >> "$output"
    fi
done

echo "All CSVs concatenated into $output"