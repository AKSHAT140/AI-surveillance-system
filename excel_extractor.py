import pandas as pd
import os
import glob
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning, module='openpyxl')
warnings.filterwarnings('ignore', category=UserWarning, module='xlrd')

def process_excel_file(file_path):
    print(f"\nReading {file_path}...")
    try:
        # Read the excel file
        df = pd.read_excel(file_path, header=None)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return

    sections = {
        "Bought Out Parts": "Bought out parts Details",
        "Material Breakdown": "Material Breakdown",
        "Process Breakdown": "Process/ Machining Breakdown",
        "Tooling Amortization": "Tooling Amortization Breakdown",
        "Admin Expenses": "Admin Expenses"
    }

    extracted_data = {}
    current_section = None
    start_idx = 0

    # Search for tables within the Excel sheet
    for idx, row in df.iterrows():
        row_str = ' '.join([str(val) for val in row.values if pd.notna(val)]).lower()
        
        for section_name, keyword in sections.items():
            if keyword.lower() in row_str:
                if current_section:
                    extracted_chunk = df.iloc[start_idx:idx].dropna(how='all').dropna(axis=1, how='all')
                    extracted_data[current_section] = extracted_chunk
                
                current_section = section_name
                start_idx = idx
                break

    if current_section:
        extracted_chunk = df.iloc[start_idx:].dropna(how='all').dropna(axis=1, how='all')
        extracted_data[current_section] = extracted_chunk

    dir_name = os.path.dirname(file_path)
    base_name = os.path.basename(file_path)
    name_without_ext, _ = os.path.splitext(base_name)
    output_filename = os.path.join(dir_name, f"extracted_{name_without_ext}.xlsx")

    print(f"Writing all tables into ONE sheet with formatting to: {output_filename}...")
    
    with pd.ExcelWriter(output_filename, engine='xlsxwriter') as writer:
        workbook  = writer.book
        
        if not extracted_data:
            df.to_excel(writer, sheet_name="Extracted Data", index=False, header=False)
        else:
            current_row = 0
            sheet_name = "Extracted Data"
            
            for section, data in extracted_data.items():
                # Write to the same sheet, separated by rows
                data.to_excel(writer, sheet_name=sheet_name, startrow=current_row, index=False, header=False)
                
                worksheet = writer.sheets[sheet_name]
                
                # Apply simple formatting and auto-adjust column width visually
                for col_num, col_data in enumerate(data.columns):
                    worksheet.set_column(col_num, col_num, 18) # Set a wide column width so it looks good
                
                # Advance row pointer by length of data + 3 blank rows to separate them
                current_row += len(data) + 3

    print(f"Successfully finished: {output_filename}")


if __name__ == "__main__":
    # We will target your 'excel files/New folder' automatically!
    target_dir = r"e:\excel files\New folder"
    print(f"Looking for Excel files in: {target_dir}")
    
    # Find all .xls and .xlsx files
    search_pattern_xls = os.path.join(target_dir, "*.xls")
    search_pattern_xlsx = os.path.join(target_dir, "*.xlsx")
    
    files_to_process = glob.glob(search_pattern_xls) + glob.glob(search_pattern_xlsx)
    
    # Exclude already extracted files so we don't process them twice
    files_to_process = [f for f in files_to_process if not os.path.basename(f).startswith("extracted_")]
    
    if not files_to_process:
        print("No Excel files found to process.")
    else:
        for f in files_to_process:
            process_excel_file(f)
