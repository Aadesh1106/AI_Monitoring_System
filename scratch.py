import pandas as pd

excel_file = "HPCL_MPSPL_DAY_TEMPLATES_2026-06-08_17-33-00.xlsx"
try:
    xl = pd.ExcelFile(excel_file)
    for s in xl.sheet_names:
        df = pd.read_excel(excel_file, sheet_name=s, header=None)
        
        # Find time row
        time_idx = None
        for idx, row in df.iterrows():
            val = str(row[0]).strip().lower()
            if val == 'time':
                time_idx = idx
                break
                
        if time_idx is None:
            continue
            
        # Find first data row
        first_data_idx = None
        for idx in range(time_idx + 1, len(df)):
            first_cell = str(df.iloc[idx, 0]).strip()
            if first_cell and first_cell != 'nan' and (first_cell[0].isdigit() or '-' in first_cell or '/' in first_cell):
                first_data_idx = idx
                break
                
        if first_data_idx is None:
            continue
            
        # Build columns
        cols = []
        for col_j in range(df.shape[1]):
            header_parts = []
            for row_i in range(time_idx, first_data_idx):
                val = str(df.iloc[row_i, col_j]).strip()
                if val and val != 'nan' and val not in header_parts:
                    header_parts.append(val)
            col_name = " ".join(header_parts) if header_parts else f"Col_{col_j}"
            cols.append(col_name)
            
        print(f"Sheet '{s}': {cols}")
except Exception as e:
    print("Error:", e)
