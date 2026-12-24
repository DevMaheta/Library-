import pandas as pd

file_path = "C:/aiml/smartcustomerintelligence/data/raw/online_retail.xlsx"
excel = pd.ExcelFile(file_path)

# Display sheet names
print("Sheet names:")
print(excel.sheet_names)

# Inspect the first five rows of each sheet
for sheet in excel.sheet_names:
    print("\nSheet:", sheet)
    df = excel.parse(sheet, nrows=5)  # Reuses the already-opened ExcelFile
    print(df.head())
    print("Columns:", df.columns.tolist())
