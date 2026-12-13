from src.data_loader import load_OhioT1DM
import pandas as pd
Ohio_PATH = "data\\raw\\"
df = load_OhioT1DM(path=Ohio_PATH, return_segments=False)
print(df)
