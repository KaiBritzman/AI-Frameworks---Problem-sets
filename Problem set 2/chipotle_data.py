import numpy as np
import pandas as pd

df = pd.read_csv("Problem set 2/chipotle (1).csv", sep="\t")
print(df)

df["item_price"] = df["item_price"].replace(r'[$,]', '', regex=True).astype(float)

count = (df["item_price"] > 10).sum()

print(count)

