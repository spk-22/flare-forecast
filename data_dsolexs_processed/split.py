import pandas as pd

df = pd.read_csv("pradan_solexs_60m_dualhead.csv")
mid = len(df) // 2

df.iloc[:mid].to_csv("pradan_solexs_60m_dualhead_part1.csv", index=False)
df.iloc[mid:].to_csv("pradan_solexs_60m_dualhead_part2.csv", index=False)
